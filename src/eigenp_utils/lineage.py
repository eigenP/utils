# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy",
#     "pandas",
# ]
# ///
"""Cell lineages (tracks with divisions) as flat arrays, with Mastodon interoperability.

A :class:`Lineage` holds the spots (detections) of a tracking project and the links
between them as columnar NumPy/pandas data, in the spirit of Mastodon's
"memory-local graph" (Girstmair et al., Development 2026,
https://doi.org/10.1242/dev.205569): one contiguous array per property instead of one
object per spot, so whole-graph operations are vectorised and the memory footprint is
a few tens of bytes per spot.

Data model & invariants
-----------------------
- ``spots`` is a DataFrame with a ``RangeIndex`` (row = spot index ``i``), sorted by
  ``(t, id)``. Required columns: ``id`` (int64, the source file's spot id, unique),
  ``t`` (int64 frame), ``z``, ``y``, ``x`` (float64, *world* coordinates in
  ``space_unit``, the frame Mastodon / BigDataViewer use), ``radius`` (float64). Any
  other column of the input (label, tags, features) is kept.
- ``parent[i]`` is the row of the spot's predecessor, ``-1`` for a root. A lineage is a
  forest: in-degree <= 1. Links are oriented forward in time (``t[parent] < t[child]``);
  a link given backwards is flipped, a link within one frame is dropped (warning).
  When a spot has several predecessors (a merge, not a lineage), the link from the
  latest predecessor is kept and the others are dropped (warning, ``dropped_links``).
- Because rows are sorted by ``t`` and parents are strictly earlier, every parent row
  precedes its children's rows: forward propagation (descendants, generations) is one
  pass over frames (``frame_ptr``), never a recursion.
- Children are a CSR structure (``child_ptr``, ``child_idx``), children ordered by row.
- **Branches** (Mastodon's "branch graph", a cell between divisions): maximal chains in
  which every spot but the last has exactly one child. ``branch_of[i]`` is the branch
  of spot ``i``; :meth:`Lineage.branches` tabulates them (cell-cycle durations,
  generation, fate). Branch ``k``'s spots are ``branch_spots[branch_ptr[k]:branch_ptr[k+1]]``
  in time order.
- ``track_of[i]`` is the row of the root of spot ``i``'s tree.

TrackScheme layout (:meth:`Lineage.layout`)
-------------------------------------------
Time runs down, one column per leaf branch: leaves take consecutive integer columns in
depth-first order (children in row order), a dividing branch sits at the midpoint of its
first and last child, trees are placed side by side with ``tree_gap`` empty columns.
All spots of a branch share its column. Computed on the branch graph (an explicit stack,
no recursion), so its cost scales with the number of cells, not spots.

Interoperability
----------------
- ``read_trackmate_xml`` reads TrackMate and MaMuT XML (Mastodon exports MaMuT via
  *File > Export > Export to MaMuT*), streamed with ``iterparse``. Spot features become
  columns; ``meta`` keeps units and the image path.
- ``write_trackmate_xml`` writes a minimal TrackMate/MaMuT XML (spots, edges, tracks).
  Mastodon imports MaMuT/TrackMate files; *not verified against Mastodon's importer in
  this branch*, only round-tripped through ``read_trackmate_xml``.
- ``read_mastodon`` reads a native ``.mastodon`` project through the optional
  ``Mastodon-Reader`` package (BSD, ``pip install Mastodon-Reader``); its column names
  are mapped with the same aliases as ``Lineage.from_tables``. The project's
  ``project.xml`` (inside the zip) is read here for the image path and units.
- ``open_bdv`` opens BigDataViewer XML/HDF5 image data (what Mastodon projects point
  to): per-timepoint/per-setup/per-level ``ZYX`` reads via ``h5py`` (imported lazily;
  not a package dependency) and the world-from-voxel affine, including BDV's default
  mipmap transform for downsampled levels (``viewer_args(level=...)`` keeps frames,
  pixel sizes and spot positions consistent). BDV stores unsigned 16-bit data as HDF5
  ``int16``; reads are reinterpreted as ``uint16``. Whole volumes are read per frame
  (no block cache, unlike BigDataViewer): use a coarser ``level`` for large data.

Coordinates
-----------
World coordinates follow BigDataViewer: ``world = A @ [x, y, z, 1]`` with ``A`` the
concatenated view registration (voxel *centres* at integer indices). For a plain
calibration ``A = diag(sx, sy, sz)``, so voxel centre ``i`` sits at ``i * s``. The ortho
viewers draw voxel ``i`` over ``[i * s, (i + 1) * s)``; ``lineage_widgets`` adds the
half-voxel offset when it overlays spots on an image.
"""
from __future__ import annotations

import logging
import math
import os
import warnings
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "Lineage",
    "simulate_lineage",
    "render_spots",
    "read_trackmate_xml",
    "write_trackmate_xml",
    "read_mastodon",
    "read_mastodon_project_xml",
    "BdvDataset",
    "open_bdv",
]

PathLike = Union[str, os.PathLike]

# Accepted (lower-case) input column names -> canonical column
_SPOT_ALIASES = {
    "id": "id", "spot_id": "id",
    "t": "t", "frame": "t", "time": "t", "timepoint": "t",
    "x": "x", "position_x": "x", "pos_x": "x",
    "y": "y", "position_y": "y", "pos_y": "y",
    "z": "z", "position_z": "z", "pos_z": "z",
    "radius": "radius", "r": "radius",
}
_LINK_ALIASES = {
    "source": "source", "source_id": "source", "spot_source_id": "source", "from": "source",
    "target": "target", "target_id": "target", "spot_target_id": "target", "to": "target",
}


def _rename_aliases(df: pd.DataFrame, aliases: Dict[str, str], required: Sequence[str]) -> pd.DataFrame:
    """Rename the first column matching each canonical name (case-insensitive); check ``required``."""
    rename = {}
    taken = set()
    for col in df.columns:
        canon = aliases.get(str(col).lower())
        if canon is not None and canon not in taken and canon not in df.columns.difference([col]):
            rename[col] = canon
            taken.add(canon)
    out = df.rename(columns=rename)
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"missing column(s) {missing}; got {list(df.columns)}")
    return out


def _radius_from_table(df: pd.DataFrame) -> np.ndarray:
    """Spot radius: ``radius``, else sqrt of Mastodon's bounding-sphere radius squared
    (``bsrs``), else the RMS of the covariance diagonal (``c_11``, ``c_22``, ``c_33``), else 1."""
    cols = {str(c).lower(): c for c in df.columns}
    if "radius" in df.columns:
        return df["radius"].to_numpy(float)
    if "bsrs" in cols:
        return np.sqrt(np.clip(df[cols["bsrs"]].to_numpy(float), 0, None))
    if all(k in cols for k in ("c_11", "c_22", "c_33")):
        tr = sum(df[cols[k]].to_numpy(float) for k in ("c_11", "c_22", "c_33"))
        return np.sqrt(np.clip(tr / 3.0, 0, None))
    return np.ones(len(df))


@dataclass
class Lineage:
    """Spots and their forward-in-time links, as flat arrays (see the module docstring)."""

    spots: pd.DataFrame
    parent: np.ndarray
    space_unit: str = "µm"
    time_unit: str = "frame"
    meta: dict = field(default_factory=dict)
    dropped_links: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["source", "target", "reason"]))

    # ------------------------------------------------------------------ construction
    def __post_init__(self):
        self.parent = np.asarray(self.parent, dtype=np.int64)
        n = len(self.spots)
        if self.parent.shape != (n,):
            raise ValueError(f"parent has shape {self.parent.shape}, expected ({n},)")
        t = self.spots["t"].to_numpy()
        has = self.parent >= 0
        if np.any(self.parent >= n) or np.any(t[self.parent[has]] >= t[has]):
            raise ValueError("every parent must be an existing spot strictly earlier in time")
        self._build_index()

    @classmethod
    def from_tables(
        cls,
        spots: pd.DataFrame,
        links: Optional[pd.DataFrame] = None,
        *,
        space_unit: str = "µm",
        time_unit: str = "frame",
        meta: Optional[dict] = None,
    ) -> "Lineage":
        """Build a lineage from a spot table and a link table (``source``/``target`` spot ids).

        Column names are matched case-insensitively against common aliases (TrackMate
        ``POSITION_X``/``FRAME``/``SPOT_SOURCE_ID``, Mastodon-Reader ``x``/``t``/
        ``source_id``, ...). Without an ``id`` column the row number is the id. Without
        ``z`` the spots lie in the plane ``z = 0``. ``links=None`` means no links, unless
        the spot table has a ``parent_id`` column (``-1``/NaN for roots).
        """
        df = spots.copy()
        if "id" not in {_SPOT_ALIASES.get(str(c).lower()) for c in df.columns}:
            df["id"] = np.arange(len(df))
        if "z" not in {_SPOT_ALIASES.get(str(c).lower()) for c in df.columns}:
            df["z"] = 0.0
        df = _rename_aliases(df, _SPOT_ALIASES, ("id", "t", "x", "y", "z"))
        df["radius"] = _radius_from_table(df)
        df["id"] = df["id"].astype(np.int64)
        if df["id"].duplicated().any():
            raise ValueError("spot ids must be unique")
        df["t"] = df["t"].astype(np.int64)
        for c in ("x", "y", "z", "radius"):
            df[c] = df[c].astype(np.float64)

        if links is None and "parent_id" in df.columns:
            pid = df["parent_id"].to_numpy(float)
            keep = np.isfinite(pid) & (pid >= 0)
            links = pd.DataFrame({"source": pid[keep].astype(np.int64), "target": df["id"].to_numpy()[keep]})
            df = df.drop(columns=["parent_id"])
        if links is None:
            links = pd.DataFrame({"source": np.zeros(0, np.int64), "target": np.zeros(0, np.int64)})
        lk = _rename_aliases(links.copy(), _LINK_ALIASES, ("source", "target"))

        df = df.sort_values(["t", "id"], kind="stable").reset_index(drop=True)
        front = ["id", "t", "z", "y", "x", "radius"]
        df = df[front + [c for c in df.columns if c not in front]]
        parent, dropped = _parent_from_links(df["id"].to_numpy(), df["t"].to_numpy(),
                                             lk["source"].to_numpy(np.int64), lk["target"].to_numpy(np.int64))
        return cls(df, parent, space_unit=space_unit, time_unit=time_unit,
                   meta=dict(meta or {}), dropped_links=dropped)

    def _build_index(self):
        n = len(self.spots)
        t = self.spots["t"].to_numpy()
        if n and np.any(np.diff(t) < 0):
            raise ValueError("spots must be sorted by t (use Lineage.from_tables)")
        self.t_min = int(t[0]) if n else 0
        self.t_max = int(t[-1]) if n else -1
        # frame_ptr[k]:frame_ptr[k+1] are the rows of frame t_min + k
        self.frame_ptr = np.searchsorted(t, np.arange(self.t_min, self.t_max + 2)).astype(np.int64)

        has = self.parent >= 0
        n_children = np.bincount(self.parent[has], minlength=n).astype(np.int64)
        self.child_ptr = np.zeros(n + 1, np.int64)
        np.cumsum(n_children, out=self.child_ptr[1:])
        order = np.argsort(self.parent[has], kind="stable")
        self.child_idx = np.flatnonzero(has)[order]
        self.n_children = n_children

        # Branches: a spot starts a branch when it is a root or its parent has != 1 child.
        starts = ~has
        starts[has] = n_children[self.parent[has]] != 1
        branch_of = np.full(n, -1, np.int64)
        branch_of[starts] = np.arange(int(starts.sum()))
        track_of = np.where(has, -1, np.arange(n))
        for k in range(len(self.frame_ptr) - 1):  # parents precede children: one pass
            sl = slice(self.frame_ptr[k], self.frame_ptr[k + 1])
            p = self.parent[sl]
            cont = (p >= 0) & ~starts[sl]
            b = branch_of[sl]
            b[cont] = branch_of[p[cont]]
            branch_of[sl] = b
            tr = track_of[sl]
            tr[p >= 0] = track_of[p[p >= 0]]
            track_of[sl] = tr
        self.branch_of = branch_of
        self.track_of = track_of
        nb = int(starts.sum())
        self.n_branches = nb
        order = np.lexsort((t, branch_of))
        self.branch_spots = order.astype(np.int64)
        counts = np.bincount(branch_of, minlength=nb) if n else np.zeros(0, np.int64)
        self.branch_ptr = np.zeros(nb + 1, np.int64)
        np.cumsum(counts, out=self.branch_ptr[1:])
        first = self.branch_spots[self.branch_ptr[:-1]]
        last = self.branch_spots[self.branch_ptr[1:] - 1]
        self.branch_first = first
        self.branch_last = last
        pf = self.parent[first]
        self.branch_parent = np.where(pf >= 0, branch_of[np.maximum(pf, 0)], -1)
        self._layout_cache = {}

    # ------------------------------------------------------------------ properties
    @property
    def n_spots(self) -> int:
        return len(self.spots)

    @property
    def n_links(self) -> int:
        return int(np.count_nonzero(self.parent >= 0))

    @property
    def roots(self) -> np.ndarray:
        return np.flatnonzero(self.parent < 0)

    @property
    def n_tracks(self) -> int:
        return int(np.count_nonzero(self.parent < 0))

    @property
    def ids(self) -> np.ndarray:
        return self.spots["id"].to_numpy()

    @property
    def positions(self) -> np.ndarray:
        """``(N, 3)`` world positions in ``(z, y, x)`` order."""
        return self.spots[["z", "y", "x"]].to_numpy(float)

    def __repr__(self):
        return (f"Lineage({self.n_spots} spots, {self.n_links} links, {self.n_branches} branches, "
                f"{self.n_tracks} tracks, t={self.t_min}..{self.t_max}, unit={self.space_unit!r})")

    # ------------------------------------------------------------------ lookups
    def index_of(self, ids) -> np.ndarray:
        """Rows of the given spot ids (``KeyError`` for an unknown id)."""
        ids = np.atleast_1d(np.asarray(ids, dtype=np.int64))
        all_ids = self.ids
        order = np.argsort(all_ids)
        pos = np.searchsorted(all_ids, ids, sorter=order)
        pos = np.minimum(pos, len(all_ids) - 1)
        rows = order[pos]
        bad = all_ids[rows] != ids
        if np.any(bad):
            raise KeyError(f"unknown spot id(s): {ids[bad][:10].tolist()}")
        return rows

    def spots_at(self, t: int) -> np.ndarray:
        """Rows of the spots in frame ``t`` (empty outside ``t_min..t_max``)."""
        k = int(t) - self.t_min
        if k < 0 or k >= len(self.frame_ptr) - 1:
            return np.zeros(0, np.int64)
        return np.arange(self.frame_ptr[k], self.frame_ptr[k + 1])

    def children(self, i: int) -> np.ndarray:
        return self.child_idx[self.child_ptr[i]:self.child_ptr[i + 1]]

    def ancestors(self, i: int) -> np.ndarray:
        """Rows from ``i`` up to its root (``i`` first)."""
        out = [int(i)]
        while self.parent[out[-1]] >= 0:
            out.append(int(self.parent[out[-1]]))
        return np.asarray(out, np.int64)

    def descendant_mask(self, rows) -> np.ndarray:
        """Boolean mask of the given spots and all their descendants (one pass over frames)."""
        mask = np.zeros(self.n_spots, bool)
        mask[np.atleast_1d(np.asarray(rows, np.int64))] = True
        for k in range(len(self.frame_ptr) - 1):
            sl = slice(self.frame_ptr[k], self.frame_ptr[k + 1])
            p = self.parent[sl]
            m = mask[sl]
            m |= (p >= 0) & mask[np.maximum(p, 0)]
            mask[sl] = m
        return mask

    def generation(self) -> np.ndarray:
        """Number of divisions between each spot and its root (root branch = 0)."""
        gen_b = np.zeros(self.n_branches, np.int64)
        # branch ids increase with the first spot's row, so parents come first
        for b in np.argsort(self.branch_first, kind="stable"):
            p = self.branch_parent[b]
            if p >= 0:
                gen_b[b] = gen_b[p] + 1
        return gen_b[self.branch_of]

    def branches(self) -> pd.DataFrame:
        """One row per branch (cell): first/last spot ids, time span, parent branch,
        number of daughters, generation, track (root id), and fate.

        ``fate`` is ``'divides'`` (>= 2 daughters), ``'ends_at_last_frame'`` (the track
        runs to ``t_max``, i.e. right-censored), or ``'disappears'`` (ends earlier: death,
        exit from the field of view, or a tracking gap). Durations of right-censored or
        root branches (which may have started before ``t_min``) are not cell-cycle lengths.
        """
        t = self.spots["t"].to_numpy()
        ids = self.ids
        first, last = self.branch_first, self.branch_last
        nchild = self.n_children[last]
        gen = self.generation()[first]
        fate = np.where(nchild >= 2, "divides",
                        np.where(t[last] == self.t_max, "ends_at_last_frame", "disappears"))
        return pd.DataFrame({
            "branch": np.arange(self.n_branches),
            "first_id": ids[first], "last_id": ids[last],
            "t_start": t[first], "t_end": t[last],
            "duration": t[last] - t[first] + 1,
            "n_spots": np.diff(self.branch_ptr),
            "parent_branch": self.branch_parent,
            "n_daughters": nchild,
            "generation": gen,
            "track": ids[self.track_of[first]],
            "fate": fate,
        })

    # ------------------------------------------------------------------ layout
    def layout(self, tree_gap: float = 1.0) -> np.ndarray:
        """TrackScheme column of every spot (float; see the module docstring)."""
        key = float(tree_gap)
        if key in self._layout_cache:
            return self._layout_cache[key]
        nb = self.n_branches
        col_b = np.zeros(nb, float)
        # children of each branch (branch graph CSR), in row order of their first spot
        has = self.branch_parent >= 0
        bp = self.branch_parent[has]
        bchild = np.flatnonzero(has)[np.lexsort((self.branch_first[has], bp))]
        bptr = np.zeros(nb + 1, np.int64)
        np.cumsum(np.bincount(bp, minlength=nb), out=bptr[1:])
        root_branches = np.flatnonzero(~has)
        root_branches = root_branches[np.lexsort((self.ids[self.branch_first[root_branches]],
                                                  self.spots["t"].to_numpy()[self.branch_first[root_branches]]))]
        next_col = 0.0
        for rb in root_branches:
            stack = [(int(rb), False)]
            while stack:
                b, done = stack.pop()
                kids = bchild[bptr[b]:bptr[b + 1]]
                if len(kids) == 0:
                    col_b[b] = next_col
                    next_col += 1.0
                elif done:
                    col_b[b] = 0.5 * (col_b[kids[0]] + col_b[kids[-1]])
                else:
                    stack.append((b, True))
                    stack.extend((int(k), False) for k in kids[::-1])
            next_col += key
        cols = col_b[self.branch_of] if self.n_spots else np.zeros(0)
        self._layout_cache[key] = cols
        return cols

    # ------------------------------------------------------------------ export
    def links(self) -> pd.DataFrame:
        """``source`` / ``target`` spot ids of every link."""
        has = self.parent >= 0
        ids = self.ids
        return pd.DataFrame({"source": ids[self.parent[has]], "target": ids[has]})

    def to_table(self) -> pd.DataFrame:
        """The spot table plus ``parent_id`` (-1 for roots), ``branch``, ``track``, ``generation``."""
        out = self.spots.copy()
        ids = self.ids
        out["parent_id"] = np.where(self.parent >= 0, ids[np.maximum(self.parent, 0)], -1)
        out["branch"] = self.branch_of
        out["track"] = ids[self.track_of]
        out["generation"] = self.generation()
        return out

    def subset(self, mask) -> "Lineage":
        """The lineage restricted to the spots in ``mask`` (links to removed spots are cut)."""
        mask = np.asarray(mask, bool)
        new_row = np.cumsum(mask) - 1
        p = self.parent[mask]
        keep = (p >= 0) & mask[np.maximum(p, 0)]
        parent = np.where(keep, new_row[np.maximum(p, 0)], -1)
        return Lineage(self.spots[mask].reset_index(drop=True), parent, space_unit=self.space_unit,
                       time_unit=self.time_unit, meta=dict(self.meta))


def _parent_from_links(ids, t, src, tgt):
    """``parent`` array from id links; flips backward links, drops same-frame and merge links."""
    n = len(ids)
    order = np.argsort(ids)
    def rows_of(v):
        pos = np.minimum(np.searchsorted(ids, v, sorter=order), max(n - 1, 0))
        r = order[pos] if n else pos
        ok = (ids[r] == v) if n else np.zeros(len(v), bool)
        return r, ok
    rs, oks = rows_of(src)
    rt, okt = rows_of(tgt)
    dropped = []
    unknown = ~(oks & okt)
    if np.any(unknown):
        dropped.append(pd.DataFrame({"source": src[unknown], "target": tgt[unknown], "reason": "unknown spot"}))
    rs, rt, s_ids, t_ids = rs[~unknown], rt[~unknown], src[~unknown], tgt[~unknown]
    back = t[rs] > t[rt]
    rs, rt = np.where(back, rt, rs), np.where(back, rs, rt)
    s_ids, t_ids = np.where(back, t_ids, s_ids), np.where(back, s_ids, t_ids)
    same = t[rs] == t[rt]
    if np.any(same):
        dropped.append(pd.DataFrame({"source": s_ids[same], "target": t_ids[same], "reason": "same frame"}))
        warnings.warn(f"Dropped {int(same.sum())} link(s) between spots of the same frame.",
                      UserWarning, stacklevel=3)
    rs, rt, s_ids, t_ids = rs[~same], rt[~same], s_ids[~same], t_ids[~same]
    # several predecessors: keep the latest (closest in time), drop the rest
    o = np.lexsort((-t[rs], rt))
    rs, rt, s_ids, t_ids = rs[o], rt[o], s_ids[o], t_ids[o]
    dup = np.zeros(len(rt), bool)
    dup[1:] = rt[1:] == rt[:-1]
    if np.any(dup):
        dropped.append(pd.DataFrame({"source": s_ids[dup], "target": t_ids[dup], "reason": "merge"}))
        warnings.warn(f"Dropped {int(dup.sum())} link(s) into spots that already have a "
                      "predecessor (merges are not lineages).", UserWarning, stacklevel=3)
    parent = np.full(n, -1, np.int64)
    parent[rt[~dup]] = rs[~dup]
    if np.any(unknown):
        warnings.warn(f"Dropped {int(unknown.sum())} link(s) to unknown spot ids.", UserWarning, stacklevel=3)
    dropped_df = (pd.concat(dropped, ignore_index=True) if dropped
                  else pd.DataFrame(columns=["source", "target", "reason"]))
    return parent, dropped_df


# ====================================================================== synthetic data


def simulate_lineage(
    n_founders: int = 4,
    n_frames: int = 60,
    cycle_frames: Tuple[int, int] = (14, 22),
    extent: Tuple[float, float, float] = (30.0, 100.0, 100.0),
    step_sd: float = 0.6,
    daughter_offset: float = 3.0,
    radius: float = 3.0,
    death_rate: float = 0.0,
    seed: int = 0,
) -> Lineage:
    """Brownian cells that divide after a uniform random cycle length (frames).

    Daughters start ``daughter_offset`` away from the mother along a random axis.
    ``death_rate`` is a per-frame probability that a cell disappears. Positions are
    reflected into ``[0, extent]`` (z, y, x). Spot ids are consecutive from 0 in
    creation order; columns ``cell`` (branch label) and ``founder``.
    """
    rng = np.random.default_rng(seed)
    ext = np.asarray(extent, float)
    rows = []  # id, t, z, y, x, parent_id, cell, founder
    cells = []  # [pos, last_id, age, cycle, cell_label, founder]
    next_id = 0
    for f in range(n_founders):
        pos = rng.uniform(0.15, 0.85, 3) * ext
        cells.append([pos, -1, 0, int(rng.integers(cycle_frames[0], cycle_frames[1] + 1)) - int(rng.integers(0, cycle_frames[0])), f"{f}", f])
    for t in range(n_frames):
        new_cells = []
        for pos, last, age, cyc, label, founder in cells:
            if death_rate and rng.random() < death_rate:
                continue
            if age >= cyc and t > 0:
                axis = rng.normal(size=3)
                axis /= np.linalg.norm(axis)
                for k, sgn in enumerate((1.0, -1.0)):
                    p = pos + sgn * 0.5 * daughter_offset * axis
                    new_cells.append([p, last, 0, int(rng.integers(cycle_frames[0], cycle_frames[1] + 1)), label + str(k), founder])
            else:
                new_cells.append([pos, last, age, cyc, label, founder])
        cells = []
        for pos, last, age, cyc, label, founder in new_cells:
            pos = pos + rng.normal(0, step_sd, 3)
            pos = np.abs(pos)
            pos = np.where(pos > ext, 2 * ext - pos, pos)
            rows.append((next_id, t, *pos, last, label, founder))
            cells.append([pos, next_id, age + 1, cyc, label, founder])
            next_id += 1
    df = pd.DataFrame(rows, columns=["id", "t", "z", "y", "x", "parent_id", "cell", "founder"])
    df["radius"] = float(radius)
    return Lineage.from_tables(df, meta={"source": "simulate_lineage", "extent": tuple(ext)})


def render_spots(
    lineage: Lineage,
    t: int,
    shape: Tuple[int, int, int],
    pixel_sizes: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    intensity: float = 1000.0,
    background: float = 100.0,
    noise_sd: float = 0.0,
    seed: Optional[int] = None,
    dtype=np.uint16,
) -> np.ndarray:
    """A ``(Z, Y, X)`` image of Gaussian nuclei (sd = radius / 2) at frame ``t``'s spots.

    Voxel centre ``i`` is at world ``i * pixel_size`` (BigDataViewer convention).
    For demos and tests; each spot only touches a box of +-3 sd.
    """
    img = np.full(shape, float(background))
    ps = np.asarray(pixel_sizes, float)
    rows = lineage.spots_at(t)
    pos = lineage.positions[rows]
    rad = lineage.spots["radius"].to_numpy()[rows]
    for p, r in zip(pos, rad):
        sd = max(r / 2.0, 1e-6)
        lo = np.maximum(np.floor((p - 3 * sd) / ps).astype(int), 0)
        hi = np.minimum(np.ceil((p + 3 * sd) / ps).astype(int) + 1, shape)
        if np.any(hi <= lo):
            continue
        g = [np.exp(-0.5 * ((np.arange(lo[a], hi[a]) * ps[a] - p[a]) / sd) ** 2) for a in range(3)]
        img[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] += intensity * g[0][:, None, None] * g[1][None, :, None] * g[2][None, None, :]
    if noise_sd:
        img += np.random.default_rng(seed).normal(0, noise_sd, img.shape)
    if np.issubdtype(np.dtype(dtype), np.integer):
        info = np.iinfo(dtype)
        img = np.clip(np.round(img), info.min, info.max)
    return img.astype(dtype)


# ====================================================================== TrackMate / MaMuT XML

_TM_STD_SPOT = {"ID", "name", "FRAME", "POSITION_X", "POSITION_Y", "POSITION_Z", "RADIUS", "POSITION_T"}


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return f


def read_trackmate_xml(path: PathLike) -> Lineage:
    """Read a TrackMate or MaMuT XML file (``<Model><AllSpots>…<AllTracks>``).

    Every spot attribute becomes a column (numeric when parseable; ``name`` stays a
    string). All tracks' edges are read (``FilteredTracks`` is recorded in
    ``meta['filtered_tracks']``, not applied). ``meta`` also holds the image file
    (``ImageData``/``filename`` + ``folder``) and the units.
    """
    spots, edges = [], []
    meta: dict = {"source": str(path)}
    filtered = []
    track = None
    for event, el in ET.iterparse(str(path), events=("start", "end")):
        tag = el.tag
        if event == "start":
            if tag == "Model":
                meta["space_unit"] = el.get("spatialunits", "µm")
                meta["time_unit"] = el.get("timeunits", "frame")
            elif tag == "Track":
                track = el.get("TRACK_ID", el.get("name"))
            continue
        if tag == "Spot":
            spots.append(dict(el.attrib))
            el.clear()
        elif tag == "Edge":
            d = dict(el.attrib)
            d["TRACK_ID"] = track
            edges.append(d)
            el.clear()
        elif tag == "TrackID":
            filtered.append(el.get("TRACK_ID"))
        elif tag == "ImageData":
            fn, folder = el.get("filename"), el.get("folder", "")
            if fn:
                meta["image_file"] = str(Path(folder) / fn) if folder else fn
        elif tag in ("SpotsInFrame", "Track"):
            el.clear()
    if not spots:
        raise ValueError(f"no <Spot> elements in {path}")
    sdf = pd.DataFrame(spots)
    for c in sdf.columns:
        if c != "name":
            conv = pd.to_numeric(sdf[c], errors="coerce")
            if conv.notna().sum() == sdf[c].notna().sum():
                sdf[c] = conv
    sdf = sdf.rename(columns={"ID": "id", "FRAME": "t", "POSITION_X": "x", "POSITION_Y": "y",
                              "POSITION_Z": "z", "RADIUS": "radius"})
    if "z" not in sdf.columns:
        sdf["z"] = 0.0
    edf = pd.DataFrame(edges) if edges else pd.DataFrame(columns=["SPOT_SOURCE_ID", "SPOT_TARGET_ID"])
    links = pd.DataFrame({"source": pd.to_numeric(edf["SPOT_SOURCE_ID"]).astype(np.int64),
                          "target": pd.to_numeric(edf["SPOT_TARGET_ID"]).astype(np.int64)})
    meta["filtered_tracks"] = filtered
    return Lineage.from_tables(sdf, links, space_unit=meta.get("space_unit", "µm"),
                               time_unit=meta.get("time_unit", "frame"), meta=meta)


def write_trackmate_xml(
    lineage: Lineage,
    path: PathLike,
    *,
    image_file: Optional[PathLike] = None,
    features: Sequence[str] = (),
) -> Path:
    """Write ``lineage`` as a minimal TrackMate/MaMuT XML file.

    Spots carry ``ID``, ``name``, ``FRAME``, ``POSITION_X/Y/Z``, ``POSITION_T``
    (= frame), ``RADIUS``, ``QUALITY`` (1), ``VISIBILITY`` (1) and the numeric
    ``features`` columns given. One ``<Track>`` per tree. ``image_file`` (e.g. the
    BigDataViewer XML) goes into ``Settings/ImageData``. Returns the path.
    """
    path = Path(path)
    sp = lineage.spots
    ids = lineage.ids
    t = sp["t"].to_numpy()
    root = ET.Element("TrackMate", version="7.0.0")
    model = ET.SubElement(root, "Model", spatialunits=lineage.space_unit, timeunits=lineage.time_unit)
    fd = ET.SubElement(model, "FeatureDeclarations")
    sf = ET.SubElement(fd, "SpotFeatures")
    for name, dim in (("QUALITY", "QUALITY"), ("POSITION_X", "POSITION"), ("POSITION_Y", "POSITION"),
                      ("POSITION_Z", "POSITION"), ("POSITION_T", "TIME"), ("FRAME", "NONE"),
                      ("RADIUS", "LENGTH"), ("VISIBILITY", "NONE"), *((f, "NONE") for f in features)):
        ET.SubElement(sf, "Feature", feature=name, name=name, shortname=name, dimension=dim,
                      isint="true" if name in ("FRAME", "VISIBILITY") else "false")
    ET.SubElement(fd, "EdgeFeatures")
    tf = ET.SubElement(fd, "TrackFeatures")
    ET.SubElement(tf, "Feature", feature="TRACK_ID", name="Track ID", shortname="ID", dimension="NONE", isint="true")
    all_spots = ET.SubElement(model, "AllSpots", nspots=str(lineage.n_spots))
    names = sp["name"].astype(str).to_numpy() if "name" in sp.columns else None
    feat_vals = {f: sp[f].to_numpy() for f in features}
    for k in range(len(lineage.frame_ptr) - 1):
        frame = lineage.t_min + k
        el = ET.SubElement(all_spots, "SpotsInFrame", frame=str(frame))
        for i in range(lineage.frame_ptr[k], lineage.frame_ptr[k + 1]):
            attrs = {
                "ID": str(int(ids[i])), "name": names[i] if names is not None else f"ID{int(ids[i])}",
                "FRAME": str(int(t[i])), "POSITION_X": repr(float(sp["x"].iat[i])),
                "POSITION_Y": repr(float(sp["y"].iat[i])), "POSITION_Z": repr(float(sp["z"].iat[i])),
                "POSITION_T": repr(float(t[i])), "RADIUS": repr(float(sp["radius"].iat[i])),
                "QUALITY": "1.0", "VISIBILITY": "1",
            }
            for f, v in feat_vals.items():
                attrs[f] = repr(float(v[i]))
            ET.SubElement(el, "Spot", attrs)
    all_tracks = ET.SubElement(model, "AllTracks")
    filt = ET.SubElement(model, "FilteredTracks")
    has = lineage.parent >= 0
    tracks = lineage.track_of
    for tid, rootrow in enumerate(lineage.roots):
        tr = ET.SubElement(all_tracks, "Track", name=f"Track_{tid}", TRACK_ID=str(tid))
        rows = np.flatnonzero(has & (tracks == rootrow))
        for r in rows:
            ET.SubElement(tr, "Edge", SPOT_SOURCE_ID=str(int(ids[lineage.parent[r]])),
                          SPOT_TARGET_ID=str(int(ids[r])))
        ET.SubElement(filt, "TrackID", TRACK_ID=str(tid))
    settings = ET.SubElement(root, "Settings")
    if image_file is not None:
        ip = Path(image_file)
        ET.SubElement(settings, "ImageData", filename=ip.name, folder=str(ip.parent),
                      nframes=str(lineage.t_max + 1))
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


# ====================================================================== Mastodon project


def read_mastodon_project_xml(path: PathLike) -> dict:
    """``project.xml`` of a ``.mastodon`` zip: image (SpimData) file, space/time units.

    The SpimData path is resolved against the project file's folder when relative.
    """
    with zipfile.ZipFile(path) as zf:
        name = next((n for n in zf.namelist() if n.endswith("project.xml")), None)
        if name is None:
            raise ValueError(f"{path} has no project.xml (not a Mastodon project?)")
        root = ET.fromstring(zf.read(name).decode("utf-8", errors="replace"))
    out = {"version": root.get("version")}
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        text = (el.text or "").strip()
        if tag == "SpimDataFile" and text:
            p = Path(text)
            out["image_file"] = str(p if p.is_absolute() else Path(path).parent / p)
        elif tag == "SpaceUnits" and text:
            out["space_unit"] = text
        elif tag == "TimeUnits" and text:
            out["time_unit"] = text
    return out


def read_mastodon(path: PathLike, *, tags: bool = True, features: bool = True) -> Lineage:
    """Read a native ``.mastodon`` project (spots, links, tags, features).

    Needs the optional ``Mastodon-Reader`` package (``pip install Mastodon-Reader``),
    a Python port of Mastodon's MATLAB importer; its spot/link tables are mapped onto
    :meth:`Lineage.from_tables`. Mastodon spots are ellipsoids; ``radius`` is the
    square root of the bounding-sphere radius squared when the table has it.
    Unverified against real projects in this branch.
    """
    try:
        from mastodon_reader import MastodonReader
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "read_mastodon needs the optional Mastodon-Reader package: pip install Mastodon-Reader. "
            "Alternatively export MaMuT XML from Mastodon (File > Export > Export to MaMuT) "
            "and use read_trackmate_xml."
        ) from exc
    mr = MastodonReader(str(path))
    spots, links = mr.read_tables()
    if tags:
        mr.read_tags(spots, links)
    if features:
        mr.read_features(spots, links)
    meta = {"source": str(path)}
    try:
        meta.update(read_mastodon_project_xml(path))
    except (KeyError, ValueError, ET.ParseError) as exc:
        logger.info("could not read project.xml of %s: %s", path, exc)
    return Lineage.from_tables(pd.DataFrame(spots), pd.DataFrame(links),
                               space_unit=meta.get("space_unit", "µm"),
                               time_unit=meta.get("time_unit", "frame"), meta=meta)


# ====================================================================== BigDataViewer XML / HDF5


def _affine_from_text(text: str) -> np.ndarray:
    v = np.asarray([float(s) for s in text.split()], float)
    if v.size != 12:
        raise ValueError(f"affine needs 12 numbers, got {v.size}")
    a = np.eye(4)
    a[:3, :] = v.reshape(3, 4)
    return a


@dataclass
class BdvDataset:
    """A BigDataViewer XML/HDF5 dataset (see :func:`open_bdv`).

    ``setups``: DataFrame (id, name, size_xyz, voxel_size_xyz, unit);
    ``timepoints``: list of ints; ``registrations``: ``{(t, setup): 4x4 world-from-voxel}``
    in BDV's xyz order.
    """

    xml_path: Path
    h5_path: Optional[Path]
    setups: pd.DataFrame
    timepoints: List[int]
    registrations: Dict[Tuple[int, int], np.ndarray]
    loader_format: str = ""

    @property
    def n_timepoints(self) -> int:
        return len(self.timepoints)

    def affine(self, t: int, setup: int = 0, level: int = 0) -> np.ndarray:
        """4x4 world-from-voxel affine (xyz) of a timepoint/setup at a resolution level.

        Level ``l`` with downsampling factors ``f`` uses BigDataViewer's default mipmap
        transform: voxel ``k`` of level ``l`` is voxel ``f * k + (f - 1) / 2`` of level 0.
        """
        a = self.registrations.get((int(t), int(setup)), np.eye(4))
        if level:
            f = np.asarray(self.levels(setup)[int(level)], float)
            m = np.eye(4)
            m[:3, :3] = np.diag(f)
            m[:3, 3] = 0.5 * (f - 1.0)
            a = a @ m
        return a

    def pixel_sizes(self, t: int = None, setup: int = 0, level: int = 0) -> Dict[str, float]:
        """Pixel sizes ``{'Z','Y','X','unit'}`` from the registration (column norms).

        Rotations/shears in the registration are not represented here (warning); use
        :meth:`world_to_voxel` for exact positions.
        """
        t = self.timepoints[0] if t is None else t
        a = self.affine(t, setup, level)[:3, :3]
        s = np.linalg.norm(a, axis=0)
        off = a - np.diag(np.diag(a))
        if np.any(np.abs(off) > 1e-6 * s.max()):
            warnings.warn("BDV registration is not axis-aligned; pixel sizes are column norms.",
                          UserWarning, stacklevel=2)
        unit = self.setups.loc[self.setups["id"] == setup, "unit"]
        return {"Z": float(s[2]), "Y": float(s[1]), "X": float(s[0]),
                "unit": str(unit.iloc[0]) if len(unit) else "µm"}

    def world_to_voxel(self, zyx: np.ndarray, t: int, setup: int = 0, level: int = 0) -> np.ndarray:
        """World ``(z, y, x)`` positions -> fractional voxel indices ``(z, y, x)`` (centres at integers)."""
        zyx = np.atleast_2d(np.asarray(zyx, float))
        inv = np.linalg.inv(self.affine(t, setup, level))
        xyz1 = np.c_[zyx[:, ::-1], np.ones(len(zyx))]
        return (xyz1 @ inv.T)[:, 2::-1]

    def levels(self, setup: int = 0) -> np.ndarray:
        """Downsampling factors ``(x, y, z)`` per resolution level (cached)."""
        cache = self.__dict__.setdefault("_levels", {})
        if setup not in cache:
            h5py = _import_h5py()
            with h5py.File(self.h5_path, "r") as f:
                cache[setup] = np.asarray(f[f"s{setup:02d}/resolutions"])
        return cache[setup]

    def read(self, t: int, setup: int = 0, level: int = 0) -> np.ndarray:
        """The ``(Z, Y, X)`` volume of timepoint ``t``, setup ``setup``, level ``level``."""
        if self.h5_path is None:
            raise NotImplementedError(f"image loader {self.loader_format!r} is not supported (HDF5 only)")
        h5py = _import_h5py()
        with h5py.File(self.h5_path, "r") as f:
            ds = f[f"t{int(t):05d}/s{int(setup):02d}/{int(level)}/cells"]
            arr = ds[()]
        if arr.dtype == np.int16:  # Java has no unsigned short: BDV stores uint16 as int16
            arr = arr.view(np.uint16)
        return arr

    def frame_source(self, setups: Sequence[int] = (0,), level: int = 0) -> Callable[[int], list]:
        """``t -> [ZYX array per setup]``: the lazy frame source of the lineage ortho viewer."""
        setups = list(setups)
        return lambda t: [self.read(t, s, level) for s in setups]

    def viewer_args(self, setups: Sequence[int] = (0,), level: int = 0) -> dict:
        """Keyword arguments for ``LineageOrthoWidget(lineage=..., **bdv.viewer_args(...))``:
        a lazy frame source at ``level``, ``n_frames``, the level's pixel sizes, a matching
        ``world_to_voxel`` (first setup's registration), and channel labels."""
        setups = list(setups)
        names = self.setups.set_index("id")["name"].to_dict()
        return {
            "frames": self.frame_source(setups, level),
            "n_frames": max(self.timepoints) + 1 if self.timepoints else 1,
            "pixel_sizes": self.pixel_sizes(None, setups[0], level),
            "world_to_voxel": lambda zyx, t: self.world_to_voxel(zyx, t, setups[0], level),
            "channel_labels": [names.get(s) or f"setup {s}" for s in setups],
        }


def _import_h5py():
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("reading BigDataViewer HDF5 needs h5py: pip install h5py") from exc
    return h5py


def open_bdv(xml_path: PathLike) -> BdvDataset:
    """Parse a BigDataViewer ``SpimData`` XML (setups, timepoints, registrations, HDF5 path).

    Each ``ViewRegistration`` is the product of its ``ViewTransform`` affines in the
    order listed (the first is applied last). Only the ``bdv.hdf5`` loader can be read.
    """
    xml_path = Path(xml_path)
    root = ET.parse(xml_path).getroot()
    base = xml_path.parent
    bp = root.find("BasePath")
    if bp is not None and (bp.text or "").strip() not in ("", "."):
        b = Path(bp.text.strip())
        base = b if (bp.get("type") == "absolute" or b.is_absolute()) else base / b
    loader = root.find("SequenceDescription/ImageLoader")
    fmt = loader.get("format", "") if loader is not None else ""
    h5 = None
    if loader is not None and loader.find("hdf5") is not None:
        el = loader.find("hdf5")
        p = Path((el.text or "").strip())
        h5 = p if (el.get("type") == "absolute" or p.is_absolute()) else base / p
    rows = []
    for vs in root.iter("ViewSetup"):
        size = vs.findtext("size")
        vox = vs.find("voxelSize")
        rows.append({
            "id": int(vs.findtext("id")),
            "name": vs.findtext("name") or "",
            "size_xyz": tuple(int(v) for v in size.split()) if size else None,
            "voxel_size_xyz": tuple(float(v) for v in vox.findtext("size").split()) if vox is not None else None,
            "unit": (vox.findtext("unit") if vox is not None else None) or "µm",
        })
    setups = pd.DataFrame(rows, columns=["id", "name", "size_xyz", "voxel_size_xyz", "unit"])
    tp = root.find("SequenceDescription/Timepoints")
    timepoints: List[int] = []
    if tp is not None:
        kind = tp.get("type", "range")
        if kind == "range":
            timepoints = list(range(int(tp.findtext("first")), int(tp.findtext("last")) + 1))
        elif kind == "list":
            timepoints = [int(v) for v in (tp.findtext("integerpattern") or "").replace(",", " ").split()]
        elif kind == "pattern":
            timepoints = _parse_tp_pattern(tp.findtext("integerpattern") or "")
    regs = {}
    for vr in root.iter("ViewRegistration"):
        a = np.eye(4)
        for vt in vr.findall("ViewTransform"):
            a = a @ _affine_from_text(vt.findtext("affine"))
        regs[(int(vr.get("timepoint")), int(vr.get("setup")))] = a
    return BdvDataset(xml_path, h5, setups, timepoints, regs, fmt)


def _parse_tp_pattern(s: str) -> List[int]:
    out: List[int] = []
    for part in s.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            rng, _, step = part.partition(":")
            a, b = (int(v) for v in rng.split("-"))
            out.extend(range(a, b + 1, int(step) if step else 1))
        else:
            out.append(int(part))
    return out
