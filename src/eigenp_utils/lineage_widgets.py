# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "anywidget",
#     "matplotlib",
#     "numpy",
#     "pandas",
#     "traitlets",
# ]
# ///
"""Linked lineage views for notebooks (anywidget; marimo and Jupyter).

Two widgets cover the core of Mastodon's interface inside a notebook:

- :class:`TrackSchemeWidget` — a canvas lineage tree in the spirit of Mastodon's
  TrackScheme (time down, one column per leaf cell; ``Lineage.layout``). Pan / zoom,
  click to select, keyboard navigation along the lineage, and level of detail: spots
  are drawn only when zoomed in, branches otherwise, and below 1.5 px per column the
  branches are aggregated per screen column (the "adaptive level of detail" of
  Mastodon's Fig. 1B). Synced state: ``selected`` (spot rows), ``current_t``.
- :class:`LineageOrthoWidget` — the package's ortho slab viewer
  (``TNIASliceWidget``) with a time axis and the spots of the current frame drawn over
  the image (circles of the sphere's cross-section with the slab, plus track tails).
  Frames come from a ``(T, Z, Y, X)`` / ``(T, C, Z, Y, X)`` array or a callable
  ``t -> ZYX array or list of channel arrays`` (e.g. ``BdvDataset.frame_source``).

:func:`link_lineage_views` links ``current_t`` <-> ``t`` and ``selected`` between them
(traitlets links, in the kernel), so a click in the tree moves the image to that cell's
frame and centres the slabs on it. Tables and plots are left to the notebook
(``mo.ui.table`` / altair on ``Lineage.to_table()`` / ``Lineage.branches()``), which
replaces Mastodon's Table and Grapher views.

Wire format & invariants
------------------------
- ``scheme`` (Bytes): ``int32[5]`` header ``(n_spots, n_branches, n_frames, t_min,
  version)``, then ``float32`` columns and ``int32`` arrays (see
  ``lineage_trackscheme.js``). Spot ids must fit in int32 (Mastodon and TrackMate ids
  do). Sent once per lineage; recolouring only resends ``spot_rgb`` (``uint8[3 n]``).
- ``selected`` holds spot *rows* of the ``Lineage`` (``Lineage.ids[rows]`` are the
  file ids). Selection set from Python is validated (in range, de-duplicated).
- Overlay geometry: world ``(z, y, x)`` -> voxel index by ``world_to_voxel`` (default:
  divide by the pixel size, the BigDataViewer convention of voxel centres at
  ``i * s``), then displayed at ``(i + 0.5) * s`` like the viewer's pixels, then through
  the panel's ``_PanelRotation`` (so ``rotate_view`` is honoured). A spot is drawn on a
  panel when its sphere intersects the slab; the drawn radius is that of the
  cross-section with the nearest slab face (full radius inside the slab).
- Rendering stays the ortho viewer's (Matplotlib -> PNG); ``t``, ``selected``,
  ``show_spots``, ``tail_frames`` and the colour version are part of the render-state
  dedup key. The frame is loaded lazily in ``_render`` when ``t`` changed, so traits
  set together render once. Display ranges and histograms come from the first frame.
- Chrome is always white (``lineage_trackscheme.css``, ``color-scheme: light``).
"""
from __future__ import annotations

import logging
import pathlib
from typing import Callable, Optional, Sequence, Union

import anywidget
import matplotlib
import numpy as np
import pandas as pd
import traitlets
from matplotlib.collections import EllipseCollection, LineCollection

try:
    from .lineage import Lineage
    from . import _ortho_widgets as _ow
    from . import _ortho_render as _or
except ImportError:  # standalone PEP 723 run
    import importlib.util as _ilu
    import sys as _sys

    def _load(name, alias):
        if alias in _sys.modules:
            return _sys.modules[alias]
        spec = _ilu.spec_from_file_location(alias, pathlib.Path(__file__).resolve().with_name(f"{name}.py"))
        mod = _ilu.module_from_spec(spec)
        _sys.modules[alias] = mod
        spec.loader.exec_module(mod)
        return mod

    Lineage = _load("lineage", "_eigenp_lineage").Lineage
    _or = _load("_ortho_render", "_eigenp_ortho_render")
    _ow = _load("_ortho_widgets", "_eigenp_ortho_widgets")

logger = logging.getLogger(__name__)
_ASSET_DIR = pathlib.Path(__file__).resolve().parent

__all__ = ["TrackSchemeWidget", "LineageOrthoWidget", "lineage_colors", "link_lineage_views"]

_WIRE_VERSION = 1


# ====================================================================== colours


def lineage_colors(lineage: Lineage, color_by: Optional[str] = "track", cmap=None) -> np.ndarray:
    """``(N, 3)`` uint8 RGB per spot.

    ``color_by``: ``'track'`` (tree; categorical), ``'generation'``, ``'branch'``, any
    spot column, or None (grey). Categorical (non-numeric, or <= 20 distinct values)
    uses ``tab20`` (``tab10`` for <= 10); numeric uses ``cmap`` (default ``viridis``)
    over the 2nd-98th percentile.
    """
    n = lineage.n_spots
    if color_by is None or n == 0:
        return np.full((n, 3), 110, np.uint8)
    if color_by == "track":
        values = lineage.track_of
        categorical = True
    elif color_by == "generation":
        values = lineage.generation()
        categorical = values.max(initial=0) < 20
    elif color_by == "branch":
        values = lineage.branch_of
        categorical = True
    else:
        if color_by not in lineage.spots.columns:
            raise KeyError(f"no spot column {color_by!r}")
        values = lineage.spots[color_by].to_numpy()
        categorical = not np.issubdtype(values.dtype, np.number) or len(pd.unique(values)) <= 20
    if categorical:
        codes, uniq = pd.factorize(values, sort=True)
        name = cmap or ("tab10" if len(uniq) <= 10 else "tab20")
        cm = matplotlib.colormaps[name]
        nc = getattr(cm, "N", 256)
        rgba = cm((codes % nc) / max(nc - 1, 1)) if nc > 20 else cm(codes % nc)
        rgba[codes < 0] = (0.6, 0.6, 0.6, 1.0)
    else:
        v = values.astype(float)
        finite = np.isfinite(v)
        lo, hi = (np.percentile(v[finite], [2, 98]) if finite.any() else (0.0, 1.0))
        x = np.clip((v - lo) / (hi - lo if hi > lo else 1.0), 0, 1)
        rgba = matplotlib.colormaps[cmap or "viridis"](x)
        rgba[~finite] = (0.6, 0.6, 0.6, 1.0)
    return np.round(np.asarray(rgba)[:, :3] * 255).astype(np.uint8)


def _encode_scheme(lineage: Lineage) -> bytes:
    n, nb = lineage.n_spots, lineage.n_branches
    nf = len(lineage.frame_ptr) - 1
    ids = lineage.ids
    if n and (ids.min() < np.iinfo(np.int32).min or ids.max() > np.iinfo(np.int32).max):
        raise ValueError("spot ids must fit in int32 for the TrackScheme widget")
    parts = [
        np.array([n, nb, nf, lineage.t_min, _WIRE_VERSION], "<i4"),
        lineage.layout().astype("<f4"),
        lineage.spots["t"].to_numpy().astype("<i4"),
        lineage.parent.astype("<i4"),
        lineage.branch_of.astype("<i4"),
        lineage.branch_ptr.astype("<i4"),
        lineage.branch_spots.astype("<i4"),
        lineage.branch_parent.astype("<i4"),
        lineage.frame_ptr.astype("<i4"),
        ids.astype("<i4"),
    ]
    return b"".join(p.tobytes() for p in parts)


def _check_rows(value, n):
    rows = []
    seen = set()
    for v in value:
        i = int(v)
        if i != v or not (0 <= i < n):
            raise traitlets.TraitError(f"selected rows must be integers in [0, {n}), got {v!r}")
        if i not in seen:
            seen.add(i)
            rows.append(i)
    return rows


# ====================================================================== TrackScheme


class TrackSchemeWidget(anywidget.AnyWidget):
    """Interactive lineage tree (see the module docstring).

    Parameters
    ----------
    lineage : Lineage
    color_by : str or None
        Passed to :func:`lineage_colors`.
    height : int
        Canvas height in CSS pixels.
    """

    _esm = _ASSET_DIR.joinpath("lineage_trackscheme.js").read_text(encoding="utf-8")
    _css = _ASSET_DIR.joinpath("lineage_trackscheme.css").read_text(encoding="utf-8")

    scheme = traitlets.Bytes(b"").tag(sync=True)
    spot_rgb = traitlets.Bytes(b"").tag(sync=True)
    selected = traitlets.List(traitlets.Int()).tag(sync=True)
    current_t = traitlets.Int(0).tag(sync=True)
    height = traitlets.Int(500).tag(sync=True)
    centre_request = traitlets.Int(0).tag(sync=True)

    def __init__(self, lineage: Lineage, color_by: Optional[str] = "track", cmap=None, height: int = 500, **kwargs):
        super().__init__(**kwargs)
        self.lineage = lineage
        self.colors = lineage_colors(lineage, color_by, cmap)
        self.color_by = color_by
        self.height = int(height)
        self.scheme = _encode_scheme(lineage)
        self.spot_rgb = self.colors.tobytes()
        self.current_t = int(lineage.t_min)

    @traitlets.validate("selected")
    def _validate_selected(self, proposal):
        return _check_rows(proposal["value"], self.lineage.n_spots if hasattr(self, "lineage") else 2**62)

    @traitlets.validate("current_t")
    def _validate_t(self, proposal):
        if not hasattr(self, "lineage"):
            return proposal["value"]
        return int(min(max(proposal["value"], self.lineage.t_min), max(self.lineage.t_max, self.lineage.t_min)))

    # -------------------------------------------------------------- Python API
    @property
    def selected_ids(self) -> np.ndarray:
        """File ids of the selected spots."""
        return self.lineage.ids[np.asarray(self.selected, np.int64)] if self.selected else np.zeros(0, np.int64)

    def select(self, ids=None, *, rows=None, centre: bool = True):
        """Select spots by file id (or by row), move ``current_t`` to the last one, and
        (``centre``) scroll the tree to it."""
        if (ids is None) == (rows is None):
            raise TypeError("give exactly one of ids or rows")
        rows = self.lineage.index_of(ids) if ids is not None else np.atleast_1d(np.asarray(rows, np.int64))
        with self.hold_trait_notifications():
            self.selected = [int(r) for r in rows]
            if len(rows):
                self.current_t = int(self.lineage.spots["t"].iat[int(rows[-1])])
        if centre and len(rows):
            self.centre_request += 1

    def select_subtree(self):
        """Extend the selection to every descendant of the selected spots."""
        if self.selected:
            self.selected = np.flatnonzero(self.lineage.descendant_mask(self.selected)).tolist()

    def select_lineage(self):
        """Select the ancestors and descendants of the selected spots (their whole lineage path)."""
        if not self.selected:
            return
        mask = self.lineage.descendant_mask(self.selected)
        for r in self.selected:
            mask[self.lineage.ancestors(r)] = True
        self.selected = np.flatnonzero(mask).tolist()

    def selection_table(self) -> pd.DataFrame:
        """``Lineage.to_table()`` rows of the selected spots."""
        return self.lineage.to_table().iloc[list(self.selected)]

    def set_color_by(self, color_by: Optional[str], cmap=None):
        """Recolour the spots (resends only the colours)."""
        self.colors = lineage_colors(self.lineage, color_by, cmap)
        self.color_by = color_by
        self.spot_rgb = self.colors.tobytes()


# ====================================================================== image + spots


class LineageOrthoWidget(_ow.TNIASliceWidget):
    """Ortho slab viewer over time with the lineage's spots overlaid.

    Parameters
    ----------
    frames : array or callable
        ``(T, Z, Y, X)`` (or ``(T, C, Z, Y, X)`` with ``channel_axis=1``) indexed by
        the lineage's frame number, or ``t -> (Z, Y, X) array | list of them``.
    lineage : Lineage
    t : int, optional
        Initial frame (default ``lineage.t_min``).
    n_frames : int, optional
        Number of frames of a callable source (default ``lineage.t_max + 1``).
    world_to_voxel : callable, optional
        ``(zyx_world (N,3), t) -> zyx voxel indices`` (e.g. ``BdvDataset.world_to_voxel``).
        Default: divide by the pixel sizes.
    colors : (N, 3) uint8, optional
        Spot colours (default ``lineage_colors(lineage, 'track')``).
    tail_frames : int
        Length of the track tails (0 hides them).
    follow_selection : bool
        On a selection change, go to the last selected spot's frame and centre the slabs on it.
    **kwargs
        Passed to :class:`TNIASliceWidget` (``pixel_sizes``, ``slabs_thickness``, ...).
    """

    t = traitlets.Int(0)
    selected = traitlets.List(traitlets.Int())
    show_spots = traitlets.Bool(True)
    tail_frames = traitlets.Int(5)
    spot_linewidth = traitlets.Float(1.2)
    _colors_version = traitlets.Int(0)

    _RENDER_STATE_TRAITS = _ow.TNIASliceWidget._RENDER_STATE_TRAITS + (
        "t", "selected", "show_spots", "tail_frames", "spot_linewidth", "_colors_version",
    )

    def __init__(
        self,
        frames: Union[np.ndarray, Callable],
        lineage: Lineage,
        *,
        t: Optional[int] = None,
        n_frames: Optional[int] = None,
        channel_axis: Optional[int] = None,
        world_to_voxel: Optional[Callable] = None,
        colors: Optional[np.ndarray] = None,
        tail_frames: int = 5,
        follow_selection: bool = True,
        **kwargs,
    ):
        self.lineage = lineage
        if callable(frames):
            self._source = frames
            self._n_frames = int(n_frames if n_frames is not None else lineage.t_max + 1)
        else:
            arr = frames
            if channel_axis is not None:
                if channel_axis != 1 or arr.ndim != 5:
                    raise ValueError("array frames with channels must be (T, C, Z, Y, X) with channel_axis=1")
                self._source = lambda tt: [arr[tt, c] for c in range(arr.shape[1])]
            elif arr.ndim in (3, 4):
                self._source = lambda tt: arr[tt]
            else:
                raise ValueError(f"frames must be (T, Z, Y, X) or (T, C, Z, Y, X); got shape {arr.shape}")
            self._n_frames = int(arr.shape[0])
        t0 = int(lineage.t_min if t is None else t)
        self._t_loaded = t0
        self._world_to_voxel = world_to_voxel
        self._spot_colors = (lineage_colors(lineage, "track") if colors is None
                             else np.asarray(colors, np.uint8).reshape(lineage.n_spots, 3))
        self.follow_selection = bool(follow_selection)
        # Python-only traits, set before the first render (no observers yet)
        self.tail_frames = int(tail_frames)
        self.t = t0
        super().__init__(self._load(t0), **kwargs)

    # -------------------------------------------------------------- frames
    def _load(self, t):
        if not (0 <= t < self._n_frames):
            raise IndexError(f"frame {t} outside 0..{self._n_frames - 1}")
        im = self._source(int(t))
        if isinstance(im, (list, tuple)):
            im = [np.asarray(c) for c in im]
            return im if len(im) > 1 else im[0]
        return np.asarray(im)

    @traitlets.validate("t")
    def _validate_t(self, proposal):
        n = getattr(self, "_n_frames", None)
        v = int(proposal["value"])
        return v if n is None else int(min(max(v, 0), n - 1))

    @traitlets.validate("selected")
    def _validate_selected(self, proposal):
        return _check_rows(proposal["value"], self.lineage.n_spots)

    def set_colors(self, colors: np.ndarray):
        self._spot_colors = np.asarray(colors, np.uint8).reshape(self.lineage.n_spots, 3)
        self._colors_version += 1

    def _init_observers(self):
        self.observe(self._on_selected, names=["selected"])
        self.observe(self._render_wrapper, names=["t", "selected", "show_spots", "tail_frames",
                                                  "spot_linewidth", "_colors_version"])
        super()._init_observers()

    def _on_selected(self, change):
        if not self.follow_selection or not change["new"]:
            return
        r = int(change["new"][-1])
        tt = int(self.lineage.spots["t"].iat[r])
        vox = self._voxel(self.lineage.positions[[r]], tt)[0]
        with self.hold_trait_notifications():
            self.t = tt
            for axis, v in zip("zyx", vox):
                n = self._axis_size(axis)
                self._translate_slab(axis, int(min(max(round(v), 0), n - 1)))

    def _voxel(self, zyx, t):
        if self._world_to_voxel is not None:
            return np.asarray(self._world_to_voxel(zyx, t), float).reshape(-1, 3)
        return zyx / np.array([self.sz, self.sy, self.sx])

    # -------------------------------------------------------------- render
    def _render(self):
        if self.t != self._t_loaded:
            im = self._load(self.t)
            new_shape = (im[0].shape if isinstance(im, list) else im.shape)
            if tuple(new_shape[-3:]) != tuple(self.dims):
                raise ValueError(f"frame {self.t} has shape {new_shape}, expected {self.dims}")
            self.im_orig = im
            self._t_loaded = self.t
        fig = super()._render()
        if fig is not None and self.show_spots:
            self._draw_spots(fig)
        return fig

    def _draw_spots(self, fig):
        lin = self.lineage
        t = self._t_loaded
        rows = lin.spots_at(t)
        if len(rows) == 0:
            return
        s = np.array([self.sz, self.sy, self.sx])
        vox = self._voxel(lin.positions[rows], t)
        disp = (vox + 0.5) * s  # displayed physical (z, y, x)
        radius = lin.spots["radius"].to_numpy()[rows]
        colors = self._spot_colors[rows] / 255.0
        sel = np.isin(rows, np.asarray(self.selected, np.int64))
        slab = {
            "z": ((self.z_start) * self.sz, (self.z_end + 1) * self.sz),
            "y": ((self.y_start) * self.sy, (self.y_end + 1) * self.sy),
            "x": ((self.x_start) * self.sx, (self.x_end + 1) * self.sx),
        }
        # tails: positions of the ancestors over the last tail_frames frames
        tails = None
        if self.tail_frames > 0:
            chain = [rows]
            cur = rows
            for _ in range(int(self.tail_frames)):
                p = lin.parent[cur]
                p = np.where(p >= 0, p, cur)
                chain.append(p)
                cur = p
            chain = np.stack(chain, axis=1)  # (n, k+1) rows; repeated at roots
            flat = chain.ravel()
            tt = lin.spots["t"].to_numpy()[flat]
            tv = np.empty((len(flat), 3))
            for tu in np.unique(tt):  # world_to_voxel may depend on t
                m = tt == tu
                tv[m] = self._voxel(lin.positions[flat[m]], int(tu))
            tails = ((tv + 0.5) * s).reshape(chain.shape[0], chain.shape[1], 3)

        planes = {"xy": (fig.axXY, 2, 1, "z"), "zy": (fig.axZY, 0, 1, "x"), "xz": (fig.axXZ, 2, 0, "y")}
        for plane, (ax, iu, iv, out) in planes.items():
            if ax is None:
                continue
            g = self._panel_geometry(plane)
            lo, hi = slab[out]
            c = disp[:, "zyx".index(out)]
            d = np.maximum(0.0, np.maximum(lo - c, c - hi))
            vis = d < radius
            if not np.any(vis):
                continue
            r_eff = np.sqrt(np.clip(radius[vis] ** 2 - d[vis] ** 2, 0, None))
            u, v = g.forward(disp[vis, iu], disp[vis, iv])
            xy = np.column_stack([np.asarray(u, float), np.asarray(v, float)])
            lw = np.where(sel[vis], 2.6 * self.spot_linewidth, self.spot_linewidth)
            ec = np.where(sel[vis][:, None], np.array([1.0, 0.0, 1.0]), colors[vis])
            ax.add_collection(EllipseCollection(
                2 * r_eff, 2 * r_eff, np.zeros(len(r_eff)), units="xy", offsets=xy,
                offset_transform=ax.transData, facecolors="none", edgecolors=ec, linewidths=lw,
            ))
            if tails is not None:
                tu, tv_ = g.forward(tails[vis, :, iu].ravel(), tails[vis, :, iv].ravel())
                segs = np.stack([np.asarray(tu, float), np.asarray(tv_, float)], axis=-1).reshape(-1, tails.shape[1], 2)
                ax.add_collection(LineCollection(segs, colors=colors[vis], linewidths=0.8 * self.spot_linewidth, alpha=0.8))


# ====================================================================== linking


def link_lineage_views(scheme: TrackSchemeWidget, *viewers: LineageOrthoWidget, colors: bool = True):
    """Link a TrackScheme to ortho viewers: ``current_t`` <-> ``t`` and ``selected``
    (both ways), and (``colors``) the viewers follow ``scheme.set_color_by``.

    Returns the traitlets link objects (``.unlink()`` to undo).
    """
    links = []
    for v in viewers:
        if v.lineage is not scheme.lineage:
            raise ValueError("the views must show the same Lineage object")
        links.append(traitlets.link((scheme, "current_t"), (v, "t")))
        links.append(traitlets.link((scheme, "selected"), (v, "selected")))
        if colors:
            v.set_colors(scheme.colors)
            scheme.observe(lambda change, v=v: v.set_colors(scheme.colors), names=["spot_rgb"])
    return links
