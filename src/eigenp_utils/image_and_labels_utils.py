# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy",
#     "scipy",
#     "scikit-image",
# ]
# ///
"""3D/2D segmentation, label outlines, plane sampling, and projection helpers.

Design & Invariants
-------------------
- **Pixel sizes**: Resolved via ``_pixel_sizes_to_spacing`` ->
  ``_conventions.resolve_pixel_sizes`` (dict/sequence/scalar in µm; dict ``unit``
  converted to µm; missing Z with known Y/X takes ``min(Y, X)`` with a
  warning; other missing axes default to 1.0 with a warning; non-finite or
  non-positive sizes raise).
- **``voronoi_otsu_labeling``**: Runs in float32 without ``[0, 1]`` rescaling of
  integers (float64 for extreme scales), drops voxel-space ``compactness=0.5``,
  keeps border seeds (``exclude_border=False``), detects masked seeds via
  ``'dog'`` (default), ``'gaussian'``, or ``'edt'`` with physical Euclidean
  open-ball NMS (``min_distance=spot_sigma`` via 2-stage check + ``KDTree``),
  thresholds via 512-bin histograms (``'otsu'``, ``'multiotsu'``, ``'li'``,
  ``'triangle'``), splits only multi-seed connected components in tight
  bounding boxes (``'hybrid'`` 50/50 normalized anisotropic EDT+intensity
  watershed default, or ``'voronoi'``, ``'edt'``, ``'intensity'``), keeps
  unseeded foreground components (``keep_unseeded=True``), returns contiguous
  ``int32`` IDs ``1..N``, and lazily accelerates Gaussian blur, float
  histogram, and masked 3x3 maxima via ``_voronoi_numba.py``
  (``backend='auto'|'scipy'|'numba'``).
- **``label_outlines(labels, *, in_plane=True, width=1)``**: Returns outlines
  keeping each label's ID (Euclidean ball footprint grey erosion/dilation,
  ``reflect`` edges so border-cut labels remain open). ``width=1`` matches
  ``np.where(find_boundaries(mode='inner'), labels, 0)``. 3D defaults to
  per-Z-slice (``in_plane=True``) because 3D outlines fill each object's top
  and bottom caps; note that thick-slab max projections still stack outlines
  into filled nuclei.
- **Sampling & morphology**: Samplers share ``method='nearest'|'linear'|'cubic'``
  and ``cval`` (``'bicubic'`` is deprecated; unknown names raise).
  ``sample_volume_plane`` returns ``{'Z': offset, 'Y': u, 'X': v}`` and
  prefilters for ``'cubic'``. ``fit_plane_ransac`` accepts ``seed=``;
  ``generate_morphological_surface_mask`` accepts 2D or 3D masks;
  ``create_ellipsoid_struct`` has keyword-only ``ndim=3``.
- **Projections & masking**: ``windowed_slice_projection(operation='average')``
  divides each window by the number of in-bounds slices (edge windows are not
  dimmed by zero padding). ``crop_edges`` zeroes border fractions and returns
  the same array shape (it does not crop).
"""
import inspect
import logging
import warnings
from itertools import product
from typing import Optional, Tuple, Dict, List, Union

import numpy as np
import scipy.ndimage as ndi
from scipy.ndimage import uniform_filter, map_coordinates
from scipy import ndimage
from scipy.spatial import KDTree
from collections.abc import Iterable
from scipy.interpolate import RegularGridInterpolator
from skimage import filters, feature, segmentation
from skimage.segmentation import expand_labels

from ._conventions import UM, check_zyx_input, resolve_pixel_sizes, warn_deprecated

logger = logging.getLogger(__name__)

#: Interpolation names shared by the samplers, mapped to spline orders
_INTERPOLATION_ORDERS = {'nearest': 0, 'linear': 1, 'cubic': 3}


def _interpolation_order(name, param, stacklevel=4):
    """Spline order for 'nearest' | 'linear' | 'cubic' ('bicubic': deprecated alias of 'cubic')."""
    if name == 'bicubic':
        warn_deprecated(f"{param}='bicubic'", f"{param}='cubic'", stacklevel=stacklevel)
        name = 'cubic'
    if name not in _INTERPOLATION_ORDERS:
        raise ValueError(
            f"{param} must be one of 'nearest', 'linear' or 'cubic', got {name!r}."
        )
    return _INTERPOLATION_ORDERS[name]


def _warn_spacing_alias(stacklevel):
    """FutureWarning for the legacy `spacing=` parameter; `stacklevel` counts from warn_deprecated."""
    warn_deprecated("spacing=", "pixel_sizes=", stacklevel=stacklevel)


def _pixel_sizes_to_spacing(pixel_sizes, ndim: int, stacklevel: int = 2) -> tuple[float, ...]:
    """
    Per-axis spacing in µm (the last `ndim` of Z, Y, X) from a dict, a sequence or a scalar.

    Parsed by the package's shared parser (`_conventions.resolve_pixel_sizes`):
    dict keys are case-insensitive and a dict's 'unit' (nm, mm, cm, ...) is
    converted to µm; a (Z, Y, X) sequence also works for 2D. A missing Z with
    known Y and X takes the finest of them (isotropic voxels assumed); other
    missing or None axes (e.g. from uncalibrated readers) fall back to 1.0.
    Both warn, naming the axis. A unit that is not a length unit warns and the
    values are used as µm. Non-finite or non-positive sizes raise ValueError.
    `stacklevel` is the one the calling function would use for its own warnings.

    Changed (D01, 2026-11): units are converted to µm (the 'unit' key used to
    be ignored, so nm sizes were read as µm); a missing Z takes the finest of
    Y/X instead of 1.0; a missing dict key warns like a None entry (it used to
    fall back to 1.0 silently).
    """
    keys = ('Z', 'Y', 'X')[-ndim:]
    values, _, unit = resolve_pixel_sizes(pixel_sizes, ndim, stacklevel=stacklevel + 1)
    if unit != UM:
        warnings.warn(
            f"pixel_sizes unit {unit!r} is not a length unit; its values are used as µm.",
            UserWarning, stacklevel=stacklevel + 1
        )
    missing = [k for k, v in zip(keys, values) if v is None]
    if missing:
        warnings.warn(
            f"pixel_sizes has no value for axis {', '.join(missing)}; using 1.0 for it.",
            UserWarning, stacklevel=stacklevel + 1
        )
    return tuple(1.0 if v is None else float(v) for v in values)


def _parse_sigma_arg(value, name: str, ndim: int) -> tuple[float, ...]:
    """Parse a non-negative finite scalar or per-axis sigma sequence."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative number or length-{ndim} sequence, got {value!r}.")
    if isinstance(value, (int, float, np.number)):
        fval = float(value)
        if not np.isfinite(fval) or fval < 0:
            raise ValueError(f"{name} must be finite and >= 0, got {value!r}.")
        return (fval,) * ndim
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        seq = list(value)
        if len(seq) != ndim:
            raise ValueError(f"{name} must have length {ndim} for {ndim}D input, got {len(seq)}.")
        out = []
        for item in seq:
            if isinstance(item, bool) or not isinstance(item, (int, float, np.number)):
                raise ValueError(f"{name} entries must be finite numbers >= 0, got {item!r}.")
            fitem = float(item)
            if not np.isfinite(fitem) or fitem < 0:
                raise ValueError(f"{name} entries must be finite and >= 0, got {item!r}.")
            out.append(fitem)
        return tuple(out)
    raise ValueError(f"{name} must be a non-negative number or length-{ndim} sequence, got {value!r}.")


def _get_voronoi_numba_backend(backend: str):
    """Resolve optional numba accelerator for `voronoi_otsu_labeling`."""
    if backend not in ("auto", "scipy", "numba"):
        raise ValueError(f"backend must be 'auto', 'scipy', or 'numba', got {backend!r}.")
    if backend == "scipy":
        return None
    try:
        from . import _voronoi_numba
        return _voronoi_numba
    except ImportError as exc:
        if backend == "numba":
            raise ImportError(
                'voronoi_otsu_labeling(backend="numba") needs numba: pip install "eigenp-utils[fast]"'
            ) from exc
        return None


def _gaussian_blur(arr, sigmas, nb=None, output=None, truncate: float = 4.0):
    """Separable Gaussian blur (reflect boundaries), dispatching to Numba when available."""
    if not any(s > 0 for s in sigmas):
        if output is not None:
            if output is not arr:
                np.copyto(output, arr)
            return output
        return arr
    if nb is not None and arr.ndim in (2, 3) and arr.flags.c_contiguous:
        return nb.gaussian_filter_separable(arr, sigmas, truncate=truncate, out=output)
    return ndi.gaussian_filter(arr, sigma=sigmas, mode="reflect", truncate=truncate, output=output)


def _histogram_float(arr, lo: float, hi: float, nbins: int = 512, nb=None):
    """Compute exact (counts, bin_centers) histogram over [lo, hi]."""
    if nb is not None and arr.flags.c_contiguous:
        counts = nb.histogram_float(arr, lo, hi, nbins)
        edges = np.linspace(lo, hi, nbins + 1, dtype=np.float64)
    else:
        counts, edges = np.histogram(arr, bins=nbins, range=(lo, hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    return counts, centers


def _threshold_li_hist(counts: np.ndarray, centers: np.ndarray, lo: float, hi: float) -> float:
    """Fast iterative Li minimum cross-entropy threshold from a histogram."""
    c_pos = centers - lo
    w = counts.astype(np.float64)
    total_w = float(w.sum())
    if total_w <= 0:
        return lo
    t_next = float(np.sum(w * c_pos) / total_w)
    tol = (hi - lo) / 4096.0
    t_curr = -2.0 * tol
    for _ in range(64):
        if abs(t_next - t_curr) <= tol:
            break
        t_curr = t_next
        fg = c_pos > t_curr
        bg = ~fg
        wb = float(w[bg].sum())
        wf = float(w[fg].sum())
        if wb <= 0 or wf <= 0:
            break
        mean_b = float(np.sum(w[bg] * c_pos[bg])) / wb
        mean_f = float(np.sum(w[fg] * c_pos[fg])) / wf
        if mean_b <= 0 or mean_f <= mean_b:
            break
        t_next = (mean_b - mean_f) / (np.log(mean_b) - np.log(mean_f))
    return lo + t_next


def _threshold_triangle_hist(counts: np.ndarray, centers: np.ndarray) -> float:
    """Zack et al. (1977) triangle threshold from a histogram (matches skimage)."""
    h = counts.astype(np.float64)
    nbins = len(h)
    nz = np.flatnonzero(h)
    if nz.size == 0:
        return float(centers[0])
    arg_peak = int(np.argmax(h))
    peak_h = float(h[arg_peak])
    arg_lo, arg_hi = int(nz[0]), int(nz[-1])
    if arg_lo == arg_hi:
        return float(centers[arg_lo])
    flip = (arg_peak - arg_lo) < (arg_hi - arg_peak)
    if flip:
        h = h[::-1]
        arg_lo = nbins - arg_hi - 1
        arg_peak = nbins - arg_peak - 1
    width = arg_peak - arg_lo
    if width <= 0:
        return float(centers[arg_lo])
    x1 = np.arange(width, dtype=np.float64)
    y1 = h[arg_lo:arg_peak]
    norm = np.hypot(peak_h, width)
    length = (peak_h / norm) * x1 - (width / norm) * y1
    arg_level = int(np.argmax(length)) + arg_lo
    if flip:
        arg_level = nbins - arg_level - 1
    return float(centers[arg_level])


def _compute_threshold(work: np.ndarray, threshold, nb=None) -> float:
    """Compute scalar threshold for `work`."""
    if callable(threshold):
        return float(threshold(work))
    if isinstance(threshold, (int, float, np.number)) and not isinstance(threshold, bool):
        return float(threshold)
    lo, hi = float(work.min()), float(work.max())
    if hi <= lo:
        return hi
    counts, centers = _histogram_float(work, lo, hi, nbins=512, nb=nb)
    if threshold == "otsu":
        return float(filters.threshold_otsu(hist=(counts, centers)))
    if threshold == "multiotsu":
        if int(np.count_nonzero(counts)) >= 3:
            return float(filters.threshold_multiotsu(hist=(counts, centers), classes=3)[0])
        return float(filters.threshold_otsu(hist=(counts, centers)))
    if threshold == "li":
        return _threshold_li_hist(counts, centers, lo, hi)
    if threshold == "triangle":
        return _threshold_triangle_hist(counts, centers)
    raise ValueError(f"Unsupported threshold {threshold!r}.")


def _cc_edt(sub_mask: np.ndarray, sl: tuple[slice, ...], full_shape: tuple[int, ...], sp: tuple[float, ...]) -> np.ndarray:
    """Exact anisotropic EDT of one connected component inside its bounding box.

    Pads by 1 False voxel only on bbox faces strictly inside `full_shape` so the
    result matches full-volume `ndi.distance_transform_edt(mask, sampling=sp)`
    bit-for-bit on every voxel of the component.
    """
    pad_width = tuple(
        (1 if s.start > 0 else 0, 1 if s.stop < n else 0)
        for s, n in zip(sl, full_shape)
    )
    if any(a or b for a, b in pad_width):
        padded = np.pad(sub_mask, pad_width, mode="constant", constant_values=False)
        edt_pad = ndi.distance_transform_edt(padded, sampling=sp)
        unpad = tuple(slice(a, a + sz) for (a, _), sz in zip(pad_width, sub_mask.shape))
        return edt_pad[unpad]
    return ndi.distance_transform_edt(sub_mask, sampling=sp)


def _local_max_2stage_and_nms(
    score: np.ndarray,
    mask: np.ndarray,
    sp: tuple[float, ...],
    min_dist_um: float,
    positive_only: bool = False,
    nb=None,
) -> np.ndarray:
    """Exact 2-stage masked local maxima over physical Euclidean ball + descending NMS."""
    ndim = score.ndim
    if nb is not None and ndim in (2, 3) and score.flags.c_contiguous and mask.flags.c_contiguous:
        cand_mask = nb.local_max_3x3_masked(score, mask)
    else:
        m3 = ndi.maximum_filter(score, size=3, mode="nearest")
        cand_mask = mask & (score == m3)
    if positive_only:
        cand_mask &= score > 0

    r_eff = min_dist_um * (1.0 - 1e-9)
    half_w = tuple(int(np.floor(r_eff / s)) for s in sp)
    if any(h > 1 for h in half_w):
        # Fast pre-filter with inscribed box (strictly inside the Euclidean ball) when noisy
        inscr_h = tuple(max(1, int(np.floor(r_eff / (np.sqrt(ndim) * s)))) for s in sp)
        if any(h > 1 for h in inscr_h) and int(np.count_nonzero(cand_mask)) > 10_000:
            m_inscr = ndi.maximum_filter(score, size=tuple(2 * h + 1 for h in inscr_h), mode="nearest")
            cand_mask &= score == m_inscr

    cands = np.argwhere(cand_mask)
    if len(cands) == 0:
        return cands

    if any(h >= 1 for h in half_w):
        grids = np.meshgrid(
            *[np.arange(-h, h + 1, dtype=np.float64) * s for h, s in zip(half_w, sp)],
            indexing="ij",
        )
        ball = sum(g * g for g in grids) < (r_eff * r_eff)
        if int(ball.sum()) > 1:
            kept = []
            shape = score.shape
            for p in cands:
                starts = [max(0, int(c) - h) for c, h in zip(p, half_w)]
                stops = [min(n, int(c) + h + 1) for c, h, n in zip(p, half_w, shape)]
                wsl = tuple(slice(a, b) for a, b in zip(starts, stops))
                bsl = tuple(
                    slice(h - (int(c) - a), h + (b - int(c)))
                    for c, h, a, b in zip(p, half_w, starts, stops)
                )
                if score[tuple(p)] >= score[wsl][ball[bsl]].max():
                    kept.append(p)
            pts = np.asarray(kept, dtype=np.intp) if kept else np.empty((0, ndim), dtype=np.intp)
        else:
            pts = cands
    else:
        pts = cands

    if len(pts) <= 1:
        return pts

    vals = score[tuple(pts.T)]
    pts = pts[np.argsort(-vals, kind="stable")]
    phys = pts * np.asarray(sp, dtype=np.float64)
    nbrs = KDTree(phys).query_ball_point(phys, r=r_eff, p=2)
    keep = np.ones(len(pts), dtype=bool)
    for i, nbr_list in enumerate(nbrs):
        if not keep[i]:
            continue
        for j in nbr_list:
            if j > i:
                keep[j] = False
    return pts[keep]


def _block_or_downsample(mask: np.ndarray, factors: tuple[int, ...]) -> np.ndarray:
    """Downsample boolean mask by block-OR aligned with strided slices `0::f`."""
    pad = tuple((0, (-n) % f) for n, f in zip(mask.shape, factors))
    work = np.pad(mask, pad, mode="constant", constant_values=False) if any(p[1] > 0 for p in pad) else mask
    reshape_dims = []
    for n, f in zip(work.shape, factors):
        reshape_dims.extend([n // f, f])
    return work.reshape(reshape_dims).any(axis=tuple(range(1, 2 * mask.ndim, 2)))


def _detect_seeds(
    work: np.ndarray,
    raw_copy: Optional[np.ndarray],
    mask: np.ndarray,
    cc: np.ndarray,
    objs: list,
    sp: tuple[float, ...],
    spot_sig_px: tuple[float, ...],
    out_sig_px: tuple[float, ...],
    min_dist_um: float,
    seed_method: str,
    nb=None,
) -> np.ndarray:
    """Detect seed coordinates (N, ndim) inside foreground mask."""
    ndim = work.ndim
    if seed_method == "edt":
        all_pts = []
        edt_smooth_sig = tuple(0.5 * ss for ss in spot_sig_px)
        for c_id, sl in enumerate(objs, start=1):
            if sl is None:
                continue
            sub_mask = (cc[sl] == c_id)
            sub_edt = _cc_edt(sub_mask, sl, work.shape, sp).astype(work.dtype, copy=False)
            if any(s > 0 for s in edt_smooth_sig):
                sub_edt = ndi.gaussian_filter(sub_edt, sigma=edt_smooth_sig, mode="nearest")
            pts = _local_max_2stage_and_nms(sub_edt, sub_mask, sp, min_dist_um, positive_only=False, nb=None)
            if len(pts) > 0:
                for ax, s in enumerate(sl):
                    pts[:, ax] += s.start
                all_pts.append(pts)
        return np.vstack(all_pts) if all_pts else np.empty((0, ndim), dtype=np.intp)

    can_chain = all(ss >= os for ss, os in zip(spot_sig_px, out_sig_px))
    if can_chain and work.size >= 500_000:
        ds = tuple(2 if (ss >= 3.5 and os >= 1.5 and n >= 16) else 1 for ss, os, n in zip(spot_sig_px, out_sig_px, work.shape))
    else:
        ds = (1,) * ndim

    use_ds = any(d > 1 for d in ds)
    if use_ds:
        sl_ds = tuple(slice(None, None, d) for d in ds)
        work_w = np.ascontiguousarray(work[sl_ds])
        mask_w = np.ascontiguousarray(_block_or_downsample(mask, ds))
        sp_w = tuple(s * d for s, d in zip(sp, ds))
        out_sig_w = tuple(os / d for os, d in zip(out_sig_px, ds))
        spot_sig_w = tuple(ss / d for ss, d in zip(spot_sig_px, ds))
    else:
        work_w = work
        mask_w = mask
        sp_w = sp
        out_sig_w = out_sig_px
        spot_sig_w = spot_sig_px

    if can_chain:
        rem1 = tuple(np.sqrt(max(0.0, ss * ss - os * os)) for ss, os in zip(spot_sig_w, out_sig_w))
        if any(r > 0 for r in rem1):
            g1 = _gaussian_blur(work_w, rem1, nb=nb)
            g1_owned = True
        else:
            g1 = work_w
            g1_owned = False
    else:
        g1 = _gaussian_blur(raw_copy, spot_sig_w, nb=nb)
        g1_owned = g1 is not raw_copy

    has_spot_blur = any(ss > 0 for ss in spot_sig_w)
    if seed_method == "dog" and has_spot_blur:
        rem2 = tuple(np.sqrt(1.6 * 1.6 - 1.0) * ss for ss in spot_sig_w)
        g2 = _gaussian_blur(g1, rem2, nb=nb)
        if g1_owned:
            g1 -= g2
            score = g1
        else:
            score = g1 - g2
        del g2
        positive_only = True
    else:
        score = g1
        positive_only = False

    pts_w = _local_max_2stage_and_nms(score, mask_w, sp_w, min_dist_um, positive_only=positive_only, nb=nb)
    if not use_ds or len(pts_w) == 0:
        return pts_w

    # Snap downsampled seed coordinates to brightest foreground voxel in their full-res block
    snapped = np.empty_like(pts_w)
    shape = work.shape
    for i, p in enumerate(pts_w):
        bsl = tuple(slice(int(c) * d, min(n, (int(c) + 1) * d)) for c, d, n in zip(p, ds, shape))
        m_blk = mask[bsl]
        if m_blk.any():
            w_blk = np.where(m_blk, work[bsl], -np.inf)
            local_off = np.unravel_index(int(np.argmax(w_blk)), m_blk.shape)
            snapped[i] = [s.start + off for s, off in zip(bsl, local_off)]
        else:
            snapped[i] = [int(c) * d for c, d in zip(p, ds)]
    return snapped


def _split_connected_components(
    cc: np.ndarray,
    n_cc: int,
    objs: list,
    work: np.ndarray,
    pts: np.ndarray,
    sp: tuple[float, ...],
    split_method: str,
    keep_unseeded: bool,
) -> np.ndarray:
    """Assign contiguous int32 labels `1..N`, splitting only multi-seed components."""
    if len(pts) > 0:
        seed_cc = cc[tuple(pts.T)]
        valid = seed_cc > 0
        pts = pts[valid]
        seed_cc = seed_cc[valid]
    else:
        seed_cc = np.empty(0, dtype=np.int32)

    counts = np.bincount(seed_cc, minlength=n_cc + 1)
    if len(seed_cc) > 0:
        order = np.argsort(seed_cc, kind="stable")
        seed_cc_s = seed_cc[order]
        pts_s = pts[order]
        starts = np.searchsorted(seed_cc_s, np.arange(n_cc + 2))
    else:
        pts_s = pts
        starts = np.zeros(n_cc + 2, dtype=np.intp)

    # First pass for 1-seed (and optional 0-seed) components via single LUT remap
    lut = np.zeros(n_cc + 1, dtype=np.int32)
    next_id = 1
    multi_ccs = []
    for c_id in range(1, n_cc + 1):
        cnt = int(counts[c_id])
        if cnt == 1 or (cnt == 0 and keep_unseeded):
            lut[c_id] = next_id
            next_id += 1
        elif cnt >= 2:
            multi_ccs.append(c_id)

    out = lut[cc]
    full_shape = cc.shape

    for c_id in multi_ccs:
        sl = objs[c_id - 1]
        if sl is None:
            continue
        sub_mask = (cc[sl] == c_id)
        local_pts = pts_s[starts[c_id]:starts[c_id + 1]].copy()
        for ax, s in enumerate(sl):
            local_pts[:, ax] -= s.start

        # Deduplicate seeds if downsampled block-snapping mapped two to one voxel
        if len(local_pts) > 1:
            _, uniq_idx = np.unique(local_pts, axis=0, return_index=True)
            if len(uniq_idx) < len(local_pts):
                local_pts = local_pts[np.sort(uniq_idx)]

        n_s = len(local_pts)
        if n_s == 1:
            out[sl][sub_mask] = next_id
            next_id += 1
            continue

        local_ids = np.arange(next_id, next_id + n_s, dtype=np.int32)
        next_id += n_s

        if split_method == "voronoi":
            seed_inv = np.ones(sub_mask.shape, dtype=bool)
            seed_inv[tuple(local_pts.T)] = False
            _, idx = ndi.distance_transform_edt(seed_inv, sampling=sp, return_indices=True)
            seed_grid = np.zeros(sub_mask.shape, dtype=np.int32)
            seed_grid[tuple(local_pts.T)] = local_ids
            out[sl][sub_mask] = seed_grid[tuple(idx)][sub_mask]
        elif split_method == "edt":
            sub_edt = _cc_edt(sub_mask, sl, full_shape, sp).astype(np.float32, copy=False)
            markers = np.zeros(sub_mask.shape, dtype=np.int32)
            markers[tuple(local_pts.T)] = local_ids
            sub_lab = segmentation.watershed(-sub_edt, markers, mask=sub_mask, compactness=0)
            out[sl][sub_mask] = sub_lab[sub_mask]
        elif split_method == "intensity":
            markers = np.zeros(sub_mask.shape, dtype=np.int32)
            markers[tuple(local_pts.T)] = local_ids
            sub_lab = segmentation.watershed(-work[sl], markers, mask=sub_mask, compactness=0)
            out[sl][sub_mask] = sub_lab[sub_mask]
        else:  # "hybrid"
            sub_edt = _cc_edt(sub_mask, sl, full_shape, sp).astype(np.float32, copy=False)
            e_max = float(sub_edt.max())
            if e_max > 0:
                sub_edt /= e_max
            sub_int = work[sl]
            fg_vals = sub_int[sub_mask]
            lo_i, hi_i = float(fg_vals.min()), float(fg_vals.max())
            if hi_i > lo_i:
                sub_int_n = (sub_int - lo_i) / (hi_i - lo_i)
            else:
                sub_int_n = np.zeros_like(sub_int, dtype=np.float32)
            comb = 0.5 * sub_edt + 0.5 * sub_int_n
            markers = np.zeros(sub_mask.shape, dtype=np.int32)
            markers[tuple(local_pts.T)] = local_ids
            sub_lab = segmentation.watershed(-comb, markers, mask=sub_mask, compactness=0)
            out[sl][sub_mask] = sub_lab[sub_mask]

    return out


def voronoi_otsu_labeling(
    image,
    spot_sigma=2,
    outline_sigma=2,
    spacing=None,
    pixel_sizes=None,
    *,
    min_distance=None,
    threshold="otsu",
    seed_method="dog",
    split_method="hybrid",
    keep_unseeded=True,
    backend="auto",
):
    """
    Segment rounded objects/nuclei in 2D or 3D using smoothed thresholding and
    seed-based splitting (Voronoi-Otsu-Labeling).

    Parameters:
    - image: Input image array (2D or 3D, (Z)YX order).
    - spot_sigma: Sigma for the Gaussian smoothing used in seed detection. Scalar or
            per-axis sequence. Interpreted in µm if `pixel_sizes` is provided,
            otherwise in pixels.
    - outline_sigma: Sigma for the Gaussian smoothing used to build the foreground
            mask and intensity relief. Scalar or per-axis sequence (in µm when
            `pixel_sizes` is provided).
    - spacing: Deprecated alias of `pixel_sizes` (FutureWarning; removed in 0.1.0).
    - pixel_sizes: Optional dict mapping dimension to pixel size, e.g.,
            {'Z': 1.0, 'Y': 0.5, 'X': 0.5}, or a per-axis sequence in (Z)YX order.
    - min_distance: Minimum Euclidean separation between seeds (in µm when
            `pixel_sizes` is provided, else pixels). Defaults to `spot_sigma`
            (or `min(spot_sigma)` for tuples), falling back to `min(pixel_sizes)`
            if `spot_sigma` is 0.
    - threshold: Foreground threshold method or value: ``'otsu'`` (default),
            ``'multiotsu'`` (lower threshold of 3-class Otsu, resilient to bright
            outliers), ``'li'``, ``'triangle'``, a numeric threshold, or a callable
            mapping the outline-blurred array to a scalar threshold.
    - seed_method: Seed detection filter: ``'dog'`` (Difference of Gaussians,
            default — resists bleed from brighter touching neighbors),
            ``'gaussian'`` (classic smoothed intensity peaks), or ``'edt'``
            (smoothed anisotropic Euclidean distance transform maxima).
    - split_method: How multi-seed connected components are split:
            ``'hybrid'`` (default — watershed on 0.5 * normalized anisotropic EDT +
            0.5 * normalized intensity inside each touching component),
            ``'voronoi'`` (exact anisotropic Euclidean nearest-seed bisector),
            ``'edt'`` (pure shape EDT watershed), or ``'intensity'`` (normalized
            intensity watershed).
    - keep_unseeded: If True (default), foreground connected components with no
            detected peak are kept as single objects instead of being dropped.
    - backend: Execution backend for separable Gaussian blurs, histograms, and
            3x3 masked local maxima: ``'auto'`` (use optional Numba kernels when
            installed, else SciPy/NumPy), ``'scipy'``, or ``'numba'``.

    Returns:
    - labels: Contiguously labeled ``int32`` mask (``0`` is background, objects are
            numbered ``1..N``).

    Changed (D01, 2026-11): `pixel_sizes` go through the package's shared parser
    (`_conventions.resolve_pixel_sizes`): a dict's 'unit' (nm, mm, cm, ...) is
    converted to µm (it used to be ignored), a missing Z next to known Y/X takes
    the finest of them instead of 1.0, a missing dict key warns, 'pixel' units
    count as unknown, strings / booleans raise ValueError, and a scalar means
    isotropic voxels.

    Changed (D08, 2026-11): `spacing=` emits a FutureWarning (it was a
    DeprecationWarning, which Python hides when attributed to library code).

    Changed (D31, 2026-11): an xarray.DataArray with more than 3 dims (e.g. the
    STCZYX output of load_image) raises TypeError; select one image with
    ``eigenp_utils.image_io.to_zyx`` first. 2-D / 3-D DataArrays work as before.

    Changed (2026-12): Upgraded pipeline for dtype/scale invariance, physical
    anisotropy, speed, and memory: processes in float32 without [0, 1] rescaling
    of integers, drops the scale- and anisotropy-dependent ``compactness=0.5``
    watershed penalty, detects seeds only inside the foreground mask using DoG
    by default with physical Euclidean ``min_distance=spot_sigma``, splits only
    multi-seed connected components in tight bounding boxes via ``'hybrid'``
    EDT+intensity watershed (with ``'voronoi'``, ``'edt'``, ``'intensity'``
    opt-in), keeps unseeded foreground components by default, returns contiguous
    ``int32`` labels ``1..N``, and adds ``threshold``, ``seed_method``,
    ``split_method``, ``keep_unseeded``, and ``backend`` keyword options.
    """
    check_zyx_input(image, "voronoi_otsu_labeling")
    if spacing is not None:
        _warn_spacing_alias(stacklevel=4)
        if pixel_sizes is None:
            pixel_sizes = spacing

    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError(f"voronoi_otsu_labeling takes a 2D or 3D (Z)YX image, got {arr.ndim}-D.")

    if pixel_sizes is not None:
        sp = _pixel_sizes_to_spacing(pixel_sizes, arr.ndim)
    else:
        sp = (1.0,) * arr.ndim

    spot_sigma_phys = _parse_sigma_arg(spot_sigma, "spot_sigma", arr.ndim)
    outline_sigma_phys = _parse_sigma_arg(outline_sigma, "outline_sigma", arr.ndim)
    spot_sig_px = tuple(s / ax for s, ax in zip(spot_sigma_phys, sp))
    out_sig_px = tuple(s / ax for s, ax in zip(outline_sigma_phys, sp))

    if min_distance is None:
        min_dist_um = float(min(spot_sigma_phys))
        if min_dist_um <= 0:
            min_dist_um = float(min(sp))
    else:
        if isinstance(min_distance, bool) or not isinstance(min_distance, (int, float, np.number)):
            raise ValueError(f"min_distance must be a positive finite number, got {min_distance!r}.")
        min_dist_um = float(min_distance)
        if not np.isfinite(min_dist_um) or min_dist_um <= 0:
            raise ValueError(f"min_distance must be a positive finite number, got {min_distance!r}.")

    if seed_method not in ("dog", "gaussian", "edt"):
        raise ValueError(f"seed_method must be 'dog', 'gaussian', or 'edt', got {seed_method!r}.")
    if split_method not in ("hybrid", "voronoi", "edt", "intensity"):
        raise ValueError(
            f"split_method must be 'hybrid', 'voronoi', 'edt', or 'intensity', got {split_method!r}."
        )
    if isinstance(threshold, str):
        if threshold not in ("otsu", "multiotsu", "li", "triangle"):
            raise ValueError(
                f"threshold must be 'otsu', 'multiotsu', 'li', 'triangle', a number, or callable; got {threshold!r}."
            )
    elif not callable(threshold):
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.number)) or not np.isfinite(threshold):
            raise ValueError(
                f"threshold must be 'otsu', 'multiotsu', 'li', 'triangle', a number, or callable; got {threshold!r}."
            )

    nb = _get_voronoi_numba_backend(backend)

    if arr.size == 0:
        return np.zeros(arr.shape, dtype=np.int32)

    # Prepare contiguous float32/float64 working copy without integer [0, 1] rescaling
    has_nonfinite = False
    nonfinite_mask = None
    if np.issubdtype(arr.dtype, np.floating):
        finite_mask = np.isfinite(arr)
        has_nonfinite = not bool(np.all(finite_mask))
        if has_nonfinite:
            warnings.warn(
                "voronoi_otsu_labeling encountered non-finite (NaN/inf) values; treating them as background.",
                UserWarning,
                stacklevel=2,
            )
            if not np.any(finite_mask):
                return np.zeros(arr.shape, dtype=np.int32)
            finite_vals = arr[finite_mask]
            arr_lo, arr_hi = float(finite_vals.min()), float(finite_vals.max())
            nonfinite_mask = ~finite_mask
        else:
            arr_lo, arr_hi = float(arr.min()), float(arr.max())
        if arr.dtype == np.float64 and (
            abs(arr_lo) > 1e30 or abs(arr_hi) > 1e30 or (0.0 < arr_hi - arr_lo < 1e-30)
        ):
            work_dtype = np.float64
        else:
            work_dtype = np.float32
        work = (
            np.ascontiguousarray(np.where(finite_mask, arr, arr_lo), dtype=work_dtype)
            if has_nonfinite
            else np.array(arr, dtype=work_dtype, order="C", copy=True)
        )
    else:
        work_dtype = np.float32
        work = np.array(arr, dtype=work_dtype, order="C", copy=True)

    can_chain = all(ss >= os for ss, os in zip(spot_sig_px, out_sig_px))
    raw_copy = work.copy() if (seed_method in ("dog", "gaussian") and not can_chain) else None

    # Step 1: In-place Gaussian blur for foreground mask and watershed outline
    _gaussian_blur(work, out_sig_px, nb=nb, output=work)

    # Step 2: Fast histogram thresholding
    lo, hi = float(work.min()), float(work.max())
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.int32)
    thresh_val = _compute_threshold(work, threshold, nb=nb)
    mask = work > thresh_val
    if has_nonfinite:
        mask[nonfinite_mask] = False
    if not mask.any():
        return np.zeros(arr.shape, dtype=np.int32)

    # Step 3: Label foreground connected components first
    cc, n_cc = ndi.label(mask, output=np.int32)
    objs = ndi.find_objects(cc)

    # Step 4: Detect seeds only inside foreground mask
    pts = _detect_seeds(
        work, raw_copy, mask, cc, objs, sp, spot_sig_px, out_sig_px, min_dist_um, seed_method, nb=nb
    )
    del mask, raw_copy

    # Step 5: Contiguous relabeling + tight-bbox splitting of multi-seed components
    return _split_connected_components(
        cc, n_cc, objs, work, pts, sp, split_method=split_method, keep_unseeded=bool(keep_unseeded)
    )


def label_outlines(labels, *, in_plane=True, width=1):
    """
    Outlines of a label image that keep each label's id (0 elsewhere).

    A pixel of label ``l`` (non-zero) is on the outline when a pixel with a
    different value (another label or background 0) lies within ``width``
    pixels of it (Euclidean distance between pixel centres). Outlines therefore
    lie inside their own label, so ``out[out > 0] == labels[out > 0]``, and two
    touching labels each get their own outline. Pixels beyond the image edge
    count as the edge label, so a label cut by the image border is open there.

    With ``width=1`` this equals
    ``np.where(skimage.segmentation.find_boundaries(labels, mode='inner'), labels, 0)``
    (face-connected neighbours), computed on each Z slice when ``in_plane`` is True.

    Parameters:
    - labels: Integer (or boolean) label image, 2D or 3D in (Z)YX order; 0 is background.
    - in_plane: 3D only. True (default) computes the outlines of each
            Z slice on its own (neighbours along Y and X only); False computes them
            in 3D (neighbours along Z as well). Ignored for 2D input.
            In 3D, the first and last slice of every object are (almost) entirely
            outline, so XY slices and projections show filled caps instead of rings.
            In-plane outlines are rings in XY, but in XZ / YZ views an object's flat
            top and bottom are left open. In either mode, a max projection over a
            thick slab stacks the outlines of many slices and fills objects in.
    - width: Outline thickness in pixels (an integer >= 1), measured inwards.

    Returns:
    - outlines: Array of the same shape and dtype as `labels`, holding each
            outline pixel's label id and 0 elsewhere.

    Added (2026-12).
    """
    check_zyx_input(labels, "label_outlines")
    labels = np.asarray(labels)
    if labels.ndim not in (2, 3):
        raise ValueError(f"label_outlines takes a 2D or 3D (Z)YX label image, got {labels.ndim}-D.")
    if not (np.issubdtype(labels.dtype, np.integer) or labels.dtype == bool):
        raise TypeError(
            f"label_outlines takes an integer label image, got dtype {labels.dtype}; "
            "convert it with labels.astype(np.int32) if its values are label ids."
        )
    if isinstance(width, bool) or not isinstance(width, (int, np.integer)) or width < 1:
        raise ValueError(f"width must be an integer >= 1, got {width!r}.")

    # Euclidean ball of radius `width` (the face-connected cross for width=1)
    fp_ndim = 2 if (labels.ndim == 2 or in_plane) else 3
    r = np.arange(-width, width + 1)
    grids = np.meshgrid(*([r] * fp_ndim), indexing='ij')
    footprint = sum(g * g for g in grids) <= width * width
    if footprint.ndim < labels.ndim:
        footprint = footprint[None]  # no extent along Z: each slice on its own

    work = labels.view(np.uint8) if labels.dtype == bool else labels
    # Interior: every pixel within the footprint has the same value (min == max == own).
    # Erosion and dilation run one after the other to hold one temporary at a time.
    interior = ndi.grey_erosion(work, footprint=footprint) == work
    interior &= ndi.grey_dilation(work, footprint=footprint) == work

    edge = ~interior
    edge &= labels != 0
    outlines = np.zeros_like(labels)
    outlines[edge] = labels[edge]
    return outlines


def windowed_slice_projection(nuclei_image, window_size=11, axis=0, operation='max', pixel_sizes=None):
    """
    Apply a thick z-slice operation on a given image array, with the option to either average or take the maximum across the window.
    Assumes the input volume is in (Z, Y, X) order.

    Parameters:
        nuclei_image (np.ndarray): The input 3D image array, expected in (Z, Y, X) order.
        window_size (int or float): The size of the window for the thick slice operation.
            If `pixel_sizes` is provided, this is assumed to be in physical units.
        axis (int): The axis along which to perform the operation. Default is 0 (Z-axis).
        operation (str): Operation to perform on the slices. Options are 'average' or 'max'.
            'average' averages the slices of each window that lie inside the volume, so
            the first and last slices are not dimmed by the padding.
        pixel_sizes (dict, optional): Dictionary specifying physical pixel dimensions, e.g., {'Z': 0.79, 'Y': 0.468, 'X': 0.468}.

    The window (in pixels after the conversion from physical units) is at least 1
    and odd: an even size is widened by one pixel so the window is centred.

    Returns:
        np.ndarray: An image array with the thick z-slice operation applied: the
        input dtype for 'max', float64 for 'average'.

    Changed (R7-09, 2026-11): widening an even window is logged at DEBUG level on the
    module logger instead of printed.

    Changed (D01, 2026-11): `pixel_sizes` go through the package's shared parser
    (`_conventions.resolve_pixel_sizes`): a dict's 'unit' (nm, mm, cm, ...) is
    converted to µm (it used to be ignored), a missing Z next to known Y/X takes
    the finest of them instead of 1.0, a missing dict key warns, 'pixel' units
    count as unknown, strings / booleans raise ValueError, and a scalar means
    isotropic voxels.

    Changed (D31, 2026-11): an xarray.DataArray with more than 3 dims (e.g. the
    STCZYX output of load_image) raises TypeError; select one image with
    ``eigenp_utils.image_io.to_zyx`` first. 2-D / 3-D DataArrays work as before.
    """
    check_zyx_input(nuclei_image, "windowed_slice_projection")
    if operation not in ('max', 'average'):
        raise ValueError(f"operation must be 'max' or 'average', got {operation!r}.")

    if pixel_sizes is None:
        warnings.warn("pixel_sizes not provided; defaulting to isotropic pixel size of 1.0.", UserWarning, stacklevel=2)

    if pixel_sizes is not None:
        pixel_size_axis = _pixel_sizes_to_spacing(pixel_sizes, nuclei_image.ndim)[axis]
        window_size = int(round(window_size / pixel_size_axis))
    else:
        window_size = int(window_size)

    if window_size < 1:
        window_size = 1

    if window_size % 2 == 0:
        window_size += 1
        logger.debug("Using window_size: %d (an odd number is needed)", window_size)

    # Calculate the margin to adjust the slicing
    margin = window_size // 2

    # Pad the image along the specified axis. For 'max', pad with the image minimum so
    # padding never wins over real (possibly negative) values at the edges.
    pad_width = [(0, 0)] * nuclei_image.ndim
    pad_width[axis] = (margin, margin)
    pad_value = np.min(nuclei_image) if operation == 'max' else 0
    padded_image = np.pad(nuclei_image, pad_width=pad_width, mode='constant', constant_values=pad_value)

    # Initialize output image with zeros of the appropriate data type for the operation
    if operation == 'max':
        nuclei_image_thick = np.full_like(nuclei_image, np.min(nuclei_image), dtype=nuclei_image.dtype)
    else:
        nuclei_image_thick = np.zeros_like(nuclei_image, dtype=np.float64)

    # Apply the sliding window and perform the specified operation
    indices = [slice(None)] * nuclei_image.ndim
    for i in range(window_size):
        indices[axis] = slice(i, i + nuclei_image.shape[axis])
        current_slice = padded_image[tuple(indices)]
        if operation == 'max':
            nuclei_image_thick = np.maximum(nuclei_image_thick, current_slice)
        else:
            nuclei_image_thick += current_slice

    # Finalize the operation: divide by the number of real slices in each window, so
    # windows that overlap the zero padding at the ends are not dimmed
    if operation == 'average':
        n = nuclei_image.shape[axis]
        k = np.arange(n)
        counts = np.minimum(k + margin, n - 1) - np.maximum(k - margin, 0) + 1
        shape = [1] * nuclei_image.ndim
        shape[axis] = n
        nuclei_image_thick /= counts.reshape(shape)

    return nuclei_image_thick


def optimized_entire_labels_touching_mask(labels_data, mask, distance=10, pixel_sizes=None):
    """
    Optimized function to mask labels that touch the provided mask.
    Assumes `labels_data` and `mask` are provided in (Z, Y, X) order.

    Parameters:
        labels_data (np.ndarray): The input label image array, expected in (Z, Y, X) order.
        mask (np.ndarray): The mask array indicating regions of interest, expected in (Z, Y, X) order.
        distance (int or float): The distance to dilate labels before finding touching ones.
            If `pixel_sizes` is provided, this is assumed to be in physical units.
        pixel_sizes (dict, optional): Dictionary specifying physical pixel dimensions, e.g., {'Z': 0.79, 'Y': 0.468, 'X': 0.468}.

    Returns:
        np.ndarray: A filtered label array where only entire labels touching the mask are retained.

    Changed (R7-15, 2026-11): the always-true ``np.isin(dilated, labels)`` test (a
    full-volume sort) is gone; the result is unchanged.

    Changed (D01, 2026-11): `pixel_sizes` go through the package's shared parser
    (`_conventions.resolve_pixel_sizes`): a dict's 'unit' (nm, mm, cm, ...) is
    converted to µm (it used to be ignored), a missing Z next to known Y/X takes
    the finest of them instead of 1.0, a missing dict key warns, 'pixel' units
    count as unknown, strings / booleans raise ValueError, and a scalar means
    isotropic voxels.
    """
    if pixel_sizes is None:
        warnings.warn("pixel_sizes not provided; defaulting to isotropic pixel size of 1.0.", UserWarning, stacklevel=2)

    # Expand labels
    if pixel_sizes is not None:
        spacing = _pixel_sizes_to_spacing(pixel_sizes, labels_data.ndim)
        if 'spacing' not in inspect.signature(expand_labels).parameters:
            raise NotImplementedError(
                "Anisotropic expansion requires scikit-image >= 0.21.0 for the `spacing` parameter. "
                "Uniform pixel fallback causes severe structural distortion."
            )
        dilated_labels_data = expand_labels(labels_data, distance=distance, spacing=spacing)
    else:
        dilated_labels_data = expand_labels(labels_data, distance=distance)

    # Find all labels whose expansion touches the mask (every dilated value is a
    # label of labels_data or 0, so no membership test is needed)
    touching_labels = np.unique(dilated_labels_data[mask > 0])
    touching_labels = touching_labels[touching_labels != 0]

    # Create a mask for the entire extent of touching labels
    entire_touching_labels_mask = np.isin(labels_data, touching_labels)

    # Apply the mask to include entire labels
    optimized_entire_touching_labels = labels_data * entire_touching_labels_mask

    return optimized_entire_touching_labels


def sample_intensity_around_points(image_3d, points_3d, diameter=5, pixel_sizes=None):
    """
    Sample intensities around given points in a 3D image using an optimized mean filter.
    Assumes `image_3d` and `points_3d` are provided in (Z, Y, X) order.

    Parameters:
        image_3d (np.ndarray): The input 3D image array, expected in (Z, Y, X) order.
        points_3d (np.ndarray or list): The coordinates of points to sample, expected in (Z, Y, X) order.
        diameter (int or float): The diameter of the cube around each point to compute the mean intensity.
            If `pixel_sizes` is provided, this is assumed to be in physical units.
        pixel_sizes (dict, optional): Dictionary mapping dimension to pixel size, e.g., {'Z': 1.0, 'Y': 0.5, 'X': 0.5}.

    The window along each axis is the odd number of pixels nearest to `diameter`
    (diameter 3 px -> 3, 4 px -> 5, 5 px -> 5). Means are computed in float64.

    Returns:
        list: A list of sampled mean intensities (Python floats) for each point.
        Out-of-bounds points will have NaN. (A list, unlike the ndarrays the other
        samplers return; kept because callers compare it with lists.)

    Changed (D01, 2026-11): `pixel_sizes` go through the package's shared parser
    (`_conventions.resolve_pixel_sizes`): a dict's 'unit' (nm, mm, cm, ...) is
    converted to µm (it used to be ignored), a missing Z next to known Y/X takes
    the finest of them instead of 1.0, a missing dict key warns, 'pixel' units
    count as unknown, strings / booleans raise ValueError, and a scalar means
    isotropic voxels.
    """
    points_3d = np.asarray(points_3d, dtype=np.float64)
    if points_3d.ndim == 1 and points_3d.size in (0, image_3d.ndim):
        # [] or a single flat point [z, y, x]
        points_3d = points_3d.reshape(-1, image_3d.ndim)
    if points_3d.ndim != 2 or points_3d.shape[1] != image_3d.ndim:
        raise ValueError(f"points_3d must have shape (N, {image_3d.ndim}), got {points_3d.shape}.")

    # Heuristic warning for likely XYZ vs ZYX mismatch
    if len(points_3d) > 0 and image_3d.ndim == 3 and points_3d.ndim == 2 and points_3d.shape[1] == 3:
        max_coords = np.max(points_3d, axis=0)
        shape = image_3d.shape

        # Check if Z-coord is out of bounds but would fit if it were X, and X-coord fits but would fit in Z if swapped
        out_of_bounds_zyx = (max_coords[0] >= shape[0])
        fits_if_xyz = (max_coords[2] < shape[0]) and (max_coords[0] < shape[2])

        if out_of_bounds_zyx and fits_if_xyz:
            warnings.warn(
                "Points appear to be in (X, Y, Z) order. "
                "The maximum Z coordinate exceeds the image Z dimension, but would fit if swapped with X. "
                "Please ensure points are in (Z, Y, X) order to match the image.",
                UserWarning,
                stacklevel=2
            )

    if pixel_sizes is None:
        warnings.warn("pixel_sizes not provided; defaulting to isotropic pixel size of 1.0.", UserWarning, stacklevel=2)

    # Compute filter dimensions in pixel units cleanly
    if pixel_sizes is not None:
        spacing = _pixel_sizes_to_spacing(pixel_sizes, image_3d.ndim)
    else:
        spacing = [1.0] * image_3d.ndim

    filter_size = []
    for s in spacing:
        # Diameter in pixels, rounded half up (round() is banker's rounding: 2.5 -> 2)
        n = max(1, int(np.floor(diameter / s + 0.5)))
        # Window size must be odd to center perfectly on the coordinate point
        filter_size.append(n if n % 2 == 1 else n + 1)

    filter_size = tuple(filter_size)

    # Use 'reflect' or 'nearest' to ensure boundary points are not diluted by zero-padding.
    # Filter in float64: uniform_filter outputs the input dtype, so integer images
    # had their means truncated (Poisson(5) uint16 -> ~3.9).
    filtered_image = uniform_filter(image_3d, size=filter_size, mode='reflect', output=np.float64)

    # Vectorize point sampling:
    # Round points and ensure they are within valid image bounds
    points_3d = np.round(points_3d).astype(int)
    valid_mask = (points_3d >= 0) & (points_3d < np.array(image_3d.shape)[np.newaxis, :])
    valid_mask = np.all(valid_mask, axis=1)

    valid_points = points_3d[valid_mask]
    # Extract valid results using a single operation
    valid_results = filtered_image[tuple(valid_points.T)]  # Transpose to index correctly

    # Assign NaN for out-of-bounds points
    results = np.full(points_3d.shape[0], np.nan)
    results[valid_mask] = valid_results

    return results.tolist()


def sample_intensity_along_surface_normals(
    image: np.ndarray,
    surface_points_grid: np.ndarray,
    thickness: float = 3.0,
    num_steps: int = 5,
    interpolation: str = 'nearest',
    pixel_sizes: Optional[Union[Dict[str, float], List[float], np.ndarray]] = None,
    cval: float = 0.0,
) -> np.ndarray:
    """
    Samples an image along the normals of a precomputed surface grid, accounting for physical pixel sizes.

    Parameters:
    -----------
    image : ndarray
        The 3D image volume to sample from. Assumed to be in (Z, Y, X) order.
    surface_points_grid : ndarray
        3D array of shape (U, V, 3) representing the spatial coordinates of the mesh in pixel space.
        The last dimension must correspond to (Z, Y, X) coordinates. U and V must be
        at least 2 (normals come from the grid's gradients).
    thickness : float, optional
        The total sampling distance along the normal vector, centered at the surface point.
        Measured in physical units (if `pixel_sizes` is provided) or pixel units. Default is 3.
    num_steps : int, optional
        The number of discrete points to sample along the specified `thickness`.
        If `num_steps` is greater than `thickness`, this results in subpixel sampling. Default is 5.
    interpolation : str, optional
        'nearest' (order 0, default), 'linear' (order 1) or 'cubic' (order 3), the
        names `sample_volume_plane` uses. 'bicubic' is a deprecated alias of 'cubic'.
        Other names raise ValueError.
    pixel_sizes : dict, list or ndarray, optional
        Dictionary specifying physical pixel dimensions, e.g., {'Z': 0.79, 'Y': 0.468, 'X': 0.468}.
        If provided, normals and offsets are computed in physical space. Assumes Z, Y, X order.
    cval : float, optional
        Value of samples outside the volume (default 0, which cannot be told apart
        from a real zero; pass np.nan with a float image to mark them).

    Returns:
    --------
    sampled_3d : ndarray
        A 3D array of shape (U, V, num_steps) containing the sampled intensities
        (the image dtype; scipy rounds and clamps integer output).

    Changed (R7-10, 2026-11): 'linear' and 'cubic' are accepted ('linear', 'cubic'
    and any other name silently used 'nearest'); unknown names raise ValueError;
    'bicubic' warns (FutureWarning, removed in 0.1.0); new `cval`. A grid with a
    single row or column raises ValueError (np.gradient crashed).

    Changed (D01, 2026-11): `pixel_sizes` go through the package's shared parser
    (`_conventions.resolve_pixel_sizes`): a dict's 'unit' (nm, mm, cm, ...) is
    converted to µm (it used to be ignored), a missing Z next to known Y/X takes
    the finest of them instead of 1.0, a missing dict key warns, 'pixel' units
    count as unknown, strings / booleans raise ValueError, and a scalar means
    isotropic voxels.
    """
    order = _interpolation_order(interpolation, 'interpolation', stacklevel=4)
    surface_points_grid = np.asarray(surface_points_grid, dtype=np.float64)
    if surface_points_grid.ndim != 3 or surface_points_grid.shape[-1] != 3 \
            or min(surface_points_grid.shape[:2]) < 2:
        raise ValueError(
            "surface_points_grid must have shape (U, V, 3) with U and V at least 2, got "
            f"{surface_points_grid.shape}."
        )
    spacing = _ensure_pixel_size_array(pixel_sizes)

    # 1. Convert grid to physical space for accurate normal computation
    physical_grid = surface_points_grid * spacing

    # 2. Estimate Normals numerically using gradients over the physical grid structure
    t_u = np.gradient(physical_grid, axis=0)
    t_v = np.gradient(physical_grid, axis=1)

    physical_normals = np.cross(t_u, t_v)
    norms = np.linalg.norm(physical_normals, axis=2, keepdims=True)
    physical_normals = np.divide(physical_normals, norms, out=np.zeros_like(physical_normals), where=norms != 0)

    # 3. Reshape for sampling
    physical_pts = physical_grid.reshape(-1, 3)
    normals_flat = physical_normals.reshape(-1, 3)

    # 4. Create sampling coordinates along the normal in physical space
    if num_steps == 1:
        offsets = np.zeros(1)  # linspace would put the only sample at -thickness/2
    else:
        offsets = np.linspace(-thickness / 2.0, thickness / 2.0, num_steps)
    physical_sampling_coords = physical_pts[:, np.newaxis, :] + (normals_flat[:, np.newaxis, :] * offsets[np.newaxis, :, np.newaxis])

    # 5. Convert back to pixel space for interpolation
    pixel_sampling_coords = physical_sampling_coords / spacing
    coords_reshaped = pixel_sampling_coords.reshape(-1, 3).T

    # 6. Perform Interpolation
    sampled_flat = map_coordinates(image, coords_reshaped, order=order, mode='constant', cval=cval)

    # 7. Reshape back to (U, V, steps)
    return sampled_flat.reshape(surface_points_grid.shape[0], surface_points_grid.shape[1], num_steps)


from scipy.interpolate import RegularGridInterpolator
from itertools import product
from scipy.ndimage import map_coordinates

def _resolve_spacing(
    spacing: Optional[Union[Iterable[float], Dict[str, float]]] = None,
    pixel_sizes: Optional[Union[Dict[str, float], Iterable[float]]] = None,
    ndim: int = 3
) -> tuple[float, ...]:
    """
    Resolves physical pixel spacing from either `pixel_sizes` or legacy `spacing` argument.
    Emits UserWarning if neither is provided, and a FutureWarning for `spacing`
    (deprecated alias; `pixel_sizes` wins when both are given). Always called from
    a public function, so warnings point at that function's caller.
    """
    if spacing is not None:
        _warn_spacing_alias(stacklevel=5)

    if pixel_sizes is not None:
        return _pixel_sizes_to_spacing(pixel_sizes, ndim, stacklevel=3)

    if spacing is not None:
        return _pixel_sizes_to_spacing(spacing, ndim, stacklevel=3)

    warnings.warn("pixel_sizes not provided; defaulting to isotropic pixel size of 1.0.", UserWarning, stacklevel=3)
    return (1.0,) * ndim

def _ensure_pixel_size_array(pixel_sizes: Optional[Union[Dict[str, float], List[float], np.ndarray]] = None) -> np.ndarray:
    """Helper to convert dict or list to [Z, Y, X] numpy array (called from public functions)."""
    if pixel_sizes is None:
        warnings.warn("pixel_sizes not provided; defaulting to isotropic pixel size of 1.0.", UserWarning, stacklevel=3)
        return np.array([1.0, 1.0, 1.0], dtype=np.float64)
    return np.array(_pixel_sizes_to_spacing(pixel_sizes, 3, stacklevel=3), dtype=np.float64)

def create_ellipsoid_struct(
    radius_um: float,
    spacing: Optional[Union[Iterable[float], Dict[str, float]]] = None,
    pixel_sizes: Optional[Union[Dict[str, float], Iterable[float]]] = None,
    *,
    ndim: int = 3,
) -> np.ndarray:
    """Creates a boolean ellipsoidal structuring element centered at origin.

    3D (Z, Y, X) by default; ``ndim=2`` gives a (Y, X) ellipse, with pixel sizes
    for those axes.

    Changed (D01, 2026-11): `pixel_sizes` go through the package's shared parser
    (`_conventions.resolve_pixel_sizes`): a dict's 'unit' (nm, mm, cm, ...) is
    converted to µm (it used to be ignored), a missing Z next to known Y/X takes
    the finest of them instead of 1.0, a missing dict key warns, 'pixel' units
    count as unknown, strings / booleans raise ValueError, and a scalar means
    isotropic voxels.

    Changed (D08, R8-18, 2026-11): `spacing` (keyword or positional second argument)
    is a deprecated alias of `pixel_sizes`: FutureWarning, removed in 0.1.0.
    """
    if ndim not in (2, 3):
        raise ValueError(f"ndim must be 2 (Y, X) or 3 (Z, Y, X), got {ndim}.")
    sp = _resolve_spacing(spacing, pixel_sizes, ndim=ndim)
    radius_um = max(float(radius_um), 1e-6)

    radii_vox = [radius_um / s for s in sp]
    grids = [np.arange(-np.ceil(r), np.ceil(r) + 1) * s for r, s in zip(radii_vox, sp)]
    mesh = np.meshgrid(*grids, indexing='ij')

    dist_sq = sum(g**2 for g in mesh)
    struct = dist_sq <= (radius_um ** 2)
    # Guarantee at least the single center voxel is active
    if not np.any(struct):
        struct = np.ones((1,) * ndim, dtype=bool)
    return struct


def generate_morphological_surface_mask(
    binary_mask: np.ndarray,
    spacing: Optional[Union[Iterable[float], Dict[str, float]]] = None,
    closing_radius_um: float = 10.0,
    surface_depth_um: float = 2.0,
    downscale_factor: int = 2,
    fill_holes: bool = True,
    pixel_sizes: Optional[Union[Dict[str, float], Iterable[float]]] = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes a continuous morphological envelope and extracts the physical surface layer.

    `binary_mask` is 2D (Y, X) or 3D (Z, Y, X); `pixel_sizes` gives the same axes.

    Changed (D01, 2026-11): `pixel_sizes` go through the package's shared parser
    (`_conventions.resolve_pixel_sizes`): a dict's 'unit' (nm, mm, cm, ...) is
    converted to µm (it used to be ignored), a missing Z next to known Y/X takes
    the finest of them instead of 1.0, a missing dict key warns, 'pixel' units
    count as unknown, strings / booleans raise ValueError, and a scalar means
    isotropic voxels.

    Changed (D08, R8-18, 2026-11): `spacing` (keyword or positional second argument)
    is a deprecated alias of `pixel_sizes`: FutureWarning, removed in 0.1.0.
    """
    if binary_mask.ndim not in (2, 3):
        raise ValueError(f"binary_mask must be 2D (Y, X) or 3D (Z, Y, X), got {binary_mask.ndim}D.")
    sp = _resolve_spacing(spacing, pixel_sizes, ndim=binary_mask.ndim)

    coords = np.argwhere(binary_mask)
    if coords.size == 0:
        return np.zeros_like(binary_mask, dtype=bool), np.zeros_like(binary_mask, dtype=bool)

    # 1. Crop to global foreground bounding box
    lo = coords.min(axis=0)
    hi = coords.max(axis=0) + 1
    slices = tuple(slice(a, b) for a, b in zip(lo, hi))
    cropped_binary = binary_mask[slices]

    # 2. Downscale by block max-pooling (a block is foreground if any voxel is), so the
    # envelope computed at low resolution still covers every foreground voxel.
    # Nearest-neighbour decimation dropped small objects (17% of voxels at f=2).
    f = int(downscale_factor)
    if f > 1:
        pad = [(0, (-s) % f) for s in cropped_binary.shape]
        padded = np.pad(cropped_binary, pad, mode='constant', constant_values=False)
        blocks_shape = []
        for s in padded.shape:
            blocks_shape += [s // f, f]
        downscaled_binary = padded.reshape(blocks_shape).any(axis=tuple(range(1, 2 * padded.ndim, 2)))
        effective_spacing = tuple(s * downscale_factor for s in sp)
    else:
        downscaled_binary = cropped_binary
        effective_spacing = sp

    # 3. Anisotropic morphological closing with boundary padding to prevent edge erosion
    struct = create_ellipsoid_struct(closing_radius_um, pixel_sizes=effective_spacing, ndim=binary_mask.ndim)
    pad_width = tuple((s, s) for s in struct.shape)
    padded_binary = np.pad(downscaled_binary, pad_width, mode='constant', constant_values=False)

    downscaled_envelope = ndimage.binary_closing(padded_binary, structure=struct)

    if fill_holes:
        downscaled_envelope = ndimage.binary_fill_holes(downscaled_envelope)

    # 4. Extract surface zone using physical distance transform
    dist_from_outside = ndimage.distance_transform_edt(
        downscaled_envelope,
        sampling=effective_spacing
    )
    downscaled_surface = (dist_from_outside > 0) & (dist_from_outside <= surface_depth_um)

    # Safety: if depth is smaller than 1 voxel step, take immediate 1-voxel outer shell
    if not np.any(downscaled_surface) and np.any(downscaled_envelope):
        eroded = ndimage.binary_erosion(downscaled_envelope)
        downscaled_surface = downscaled_envelope & ~eroded

    # Unpad back to downscaled dimensions
    unpad_slices = tuple(
        slice(p[0], p[0] + orig_s)
        for p, orig_s in zip(pad_width, downscaled_binary.shape)
    )
    downscaled_envelope = downscaled_envelope[unpad_slices]
    downscaled_surface = downscaled_surface[unpad_slices]

    # 5. Upscale back to cropped dimensions: block i covers voxels [i*f, (i+1)*f)
    if f > 1:
        crop = tuple(slice(0, s) for s in cropped_binary.shape)
        cropped_envelope = downscaled_envelope
        cropped_surface = downscaled_surface
        for ax in range(cropped_binary.ndim):
            cropped_envelope = np.repeat(cropped_envelope, f, axis=ax)
            cropped_surface = np.repeat(cropped_surface, f, axis=ax)
        # The envelope is a closing, so it must contain the input
        cropped_envelope = cropped_envelope[crop] | cropped_binary
        cropped_surface = cropped_surface[crop]
    else:
        cropped_envelope = downscaled_envelope
        cropped_surface = downscaled_surface

    # 6. Map back to original coordinate volume
    full_envelope = np.zeros_like(binary_mask, dtype=bool)
    surface_mask = np.zeros_like(binary_mask, dtype=bool)

    full_envelope[slices] = cropped_envelope
    surface_mask[slices] = cropped_surface

    return surface_mask, full_envelope


def estimate_inter_label_distance(
    labels: np.ndarray,
    spacing: Optional[Union[Iterable[float], Dict[str, float]]] = None,
    sample_size: int = 500,
    k_nearest: int = 2,
    pixel_sizes: Optional[Union[Dict[str, float], Iterable[float]]] = None,
    seed: Optional[int] = None
) -> dict[str, float]:
    """
    Rapidly estimates characteristic inter-nucleus spacing in physical units (µm).

    Distances are from up to `sample_size` randomly chosen labels (`seed` makes the
    choice reproducible) to their nearest neighbours among *all* labels.

    Changed (D01, 2026-11): `pixel_sizes` go through the package's shared parser
    (`_conventions.resolve_pixel_sizes`): a dict's 'unit' (nm, mm, cm, ...) is
    converted to µm (it used to be ignored), a missing Z next to known Y/X takes
    the finest of them instead of 1.0, a missing dict key warns, 'pixel' units
    count as unknown, strings / booleans raise ValueError, and a scalar means
    isotropic voxels.

    Changed (D08, R8-18, 2026-11): `spacing` (keyword or positional second argument)
    is a deprecated alias of `pixel_sizes`: FutureWarning, removed in 0.1.0.
    """
    sp = _resolve_spacing(spacing, pixel_sizes, ndim=labels.ndim)

    unique_ids = np.unique(labels)
    unique_ids = unique_ids[unique_ids != 0]

    min_spacing = min(sp)
    if len(unique_ids) < k_nearest:
        return {
            "median_um": float(min_spacing),
            "p75_um": float(min_spacing),
            "p90_um": float(min_spacing),
            "recommended_closing_um": float(np.round(1.5 * min_spacing, 1))
        }

    # 1. Centroids of all labels: one O(voxels) pass, whatever the number of labels.
    # The neighbours must come from all labels; within a random subsample the nearest
    # neighbour is farther away (2.2x the true spacing for 27,000 labels, 500 sampled).
    centroids_vox = ndimage.center_of_mass(
        labels,
        labels=labels,
        index=unique_ids
    )
    centroids_um = np.asarray(centroids_vox, dtype=np.float64).reshape(len(unique_ids), -1) * np.asarray(sp, dtype=np.float64)

    # 2. Subsample the query points only
    if len(unique_ids) > sample_size:
        rng = np.random.default_rng(seed)
        query_um = centroids_um[rng.choice(len(unique_ids), size=sample_size, replace=False)]
    else:
        query_um = centroids_um

    # 3. KDTree nearest-neighbor query (k=1 is the point itself)
    tree = KDTree(centroids_um)
    distances, _ = tree.query(query_um, k=k_nearest)
    nn_dists_um = distances[:, k_nearest - 1]

    median_d = float(np.percentile(nn_dists_um, 50))
    p75_d = float(np.percentile(nn_dists_um, 75))
    p90_d = float(np.percentile(nn_dists_um, 90))

    # Ensure closing radius is at least 1.0x the smallest voxel spacing
    recommended_closing_um = float(np.round(max(0.6 * p75_d, min_spacing), 1))

    return {
        "median_um": median_d,
        "p75_um": p75_d,
        "p90_um": p90_d,
        "recommended_closing_um": recommended_closing_um
    }

def fit_plane_ransac(
    points_zyx: np.ndarray,
    pixel_sizes: Optional[Union[Dict[str, float], List[float], np.ndarray]] = None,
    inlier_threshold_um: float = 1.0,
    max_iters: int = 1000,
    seed: Optional[Union[int, np.random.Generator]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Converts pixel points to physical space, then fits a plane using RANSAC.

    Parameters:
        points_zyx: (N, 3) array of point coordinates in voxel indices.
        pixel_sizes: Optional dict mapping dimension to pixel size, e.g., {'Z': 1.0, 'Y': 0.5, 'X': 0.5}.
        inlier_threshold_um: Distance threshold for inliers in physical units (microns).
        max_iters: Number of random 3-point samples.
        seed: None (fresh randomness), an int, or a np.random.Generator; an int or
            Generator makes the result reproducible.

    Returns:
        (p0, normal): p0 is the centroid of the inliers in physical units (µm), (Z, Y, X);
        normal is the unit normal of the least-squares plane through the inliers, with
        Z component >= 0.

    A sample is degenerate (skipped) when its two edge vectors are parallel to
    within 1e-12 relative to their lengths, whatever the units.

    Changed (R7-11, 2026-11): new `seed`; the degeneracy test is relative (an
    absolute area cutoff of 1e-6 rejected every sample for tiny, e.g. metre-scale,
    pixel sizes).

    Changed (D01, 2026-11): `pixel_sizes` go through the package's shared parser
    (`_conventions.resolve_pixel_sizes`): a dict's 'unit' (nm, mm, cm, ...) is
    converted to µm (it used to be ignored), a missing Z next to known Y/X takes
    the finest of them instead of 1.0, a missing dict key warns, 'pixel' units
    count as unknown, strings / booleans raise ValueError, and a scalar means
    isotropic voxels.
    """
    pixel_size = _ensure_pixel_size_array(pixel_sizes)
    points_phys = points_zyx * pixel_size

    num_points = points_phys.shape[0]
    if num_points < 3:
        raise ValueError("At least 3 points are required.")

    best_inliers = []
    best_normal_phys = None
    best_p0_phys = None
    rng = np.random.default_rng(seed)

    for _ in range(max_iters):
        idx = rng.choice(num_points, 3, replace=False)
        p1, p2, p3 = points_phys[idx]

        v1 = p2 - p1
        v2 = p3 - p1
        normal = np.cross(v1, v2)

        normal_norm = np.linalg.norm(normal)
        if normal_norm <= 1e-12 * np.linalg.norm(v1) * np.linalg.norm(v2):
            continue

        normal /= normal_norm
        distances = np.abs(np.dot(points_phys - p1, normal))
        inliers = np.where(distances < inlier_threshold_um)[0]

        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_normal_phys = normal
            best_p0_phys = p1

    if len(best_inliers) < 3:
        raise RuntimeError("RANSAC failed to find a valid plane.")

    inlier_points = points_phys[best_inliers]
    best_p0_phys = np.mean(inlier_points, axis=0)
    _, _, vv = np.linalg.svd(inlier_points - best_p0_phys)
    best_normal_phys = vv[2, :]

    if best_normal_phys[0] < 0:
        best_normal_phys = -best_normal_phys

    return best_p0_phys, best_normal_phys

def generate_plane_basis(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Generates an orthonormal basis (u, v) perpendicular to the normal vector."""
    normal = np.asarray(normal, dtype=np.float64)
    norm = np.linalg.norm(normal)
    if norm == 0:
        raise ValueError("normal must be non-zero.")
    normal = normal / norm
    min_axis = np.argmin(np.abs(normal))
    ortho_choice = np.zeros(3)
    ortho_choice[min_axis] = 1.0
    u = np.cross(normal, ortho_choice)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    return u, v

def sample_volume_plane(
    volume: np.ndarray,
    pixel_sizes: Optional[Union[Dict[str, float], List[float], np.ndarray]] = None,
    p0_phys: Optional[np.ndarray] = None,
    normal_phys: Optional[np.ndarray] = None,
    u_range_um: Optional[Tuple[float, float]] = None,
    v_range_um: Optional[Tuple[float, float]] = None,
    u_res: Optional[int] = None,
    v_res: Optional[int] = None,
    method: str = 'linear',
    num_offsets: int = 0,
    offset_step_um: float = 1.0,
    cval: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Samples an anisotropic 3D (Z, Y, X) volume on the plane through `p0_phys` with
    normal `normal_phys` (any length; it is normalised).

    Returns the sampled plane(s), shape (u_res, v_res) or (2*num_offsets+1, u_res, v_res),
    and their pixel sizes under the ZYX convention: {'Z': offset step, 'Y': u step,
    'X': v step}. method='cubic' interpolates (spline prefiltered); 'linear' is trilinear;
    'nearest' takes the nearest voxel. Other names raise ValueError. Samples outside
    the volume take `cval` (default 0; cast to the volume dtype).

    Changed (R7-10, 2026-11): 'nearest' is order 0 (it, and any other name, silently
    fell back to 'linear'); unknown names raise ValueError; new `cval`.

    Changed (D01, 2026-11): for a single plane (``num_offsets=0``) 'Z' is None
    (no step), not 0.0, which every pixel-size parser rejects.

    Changed (D01, 2026-11): `pixel_sizes` go through the package's shared parser
    (`_conventions.resolve_pixel_sizes`): a dict's 'unit' (nm, mm, cm, ...) is
    converted to µm (it used to be ignored), a missing Z next to known Y/X takes
    the finest of them instead of 1.0, a missing dict key warns, 'pixel' units
    count as unknown, strings / booleans raise ValueError, and a scalar means
    isotropic voxels.
    """
    if p0_phys is None or normal_phys is None:
        raise ValueError("p0_phys and normal_phys must be provided.")
    spline_order = _interpolation_order(method, 'method', stacklevel=4)

    normal_phys = np.asarray(normal_phys, dtype=np.float64)
    normal_norm = np.linalg.norm(normal_phys)
    if normal_norm == 0:
        raise ValueError("normal_phys must be non-zero.")
    normal_phys = normal_phys / normal_norm

    pixel_size = _ensure_pixel_size_array(pixel_sizes)
    z_dim, y_dim, x_dim = volume.shape
    sz, sy, sx = pixel_size

    u_dir, v_dir = generate_plane_basis(normal_phys)

    # 1. Dynamic Extent & Resolution Calculation
    if None in (u_range_um, v_range_um, u_res, v_res):
        z_phys_max = (z_dim - 1) * sz
        y_phys_max = (y_dim - 1) * sy
        x_phys_max = (x_dim - 1) * sx
        corners = np.array(list(product([0, z_phys_max], [0, y_phys_max], [0, x_phys_max])))
        diffs = corners - p0_phys
        u_projections = np.dot(diffs, u_dir)
        v_projections = np.dot(diffs, v_dir)

        if u_range_um is None: u_range_um = (np.min(u_projections), np.max(u_projections))
        if v_range_um is None: v_range_um = (np.min(v_projections), np.max(v_projections))
        optimal_res = min(sz, sy, sx)
        if u_res is None: u_res = int(np.ceil((u_range_um[1] - u_range_um[0]) / optimal_res)) + 1
        if v_res is None: v_res = int(np.ceil((v_range_um[1] - v_range_um[0]) / optimal_res)) + 1

    # 2. Pre-allocate the final output array using the original memory-efficient dtype
    total_slices = 2 * num_offsets + 1
    sampled_volume = np.zeros((total_slices, u_res, v_res), dtype=volume.dtype)

    # 3. Generate 2D coordinate matrices in float32 to halve query RAM
    u_vals = np.linspace(u_range_um[0], u_range_um[1], u_res, dtype=np.float32)
    v_vals = np.linspace(v_range_um[0], v_range_um[1], v_res, dtype=np.float32)
    u_grid, v_grid = np.meshgrid(u_vals, v_vals, indexing='ij')

    offsets = np.arange(-num_offsets, num_offsets + 1, dtype=np.float32) * offset_step_um

    # map_coordinates requires an integer order (0 nearest, 1 linear, 3 cubic)

    origin = np.zeros(3)
    if spline_order == 3:
        # Cubic B-spline *interpolation* needs prefiltered coefficients; without them
        # map_coordinates smooths (std of a random volume 0.27 -> 0.10). Compute them
        # once for all offsets, the same way map_coordinates(prefilter=True) would, but
        # only on the sub-volume the planes touch. The prefilter's influence decays as
        # 0.268^k voxels, so a 12-voxel margin makes the crop exact to ~1e-7.
        corners = np.array([
            p0_phys + u * u_dir + v * v_dir + d * normal_phys
            for u in u_range_um for v in v_range_um for d in (offsets[0], offsets[-1])
        ]) / pixel_size
        lo = np.clip(np.floor(corners.min(axis=0)).astype(int) - 12, 0, volume.shape)
        hi = np.clip(np.ceil(corners.max(axis=0)).astype(int) + 13, 0, volume.shape)
        if np.any(hi <= lo):
            # The planes miss the volume entirely: everything samples to cval
            lo, hi = np.zeros(3, dtype=int), np.minimum(np.ones(3, dtype=int), volume.shape)
        origin = lo.astype(np.float64)
        source = ndimage.spline_filter(
            volume[tuple(slice(a, b) for a, b in zip(lo, hi))],
            order=3, output=np.float32, mode='constant'
        )
        is_int = np.issubdtype(volume.dtype, np.integer)
    else:
        source = volume

    # 4. Extract slices directly to the pre-allocated array
    for i, d in enumerate(offsets):
        # Calculate physical coordinates
        phys_z = p0_phys[0] + u_grid * u_dir[0] + v_grid * v_dir[0] + d * normal_phys[0]
        phys_y = p0_phys[1] + u_grid * u_dir[1] + v_grid * v_dir[1] + d * normal_phys[1]
        phys_x = p0_phys[2] + u_grid * u_dir[2] + v_grid * v_dir[2] + d * normal_phys[2]

        # Convert physical metrics to fractional voxel indices
        # map_coordinates operates on dimensions: (3, N)
        coords = np.stack([
            (phys_z / sz).ravel() - origin[0],
            (phys_y / sy).ravel() - origin[1],
            (phys_x / sx).ravel() - origin[2]
        ], axis=0)

        if spline_order == 3:
            plane = map_coordinates(
                source, coords, order=3, mode='constant', cval=cval,
                output=np.float32, prefilter=False
            ).reshape(u_res, v_res)
            if is_int:
                info = np.iinfo(volume.dtype)
                plane = np.clip(np.rint(plane), info.min, info.max)
            sampled_volume[i] = plane
        else:
            # Sample directly into the assigned matrix slice
            # The 'output' kwarg forces memory mapping straight to the integer dtype
            sampled_volume[i] = map_coordinates(
                source,
                coords,
                order=spline_order,
                mode='constant',
                cval=cval,
                output=volume.dtype,
                prefilter=False
            ).reshape(u_res, v_res)

        # Force clear intermediates for massive planes
        del phys_z, phys_y, phys_x, coords

    if num_offsets == 0:
        sampled_volume = sampled_volume[0]

    # 5. Calculate new pixel spacings
    spacing_u = (u_range_um[1] - u_range_um[0]) / max(1, u_res - 1)
    spacing_v = (v_range_um[1] - v_range_um[0]) / max(1, v_res - 1)
    # A single plane has no Z step: None (unknown / not applicable), the
    # package's convention, so the dict can be passed back as pixel_sizes=
    spacing_n = offset_step_um if num_offsets > 0 else None

    # Axis 0 of each plane is u, axis 1 is v; under the ZYX convention that is Y, X
    output_pixel_sizes = {'Z': spacing_n, 'Y': spacing_u, 'X': spacing_v}
    return sampled_volume, output_pixel_sizes
