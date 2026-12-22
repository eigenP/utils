# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy",
#     "numba",  # optional accelerator (the [fast] extra); NumPy fallback otherwise
# ]
# ///

"""
Adapted code from "Contrast Limited Adaptive Histogram Equalization" by Karel
Zuiderveld <karel@cv.ruu.nl>, Graphics Gems IV, Academic Press, 1994.

http://tog.acm.org/resources/GraphicsGems/

The Graphics Gems code is copyright-protected.  In other words, you cannot
claim the text of the code as your own and resell it. Using the code is
permitted in any program, product, or library, non-commercial or commercial.
Giving credit is not required, though is a nice gesture.  The code comes as-is,
and if there are any flaws or problems with any Gems code, nobody involved with
Gems - authors, editors, publishers, or webmasters - are to be held
responsible.  Basically, don't be a jerk, and remember that anything free
comes with no guarantee.

Implementation Notes (``clahe_u8``)
-----------------------------------
- ``clahe_u8`` is the fast N-D 8-bit CLAHE (the legacy ``_my_clahe_`` and its
  helpers were removed in 0.1.0). ``'auto'`` dispatches to lazy ``_clahe_numba.py``
  when importable and ``ndim <= 3``, else the NumPy fallback (Pyodide, ``ndim > 3``).
  Both backends are bit-identical: keep float32 leading-axis LUT blend, ``np.rint``
  to int16, and 7-bit fixed-point lerps ``a + (((b - a) * w + 64) >> 7)`` in
  lockstep.
- Y/X tiling (``x / k - 0.5``) and single-pass clip (``clipLimit = 256 * clip_limit``)
  follow OpenCV (2D output is bit-identical to ``cv2.createCLAHE``; <= 2 levels
  overall). Leading axes (Z, ...) use pixel-centred tile coordinates (D20), so
  permuting an axis into/out of leading position shifts output by ~2 levels.
- Edge rules: ``clip_limit=0`` returns the 8-bit identity (after percentile
  rescaling); empty input returns empty uint8; NaNs map to 0 with a warning;
  trailing axis length 3/4 warns (looks like colour). Non-uint8 inputs map
  between ``PROCESSING_PERCENTILES`` (0.1, 99.9) via histogram + LUT for
  <= 16-bit ints.
"""
import numbers
import warnings

import numpy as np

try:
    from ._conventions import _degenerate_fallback, _sample_and_extremes, check_zyx_input
except ImportError:  # run as a standalone script: load _conventions.py from next to this file
    import importlib.util as _ilu
    import pathlib as _pathlib

    _spec = _ilu.spec_from_file_location(
        "_eigenp_conventions", _pathlib.Path(__file__).resolve().with_name("_conventions.py"))
    _conv = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_conv)
    _degenerate_fallback, _sample_and_extremes, check_zyx_input = (
        _conv._degenerate_fallback, _conv._sample_and_extremes, _conv.check_zyx_input)


# ---------------------------------------------------------------------------
# Fast 8-bit CLAHE (segmentation preprocessing)
# ---------------------------------------------------------------------------

_NBINS_U8 = 256
# Values sampled (fixed seed) to estimate the percentiles of non-uint8 input
_SAMPLE_U8 = 1 << 22
# Chunk size for NumPy float -> uint8 conversion (~4 MB float32 buffer)
_CONVERT_CHUNK = 1 << 20


def _to_uint8(image, percentiles, *, kernels=None, _return_nan_count=False):
    """uint8 passes through; anything else is rescaled between two percentiles."""
    image = np.asarray(image)
    is_float = image.dtype.kind == 'f'
    if image.dtype == np.uint8:
        return (image, 0) if _return_nan_count else image
    if image.dtype == bool:
        out = image.astype(np.uint8) * 255
        return (out, 0) if _return_nan_count else out
    if image.dtype in (np.uint16, np.int16, np.int8):
        out = _small_int_to_uint8(image, percentiles, kernels=kernels)
        return (out, 0) if _return_nan_count else out

    # Percentiles on a fixed-seed random sample of <= 4M values (a strided
    # sample aliases with image columns, R6-13): exact enough for
    # segmentation bounds, and O(1) in the volume size beyond that. A
    # degenerate range (sparse signal) falls back to the data maximum, with a
    # warning, instead of a black image (R6-02).
    sample, mn, mx = _sample_and_extremes(image, n=_SAMPLE_U8)
    if sample.size == 0:
        n_nan = int(np.count_nonzero(np.isnan(image))) if (is_float and _return_nan_count) else 0
        out = np.zeros(image.shape, np.uint8)
        return (out, n_nan) if _return_nan_count else out
    lo, hi = (float(v) for v in np.percentile(sample, percentiles))
    if hi <= lo:
        lo, hi = _degenerate_fallback(lo, hi, mn, mx, *percentiles, stacklevel=3)
    if not (hi > lo):
        n_nan = int(np.count_nonzero(np.isnan(image))) if (is_float and _return_nan_count) else 0
        out = np.zeros(image.shape, np.uint8)
        return (out, n_nan) if _return_nan_count else out

    scale_f64 = 255.0 / (hi - lo)
    f32_info = np.finfo(np.float32)
    # Keep float64 when input is float64 or when float32 scale would overflow/underflow
    use_f64 = (
        image.dtype == np.float64
        or scale_f64 > float(f32_info.max)
        or scale_f64 < float(f32_info.tiny)
    )
    work_dtype = np.float64 if use_f64 else np.float32
    lo_w = work_dtype(lo)
    scale_w = work_dtype(scale_f64)

    if (
        kernels is not None
        and image.flags.c_contiguous
        and image.dtype in (np.float32, np.float64)
    ):
        flat_out, n_nan = kernels.float_to_u8(image.ravel(), lo_w, scale_w)
        out = flat_out.reshape(image.shape)
        return (out, int(n_nan)) if _return_nan_count else out

    # Chunked NumPy conversion: avoids allocating a full-volume float scratch array
    out = np.empty(image.shape, np.uint8)
    flat_in = image.reshape(-1)
    flat_out = out.reshape(-1)
    chunk = min(_CONVERT_CHUNK, flat_in.size)
    buf = np.empty(chunk, work_dtype)
    n_nan = 0
    for i in range(0, flat_in.size, chunk):
        sl = flat_in[i:i + chunk]
        if is_float and _return_nan_count:
            n_nan += int(np.count_nonzero(np.isnan(sl)))
        b = buf[:sl.size]
        np.subtract(sl, lo_w, out=b, casting="unsafe")
        b *= scale_w
        np.nan_to_num(b, copy=False, nan=0.0, posinf=255.0, neginf=0.0)
        np.clip(b, 0.0, 255.0, out=b)
        np.rint(b, out=b)
        flat_out[i:i + sl.size] = b.astype(np.uint8)
    return (out, n_nan) if _return_nan_count else out


def _small_int_to_uint8(image, percentiles, kernels=None):
    """<= 16-bit integers: percentiles from a histogram, then one LUT gather."""
    info = np.iinfo(image.dtype)
    offset = -int(info.min)
    if offset:
        # Unsigned two's-complement view: signed value v has unsigned bit
        # pattern u = (v + offset) ^ sign_bit. Rolling the LUT by `offset`
        # lets us index directly with `u` without copying the volume.
        u_dtype = np.dtype(image.dtype.str.replace('i', 'u'))
        u_view = image.view(u_dtype)
    else:
        u_view = image

    # Histogram of a fixed-seed random sample (<= 4M values), as for floats.
    if u_view.size > _SAMPLE_U8:
        idx = np.random.default_rng(0).integers(0, u_view.size, _SAMPLE_U8)
        if u_view.flags.c_contiguous or u_view.ndim <= 1:
            sample = u_view.ravel()[idx]
        else:
            sample = u_view[np.unravel_index(idx, u_view.shape)]
    else:
        sample = u_view.reshape(-1)
    if offset:
        sign = np.array(offset, dtype=u_view.dtype)
        sample = sample ^ sign

    n_levels = info.max + offset + 1
    counts = np.bincount(sample, minlength=n_levels)
    cdf = np.cumsum(counts)
    # 'lower'-style percentiles on the exact histogram
    ranks = np.asarray(percentiles, float) / 100 * (cdf[-1] - 1)
    lo, hi = (int(v) for v in np.searchsorted(cdf, ranks, side='right'))
    if hi <= lo and u_view.size:
        mn, mx = int(image.min()) + offset, int(image.max()) + offset
        lo, hi = _degenerate_fallback(lo, hi, mn, mx,
                                      *percentiles, stacklevel=4)
    if hi > lo:
        levels = np.arange(n_levels, dtype=np.float32)
        lut = (levels - lo) * np.float32(255.0 / (hi - lo))
        np.clip(lut, 0, 255, out=lut)
        lut = np.rint(lut).astype(np.uint8)
    else:
        lut = np.zeros(n_levels, np.uint8)
    if offset:
        # lut_u[u] == lut[u ^ offset] == lut[v + offset]
        lut = np.roll(lut, offset)
    if kernels is not None and u_view.flags.c_contiguous:
        return kernels.lut_gather(u_view.ravel(), lut).reshape(image.shape)
    return lut[u_view]


def _parse_clip_limit(clip_limit):
    if clip_limit is None:
        return None
    if isinstance(clip_limit, (bool, np.bool_)) or not isinstance(clip_limit, numbers.Real):
        raise ValueError(
            f"`clip_limit` must be None or a finite number in [0, 1], got {clip_limit!r}"
        )
    val = float(clip_limit)
    if not np.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(
            f"`clip_limit` must be None or a finite number in [0, 1], got {clip_limit!r}"
        )
    return val


def _parse_percentiles(percentiles):
    try:
        vals = tuple(percentiles)
    except TypeError:
        raise ValueError(
            f"`percentiles` must be a (pmin, pmax) pair with 0 <= pmin <= pmax <= 100, "
            f"got {percentiles!r}"
        ) from None
    if len(vals) != 2:
        raise ValueError(
            f"`percentiles` must be a (pmin, pmax) pair with 0 <= pmin <= pmax <= 100, "
            f"got {percentiles!r}"
        )
    out = []
    for v in vals:
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real):
            raise ValueError(
                f"`percentiles` must be a (pmin, pmax) pair with 0 <= pmin <= pmax <= 100, "
                f"got {percentiles!r}"
            )
        fv = float(v)
        if not np.isfinite(fv) or fv < 0.0 or fv > 100.0:
            raise ValueError(
                f"`percentiles` must be a (pmin, pmax) pair with 0 <= pmin <= pmax <= 100, "
                f"got {percentiles!r}"
            )
        out.append(fv)
    if out[0] > out[1]:
        raise ValueError(f"`percentiles` must satisfy pmin <= pmax, got {percentiles!r}")
    return (out[0], out[1])


def _parse_kernel_size(kernel_size, shape):
    ndim = len(shape)
    if kernel_size is None:
        return tuple(min(max(s // 8, 1), s) for s in shape)
    if isinstance(kernel_size, (bool, np.bool_)):
        raise ValueError(f'Incorrect value of `kernel_size`: {kernel_size!r}')
    if isinstance(kernel_size, numbers.Real):
        if isinstance(kernel_size, numbers.Integral):
            ks = (int(kernel_size),) * ndim
        else:
            raise ValueError(f'`kernel_size` must be positive integer(s), got {kernel_size!r}')
    else:
        try:
            seq = tuple(kernel_size)
        except TypeError:
            raise ValueError(f'Incorrect value of `kernel_size`: {kernel_size!r}') from None
        if len(seq) != ndim:
            raise ValueError(f'Incorrect value of `kernel_size`: {kernel_size}')
        ks = []
        for k in seq:
            if isinstance(k, (bool, np.bool_)) or not isinstance(k, numbers.Integral):
                raise ValueError(f'`kernel_size` must be positive integer(s), got {kernel_size!r}')
            ks.append(int(k))
        ks = tuple(ks)
    if any(k <= 0 for k in ks):
        raise ValueError(f'`kernel_size` entries must be >= 1, got {kernel_size!r}')
    return tuple(min(k, s) for k, s in zip(ks, shape))


def _tile_grid(shape, ks):
    """Number of origin-anchored tiles per axis (trailing partial tiles count)."""
    return [-(-s // k) for s, k in zip(shape, ks)]


def _tile_hist_u8_block(arr, nt, ks):
    """Histogram a tile-aligned or boundary-padded uint8 array (or slab)."""
    ndim = arr.ndim
    pad = [(0, n * k - s) for n, k, s in zip(nt, ks, arr.shape)]
    if any(p for _, p in pad):
        arr = np.pad(arr, pad, mode='reflect')

    # (n0, k0, n1, k1, ...) -> (n0, n1, ..., k0, k1, ...) -> (T, K); uint8 copy
    split = [d for n, k in zip(nt, ks) for d in (n, k)]
    order = list(range(0, 2 * ndim, 2)) + list(range(1, 2 * ndim, 2))
    blocks = arr.reshape(split).transpose(order).reshape(int(np.prod(nt)), -1)
    n_tiles, n_px = blocks.shape

    hist = np.empty((n_tiles, _NBINS_U8), np.int64)
    if n_px >= 1024:
        # bincount on uint8 is ~3x faster than on a widened tile*256 + v index
        for t in range(n_tiles):
            hist[t] = np.bincount(blocks[t], minlength=_NBINS_U8)
    else:
        # Many small tiles: batch them (offset by tile * 256) to amortise calls
        per_call = max(1, (1 << 20) // n_px)
        for t0 in range(0, n_tiles, per_call):
            b = blocks[t0:t0 + per_call]
            idx = b + (np.arange(b.shape[0], dtype=np.int32) * _NBINS_U8)[:, None]
            hist[t0:t0 + b.shape[0]] = np.bincount(
                idx.ravel(), minlength=b.shape[0] * _NBINS_U8
            ).reshape(-1, _NBINS_U8)
    return hist


def _tile_hist_u8_numpy(img, ks):
    """(n_tiles, 256) int64 histograms of origin-anchored tiles, C order.

    Trailing partial tiles are completed by reflection (numpy 'reflect', i.e.
    OpenCV's BORDER_REFLECT_101). For 3D+ volumes with multiple leading tiles,
    slabs along axis 0 are processed one at a time so padding and block
    rearrangement never copy the whole volume.
    """
    nt = _tile_grid(img.shape, ks)
    if img.ndim < 3 or nt[0] == 1:
        return _tile_hist_u8_block(img, nt, ks)

    k0 = ks[0]
    s0 = img.shape[0]
    sub_nt = [1] + nt[1:]
    per_slab = int(np.prod(nt[1:]))
    hist = np.empty((nt[0] * per_slab, _NBINS_U8), np.int64)
    for i0 in range(nt[0]):
        z0 = i0 * k0
        z1 = z0 + k0
        if z1 <= s0:
            slab = img[z0:z1]
        else:
            z_idx = [z if z < s0 else 2 * (s0 - 1) - z for z in range(z0, z1)]
            slab = img[z_idx]
        hist[i0 * per_slab:(i0 + 1) * per_slab] = _tile_hist_u8_block(slab, sub_nt, ks)
    return hist


def _hist_to_lut(hist, nt, n_px, clip_limit):
    """Clip, redistribute and cumulate tile histograms into float32 LUTs.

    Returns shape (n_0 + 2, ..., n_d + 2, 256): the tile grid edge-padded by
    one tile per axis, so interpolation never needs bounds checks.
    """
    ndim = len(nt)
    if clip_limit is not None:
        # Normalised limit as in _my_clahe_: 0 -> identity, 1 -> AHE. Unlike
        # skimage and OpenCV, where 0 disables clipping (AHE, R6-08); the
        # count is an integer, as in both of them.
        clim = int(np.clip(int(clip_limit * n_px), 1, n_px))
        # OpenCV's single clip + redistribution pass, vectorised over tiles:
        # every bin gets excess // 256, then the remainder r adds 1 to bins
        # 0, s, 2s, ... (r of them) with s = max(256 // r, 1). Bins may end
        # slightly above the limit (skimage iterates to remove that).
        excess = np.maximum(hist - clim, 0).sum(axis=1, keepdims=True)
        hist = np.minimum(hist, clim)  # do not modify the caller's array
        batch, residual = np.divmod(excess, _NBINS_U8)
        hist += batch
        step = np.maximum(_NBINS_U8 // np.maximum(residual, 1), 1)
        bins = np.arange(_NBINS_U8)[None, :]
        hist = hist + ((bins % step == 0) & (bins // step < residual))

    lut = np.cumsum(hist, axis=1).astype(np.float32)
    lut *= np.float32((_NBINS_U8 - 1) / n_px)
    np.clip(lut, 0, _NBINS_U8 - 1, out=lut)
    lut = lut.reshape(tuple(nt) + (_NBINS_U8,))
    return np.pad(lut, [(1, 1)] * ndim + [(0, 0)], mode='edge')


def _tile_luts_u8(img, ks, clip_limit):
    """Edge-padded float32 tile LUTs (NumPy histograms)."""
    hist = _tile_hist_u8_numpy(img, ks)
    return _hist_to_lut(hist, _tile_grid(img.shape, ks), int(np.prod(ks)), clip_limit)


def _interp_coords(size, k, centred=False):
    """Padded-grid lower tile index and weight for each coordinate.

    ``centred=False`` is OpenCV's convention, f = i / k - 0.5 (used on Y/X so
    2D output matches OpenCV). ``centred=True`` measures from the true tile
    centre, f = (i + 0.5) / k - 0.5 (used on the folded leading axes, D20): a
    1-voxel tile then gives weight 0, so thin Z (or C, T) tiles do not blend
    50% of the neighbouring slice's LUT, and flipping the axis commutes with
    CLAHE when the axis is a multiple of the tile.
    """
    i = np.arange(size, dtype=np.float64)
    f = ((i + 0.5) / k - 0.5) if centred else (i / k - 0.5)
    t = np.floor(f)
    w = (f - t).astype(np.float32)
    return (t.astype(np.int64) + 1), w


# Fixed-point interpolation weights: (b - a) * w must fit int16 for
# |b - a| <= 255, so w has 7 fractional bits (255 * 128 = 32640).
_W_BITS = 7
_W_ONE = 1 << _W_BITS
_W_HALF = 1 << (_W_BITS - 1)


def _clahe_u8_numpy(img, ks, clip_limit, chunk_px=1 << 16):
    """CLAHE mapping + interpolation in int16 fixed point.

    The leading axes are folded into one (gy, gx, 256) LUT per 2D slice, then
    each pixel needs 4 gathers and 3 lerps. int16 (vs float32) halves the
    memory traffic of this bandwidth-bound loop (~2.5x faster); the cost is
    uint8-rounded LUTs (as in OpenCV) and 7-bit weights, i.e. <= ~1 gray level.
    """
    lut = _tile_luts_u8(img, ks, clip_limit)
    *lead_shape, H, W = img.shape
    gx = lut.shape[-2]

    ty, wy = _interp_coords(H, ks[-2])
    tx, wx = _interp_coords(W, ks[-1])
    # Flat index of the (ty, tx) corner in a (gy, gx, 256) slice LUT
    base = ((ty * gx).astype(np.int32)[:, None] + tx.astype(np.int32)[None, :])
    base *= _NBINS_U8
    o_x, o_y = _NBINS_U8, gx * _NBINS_U8
    wx = np.round(wx * _W_ONE).astype(np.int16)[None, :]
    wy = np.round(wy * _W_ONE).astype(np.int16)[:, None]

    lead_coords = [_interp_coords(s, k, centred=True) for s, k in zip(lead_shape, ks[:-2])]
    rows = max(1, chunk_px // W)  # keep temporaries cache-resident
    out = np.empty(img.shape, np.uint8)

    def lerp_(a, b, w):
        # a += round((b - a) * w / 2**_W_BITS), in place; b is scratch
        b -= a
        b *= w
        b += _W_HALF
        b >>= _W_BITS
        a += b

    for lead in np.ndindex(*lead_shape):
        # Multilinear interpolation of the LUT grid along the leading axes
        # (tiny: gy * gx * 256 values) leaves a 2D bilinear problem per slice.
        slab = lut
        for d, i in enumerate(lead):
            t, w = lead_coords[d][0][i], lead_coords[d][1][i]
            lo, hi = slab[t], slab[t + 1]
            slab = lo + w * (hi - lo) if w else lo
        flat = np.rint(slab).astype(np.int16).reshape(-1)
        f_00, f_01, f_10, f_11 = flat, flat[o_x:], flat[o_y:], flat[o_y + o_x:]
        src, dst = img[lead], out[lead]

        for r0 in range(0, H, rows):
            r1 = min(r0 + rows, H)
            idx = base[r0:r1] + src[r0:r1]
            # indices are in range by construction; mode='clip' skips the
            # bounds check (~25% faster than the default 'raise')
            top = np.take(f_00, idx, mode='clip')
            lerp_(top, np.take(f_01, idx, mode='clip'), wx)
            bot = np.take(f_10, idx, mode='clip')
            lerp_(bot, np.take(f_11, idx, mode='clip'), wx)
            lerp_(top, bot, wy[r0:r1])
            dst[r0:r1] = top
    return out


def _numba_kernels():
    """The compiled numba backend, or None when numba is not importable."""
    try:
        from . import _clahe_numba
    except ImportError:
        return None
    return _clahe_numba


def _clahe_u8_numba(img, ks, clip_limit, kernels):
    """Fused, multithreaded equivalent of `_clahe_u8_numpy` for ndim <= 3."""
    # Treat 1D/2D as (1, ..., N) volumes with unit kernels on the added axes
    lead = 3 - img.ndim
    vol = np.ascontiguousarray(img.reshape((1,) * lead + img.shape))
    ks3 = (1,) * lead + tuple(ks)
    nt = _tile_grid(vol.shape, ks3)

    hist = kernels.tile_hist(vol, *ks3, *nt)
    lut = _hist_to_lut(hist, nt, int(np.prod(ks3)), clip_limit)

    # Z (the folded leading axis) is pixel-centred, Y/X follow OpenCV (D20)
    (tz, wz), (ty, wy), (tx, wx) = (_interp_coords(s, k, centred=(d == 0))
                                    for d, (s, k) in enumerate(zip(vol.shape, ks3)))
    wy = np.round(wy * _W_ONE).astype(np.int32)
    wx = np.round(wx * _W_ONE).astype(np.int32)
    out = kernels.interp(vol, lut, tz, wz, ty, wy, tx, wx, _W_BITS)
    return out.reshape(img.shape)


def clahe_u8(image, kernel_size=None, clip_limit=0.01,
             percentiles=(0.1, 99.9), backend='auto'):
    """Fast N-D CLAHE on 8 bits, for segmentation preprocessing (uint8 in and out).

    Same contextual-region algorithm as ``_my_clahe_`` / skimage, but it trades
    exactness for speed: 256 bins, OpenCV's tiling (anchored at the origin,
    trailing partial tiles completed by reflection) and its single-pass clip
    redistribution, int16 fixed-point interpolation, uint8 output. The leading
    axes are folded into one LUT per 2D slice, so every pixel needs 4 lookups
    whatever the dimensionality.

    **Every axis is spatial.** There is no channel axis: contextual regions
    span all axes, so a (C, Y, X) or (T, Y, X) stack shares histograms across
    C or T unless its kernel_size is 1 on that axis, and a channel-last RGB
    (Y, X, 3) image mixes its colours (a UserWarning flags a trailing axis of
    length 3 or 4). Put channels first and use ``kernel_size=(1, ky, kx)``,
    or call this per channel.

    Tile coordinates: Y and X (the last two axes) use OpenCV's convention, so
    2D output matches OpenCV. The leading axes are pixel-centred, so with a
    1-voxel tile along Z (the default when Z < 16) each slice uses its own
    LUT, and flipping Z commutes with CLAHE when Z is a multiple of the tile.
    Changed (D20, 2026-11): the leading axes used OpenCV's half-pixel shift,
    which blended 50% of the previous slice's (or channel's) LUT into each
    slice when the tile was 1 voxel thick, and made the result depend on the
    Z direction (up to 64 grey levels). 2D output is unchanged, bit for bit.
    Changed (C-07 / R6-15, 2026-11): a UserWarning is now emitted for a
    trailing axis of length 3 or 4 (a likely channel-last colour axis) and
    for NaN input (mapped to 0, as before); the output is unchanged.
    Changed (2026-11): ``clip_limit=0`` now returns the exact 8-bit identity
    (after percentile rescaling for non-uint8 input) instead of clamping the
    histogram limit to 1 pixel, which stretched contrast on small tiles
    (``prod(kernel_size) < 256``). Float-to-uint8 conversion now uses
    round-half-to-even (``np.rint``), matching the integer LUT path, and
    invalid ``clip_limit``, ``percentiles``, or ``kernel_size`` values raise
    ``ValueError`` upfront.

    Two backends give bit-identical results:

    * ``'numba'`` (used by ``'auto'`` when numba is importable and
      ``image.ndim <= 3``): fused, multithreaded loops, ~1 ns/voxel on 4 cores.
      The first call in a fresh environment compiles for a few seconds; the
      compiled code is cached on disk. Threads follow numba's settings
      (``NUMBA_NUM_THREADS`` / ``numba.set_num_threads``).
    * ``'numpy'``: vectorised fallback (Pyodide, no numba, ndim > 3), ~5-10x
      slower.

    Parameters
    ----------
    image : (N1, ..., NN) ndarray
        uint8 is used as is (no stretching, so dim uint8 data stay dim while
        the same counts in uint16 are stretched). bool maps to {0, 255}. Any
        other dtype is mapped to [0, 255] between the ``percentiles`` (so
        isolated hot/dead pixels do not set the range). NaN pixels become 0
        before equalisation, with a UserWarning: they then take part in the
        tile histograms and come out as equalised grey levels, so mask them
        afterwards if needed (uint8 cannot hold NaN).
    kernel_size : int or sequence of int, optional
        Tile shape (positive integers). Default 1/8 of each dimension (at least 1).
    clip_limit : float or None
        Normalised clip limit in [0, 1] as in ``_my_clahe_``: 1 or None = AHE
        (maximum contrast), equivalent to OpenCV's ``clipLimit = 256 * clip_limit``.
        **0 returns the exact 8-bit identity here, unlike skimage and OpenCV,
        where 0 disables clipping and gives AHE.** Use None for AHE;
        ``surface_extraction`` relies on 0 meaning "off".
    percentiles : (float, float)
        Input range for non-uint8 images, default (0.1, 99.9): the processing
        default shared with ``intensity_rescaling`` (D02/D27; the viewers
        display up to p99.99 instead). Estimated on a fixed-seed random
        sample of at most 4M values. When the two percentiles are equal
        (signal on fewer than (100 - upper)% of the voxels) the range falls
        back to the data maximum (and minimum), with a UserWarning.
        Changed (D02, 2026-11): that case used to give an all-black input
        (all-zero for integer input); the sample used to be strided, which
        aliases with image columns.
    backend : {'auto', 'numba', 'numpy'}

    Returns
    -------
    out : ndarray of uint8, same shape as ``image``.

    Changed (D31, 2026-11): an xarray.DataArray with more than 3 dims (e.g. the
    STCZYX output of load_image) raises TypeError; select one image with
    ``eigenp_utils.image_io.to_zyx`` first. 2-D / 3-D DataArrays work as before.
    """
    check_zyx_input(image, "clahe_u8")
    if backend not in ('auto', 'numba', 'numpy'):
        raise ValueError(f'Unknown backend: {backend!r}')
    clip_limit = _parse_clip_limit(clip_limit)
    percentiles = _parse_percentiles(percentiles)
    image = np.asarray(image)
    if image.ndim == 0:
        raise ValueError('`image` must have at least one dimension')
    ks = _parse_kernel_size(kernel_size, image.shape)

    kernels = None
    if backend != 'numpy':
        kernels = _numba_kernels()
        if backend == 'numba':
            if kernels is None:
                raise ImportError("backend='numba' requires numba")
            if image.ndim > 3:
                raise ValueError("backend='numba' supports up to 3 dimensions")

    if image.size == 0:
        # A size-0 axis gives a 0-wide tile (no tile grid); pass empty input
        # through, as median_filter_fast does
        return np.zeros(image.shape, np.uint8)

    if image.ndim >= 3 and image.shape[-1] in (3, 4):
        warnings.warn(
            f"clahe_u8 tiles every axis, including the trailing axis of length "
            f"{image.shape[-1]} of this {image.shape} image: if it holds colour "
            "channels (RGB/RGBA), they are mixed. Put channels first and use "
            "kernel_size=(1, ky, kx), or equalise each channel separately.",
            UserWarning, stacklevel=2)

    img, n_nan = _to_uint8(image, percentiles, kernels=kernels, _return_nan_count=True)
    if n_nan:
        warnings.warn(
            f"clahe_u8: {n_nan} NaN pixels are mapped to 0 and equalised with "
            "the rest (uint8 output cannot hold NaN); mask them afterwards "
            "if needed.", UserWarning, stacklevel=2)

    if clip_limit == 0.0:
        return img.copy() if img is image else img

    if kernels is not None and img.ndim <= 3:
        return _clahe_u8_numba(img, ks, clip_limit, kernels)

    if img.ndim == 1:
        return _clahe_u8_numpy(img[None], (1,) + ks, clip_limit)[0]
    return _clahe_u8_numpy(img, ks, clip_limit)
