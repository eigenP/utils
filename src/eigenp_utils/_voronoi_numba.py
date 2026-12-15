# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy",
#     "numba",
# ]
# ///
"""Optional Numba kernels for `image_and_labels_utils.voronoi_otsu_labeling` (imported lazily).

Importing this module raises ``ImportError`` when ``numba`` is not installed,
allowing ``voronoi_otsu_labeling(backend='auto')`` to fall back transparently
to SciPy/NumPy.

Provides parallelized 2D and 3D primitives matching SciPy/NumPy semantics:
- ``gaussian_filter_separable``: separable 1D Gaussian passes with exact
  half-sample symmetric ``'reflect'`` boundaries (safe even when kernel radius
  exceeds slice count or image width).
- ``histogram_float``: parallel chunked histogram matching ``np.histogram``
  bit-for-bit on float32/float64 arrays.
- ``local_max_3x3_masked``: parallel 3x3(x3) ``mode='nearest'`` plateau maxima
  evaluated only on foreground mask voxels.
"""
import math

import numba
import numpy as np


@numba.njit(cache=True)
def _reflect(i: int, n: int) -> int:
    """scipy.ndimage 'reflect' boundary index (half-sample symmetric) for any offset."""
    m = i % (2 * n)
    return 2 * n - 1 - m if m >= n else m


def _gaussian_kernel1d(sigma: float, truncate: float) -> tuple[int, float, np.ndarray]:
    """Build normalized symmetric 1D Gaussian weights matching scipy.ndimage."""
    if sigma <= 0.0:
        return 0, 1.0, np.empty(0, dtype=np.float64)
    lw = int(truncate * float(sigma) + 0.5)
    if lw <= 0:
        return 0, 1.0, np.empty(0, dtype=np.float64)
    x = np.arange(-lw, lw + 1, dtype=np.float64)
    sigma2 = float(sigma) * float(sigma)
    weights = np.exp(-0.5 / sigma2 * (x * x))
    weights /= weights.sum()
    w0 = float(weights[lw])
    w_side = np.ascontiguousarray(weights[lw - 1 :: -1], dtype=np.float64)
    return lw, w0, w_side


@numba.njit(parallel=True, cache=True)
def _gauss_pass_x(src2d, dst2d, w0: float, w_side, rows_per_block: int):
    """Separable 1D Gaussian pass along the last (contiguous) axis X."""
    n_rows, width = src2d.shape
    lw = w_side.shape[0]
    n_blocks = (n_rows + rows_per_block - 1) // rows_per_block
    left_end = lw if lw < width else width
    right_start = width - lw if width > lw else width
    if right_start < left_end:
        right_start = left_end

    for b in numba.prange(n_blocks):
        acc = np.empty(width, dtype=np.float64)
        start_r = b * rows_per_block
        stop_r = start_r + rows_per_block
        if stop_r > n_rows:
            stop_r = n_rows
        for r in range(start_r, stop_r):
            src_row = src2d[r]
            dst_row = dst2d[r]
            for x in range(left_end):
                s = w0 * src_row[x]
                for d in range(1, lw + 1):
                    s += w_side[d - 1] * (
                        src_row[_reflect(x - d, width)] + src_row[_reflect(x + d, width)]
                    )
                acc[x] = s
            for x in range(left_end, right_start):
                acc[x] = w0 * src_row[x]
            for d in range(1, lw + 1):
                wd = w_side[d - 1]
                for x in range(left_end, right_start):
                    acc[x] += wd * (src_row[x - d] + src_row[x + d])
            for x in range(right_start, width):
                s = w0 * src_row[x]
                for d in range(1, lw + 1):
                    s += w_side[d - 1] * (
                        src_row[_reflect(x - d, width)] + src_row[_reflect(x + d, width)]
                    )
                acc[x] = s
            for x in range(width):
                dst_row[x] = acc[x]


@numba.njit(parallel=True, cache=True)
def _gauss_pass_y(src3d, dst3d, w0: float, w_side, rows_per_block: int):
    """Separable 1D Gaussian pass along axis 1 (Y) of a 3D (Z, Y, X) array."""
    depth, height, width = src3d.shape
    lw = w_side.shape[0]
    n_rows = depth * height
    n_blocks = (n_rows + rows_per_block - 1) // rows_per_block

    for b in numba.prange(n_blocks):
        acc = np.empty(width, dtype=np.float64)
        start_r = b * rows_per_block
        stop_r = start_r + rows_per_block
        if stop_r > n_rows:
            stop_r = n_rows
        for row in range(start_r, stop_r):
            z = row // height
            y = row - z * height
            r0 = src3d[z, y]
            for x in range(width):
                acc[x] = w0 * r0[x]
            for d in range(1, lw + 1):
                rm = src3d[z, _reflect(y - d, height)]
                rp = src3d[z, _reflect(y + d, height)]
                wd = w_side[d - 1]
                for x in range(width):
                    acc[x] += wd * (rm[x] + rp[x])
            dst_row = dst3d[z, y]
            for x in range(width):
                dst_row[x] = acc[x]


@numba.njit(parallel=True, cache=True)
def _gauss_pass_z(src3d, dst3d, w0: float, w_side, rows_per_block: int):
    """Separable 1D Gaussian pass along axis 0 (Z) of a 3D (Z, Y, X) array."""
    depth, height, width = src3d.shape
    lw = w_side.shape[0]
    n_rows = depth * height
    n_blocks = (n_rows + rows_per_block - 1) // rows_per_block

    for b in numba.prange(n_blocks):
        acc = np.empty(width, dtype=np.float64)
        start_r = b * rows_per_block
        stop_r = start_r + rows_per_block
        if stop_r > n_rows:
            stop_r = n_rows
        for row in range(start_r, stop_r):
            z = row // height
            y = row - z * height
            r0 = src3d[z, y]
            for x in range(width):
                acc[x] = w0 * r0[x]
            for d in range(1, lw + 1):
                rm = src3d[_reflect(z - d, depth), y]
                rp = src3d[_reflect(z + d, depth), y]
                wd = w_side[d - 1]
                for x in range(width):
                    acc[x] += wd * (rm[x] + rp[x])
            dst_row = dst3d[z, y]
            for x in range(width):
                dst_row[x] = acc[x]


def _rows_per_block(n_rows: int) -> int:
    """Choose row batch size for chunked prange execution (~4 blocks/thread)."""
    n_chunks = 4 * max(1, int(numba.get_num_threads()))
    return max(1, (n_rows + n_chunks - 1) // n_chunks)


def gaussian_filter_separable(arr, sigmas, truncate: float = 4.0, out=None):
    """Separable 2D/3D Gaussian filter matching ``scipy.ndimage.gaussian_filter(..., mode='reflect')``.

    Parameters
    ----------
    arr : np.ndarray
        2D or 3D floating-point array.
    sigmas : sequence of float
        Per-axis Gaussian standard deviations.
    truncate : float
        Truncate filter at this many standard deviations (default 4.0).
    out : np.ndarray, optional
        Optional pre-allocated output array (may alias ``arr`` for in-place update).
    """
    src = np.ascontiguousarray(arr)
    if src.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D array, got {src.ndim}-D.")
    if src.dtype not in (np.float32, np.float64):
        src = src.astype(np.float32, copy=False)

    if out is not None and out.shape != src.shape:
        raise ValueError(f"out shape {out.shape} does not match input shape {src.shape}.")

    if src.size == 0:
        if out is None:
            return src.copy()
        return out

    passes = []
    for ax, (n, s) in enumerate(zip(src.shape, sigmas)):
        if n > 1:
            lw, w0, w_side = _gaussian_kernel1d(float(s), float(truncate))
            if lw > 0:
                passes.append((ax, w0, w_side))

    if not passes:
        if out is None:
            return src.copy()
        if out is not arr:
            np.copyto(out, src)
        return out

    n_passes = len(passes)
    n_rows = int(np.prod(src.shape[:-1]))
    rpb = _rows_per_block(n_rows)

    def _run_pass(ax, w0, w_side, s_buf, d_buf):
        if ax == src.ndim - 1:
            _gauss_pass_x(
                s_buf.reshape(n_rows, src.shape[-1]),
                d_buf.reshape(n_rows, src.shape[-1]),
                w0,
                w_side,
                rpb,
            )
        elif (src.ndim == 2 and ax == 0) or (src.ndim == 3 and ax == 1):
            s3 = s_buf.reshape(1, *src.shape) if src.ndim == 2 else s_buf
            d3 = d_buf.reshape(1, *src.shape) if src.ndim == 2 else d_buf
            _gauss_pass_y(s3, d3, w0, w_side, rpb)
        else:
            _gauss_pass_z(s_buf, d_buf, w0, w_side, rpb)

    if out is None:
        buf_a = np.empty_like(src)
        buf_b = np.empty_like(src) if n_passes >= 2 else None
        cur_src = src
        cur_dst = buf_a
        for i, (ax, w0, w_side) in enumerate(passes):
            _run_pass(ax, w0, w_side, cur_src, cur_dst)
            if i + 1 < n_passes:
                cur_src = cur_dst
                cur_dst = buf_b if cur_src is buf_a else buf_a
        return cur_dst

    in_place = out is arr and src is arr
    if not out.flags.c_contiguous:
        tmp_final = gaussian_filter_separable(src, sigmas, truncate=truncate, out=None)
        np.copyto(out, tmp_final)
        return out

    if not in_place:
        if n_passes == 1:
            ax, w0, w_side = passes[0]
            _run_pass(ax, w0, w_side, src, out)
            return out
        tmp = np.empty_like(src)
        cur_src = src
        # Pick initial dst so final pass lands directly in `out`
        cur_dst = out if (n_passes % 2 == 1) else tmp
        for i, (ax, w0, w_side) in enumerate(passes):
            _run_pass(ax, w0, w_side, cur_src, cur_dst)
            if i + 1 < n_passes:
                cur_src = cur_dst
                cur_dst = tmp if cur_src is out else out
        return out

    # In-place (out is arr): alternate between `tmp` and `arr`
    tmp = np.empty_like(src)
    cur_src = src
    cur_dst = tmp
    for i, (ax, w0, w_side) in enumerate(passes):
        _run_pass(ax, w0, w_side, cur_src, cur_dst)
        if i + 1 < n_passes:
            cur_src = cur_dst
            cur_dst = src if cur_src is tmp else tmp
    if cur_dst is not out:
        np.copyto(out, cur_dst)
    return out


@numba.njit(parallel=True, cache=True)
def _hist_chunks_f(flat, edges, e0: float, e_last: float, inv_width: float, nbins: int, n_chunks: int):
    """Accumulate per-chunk float histograms aligned to NumPy bin edges."""
    n = flat.shape[0]
    local_h = np.zeros((n_chunks, nbins), dtype=np.int64)
    chunk_sz = (n + n_chunks - 1) // n_chunks
    for c in numba.prange(n_chunks):
        start = c * chunk_sz
        stop = start + chunk_sz
        if stop > n:
            stop = n
        hist_row = local_h[c]
        for i in range(start, stop):
            v = flat[i]
            if v >= e0 and v <= e_last:
                b = int((float(v) - float(e0)) * inv_width)
                if b >= nbins:
                    b = nbins - 1
                elif b < 0:
                    b = 0
                while b > 0 and v < edges[b]:
                    b -= 1
                while b + 1 < nbins and v >= edges[b + 1]:
                    b += 1
                hist_row[b] += 1
    return local_h


def histogram_float(arr: np.ndarray, lo: float, hi: float, nbins: int = 512) -> np.ndarray:
    """Compute 1D float histogram over ``[lo, hi]`` matching ``np.histogram`` bit-for-bit."""
    nbins = int(nbins)
    if arr.size == 0 or hi < lo:
        return np.zeros(nbins, dtype=np.int64)
    if hi == lo:
        counts, _ = np.histogram(arr, bins=nbins, range=(lo, hi))
        return counts.astype(np.int64, copy=False)

    flat = np.ascontiguousarray(arr).ravel()
    if not np.issubdtype(flat.dtype, np.floating):
        counts, _ = np.histogram(flat, bins=nbins, range=(lo, hi))
        return counts.astype(np.int64, copy=False)

    edges = np.linspace(lo, hi, nbins + 1, endpoint=True, dtype=flat.dtype)
    e0 = edges[0]
    e_last = edges[-1]
    span = float(e_last) - float(e0)
    if not math.isfinite(span) or span <= 0.0:
        counts, _ = np.histogram(flat, bins=nbins, range=(lo, hi))
        return counts.astype(np.int64, copy=False)

    inv_width = float(nbins) / span
    n_chunks = min(max(1, int(numba.get_num_threads()) * 4), max(1, (flat.size + 4095) // 4096))
    local_h = _hist_chunks_f(flat, edges, e0, e_last, inv_width, nbins, n_chunks)
    return local_h.sum(axis=0)


@numba.njit(parallel=True, cache=True)
def _local_max_2d_masked(score, mask, out):
    """2D masked 3x3 nearest-boundary plateau local maxima."""
    height, width = score.shape
    for y in numba.prange(height):
        ym = 0 if y == 0 else y - 1
        yp = height - 1 if y + 1 == height else y + 1
        for x in range(width):
            if not mask[y, x]:
                continue
            v = score[y, x]
            if v != v:
                continue
            xm = 0 if x == 0 else x - 1
            xp = width - 1 if x + 1 == width else x + 1
            if (
                score[y, xm] > v
                or score[y, xp] > v
                or score[ym, xm] > v
                or score[ym, x] > v
                or score[ym, xp] > v
                or score[yp, xm] > v
                or score[yp, x] > v
                or score[yp, xp] > v
            ):
                continue
            out[y, x] = True


@numba.njit(parallel=True, cache=True)
def _local_max_3d_masked(score, mask, out, rows_per_block: int):
    """3D masked 3x3x3 nearest-boundary plateau local maxima (in-plane early reject)."""
    depth, height, width = score.shape
    n_rows = depth * height
    n_blocks = (n_rows + rows_per_block - 1) // rows_per_block
    for b in numba.prange(n_blocks):
        start_r = b * rows_per_block
        stop_r = start_r + rows_per_block
        if stop_r > n_rows:
            stop_r = n_rows
        for row in range(start_r, stop_r):
            z = row // height
            y = row - z * height
            zm = 0 if z == 0 else z - 1
            zp = depth - 1 if z + 1 == depth else z + 1
            ym = 0 if y == 0 else y - 1
            yp = height - 1 if y + 1 == height else y + 1
            for x in range(width):
                if not mask[z, y, x]:
                    continue
                v = score[z, y, x]
                if v != v:
                    continue
                xm = 0 if x == 0 else x - 1
                xp = width - 1 if x + 1 == width else x + 1
                if (
                    score[z, y, xm] > v
                    or score[z, y, xp] > v
                    or score[z, ym, xm] > v
                    or score[z, ym, x] > v
                    or score[z, ym, xp] > v
                    or score[z, yp, xm] > v
                    or score[z, yp, x] > v
                    or score[z, yp, xp] > v
                ):
                    continue
                is_max = True
                for dz in (zm, zp):
                    for dy in (ym, y, yp):
                        if (
                            score[dz, dy, xm] > v
                            or score[dz, dy, x] > v
                            or score[dz, dy, xp] > v
                        ):
                            is_max = False
                            break
                    if not is_max:
                        break
                if is_max:
                    out[z, y, x] = True


def local_max_3x3_masked(score: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute ``mask & (score == ndi.maximum_filter(score, size=3, mode='nearest'))``."""
    out = np.zeros(score.shape, dtype=bool)
    if score.size == 0:
        return out
    score_c = np.ascontiguousarray(score)
    mask_c = np.ascontiguousarray(mask, dtype=bool)
    if score_c.ndim == 2:
        _local_max_2d_masked(score_c, mask_c, out)
    elif score_c.ndim == 3:
        rpb = _rows_per_block(score_c.shape[0] * score_c.shape[1])
        _local_max_3d_masked(score_c, mask_c, out, rpb)
    else:
        raise ValueError(f"Expected 2D or 3D score array, got {score_c.ndim}-D.")
    return out
