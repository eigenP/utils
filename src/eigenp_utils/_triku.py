# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy",
#     "scipy",
# ]
# ///
"""Pure NumPy/SciPy implementation of Triku kNN Wasserstein feature selection.

Based on the Triku algorithm by Alex M. Ascensión et al., *GigaScience* 11
(2022), giac017 (https://doi.org/10.1093/gigascience/giac017; reference
implementation at https://github.com/alexmascension/triku, BSD 3-Clause
license).

Mathematical and numerical fixes relative to upstream ``triku`` 2.2.0:
- Uses ``k - 1`` convolutions of the marginal PMF with the positive-cell PMF
  (summing 1 positive cell + ``k - 1`` random neighbors = ``k`` cells, matching
  the observed neighborhood sum; upstream ran ``k`` convolutions = ``k + 1``
  cells, creating a mean-dependent null bias).
- Quantizes expression values once before neighborhood summation (eliminating
  truncation mismatch) and uses per-gene adaptive binning on continuous data
  (exact scale invariance; avoids zero-collapse on small-scale float layers
  such as scVI normalized frequencies).
- Accumulates ``yp[0] += p_zeros`` instead of overwriting bin 0.
- Preserves zero-distance duplicate-cell neighbors in sparse ``distances``.
- Replaces fixed log-spaced windows in baseline subtraction with an equal-count
  rolling median/mean (zero empty-bin warnings, no singleton-marker wipeout, no
  floating-point endpoint misses).
- Uses signed distance below the secant line in the automatic knee cutoff so
  left-tail negative outliers cannot hijack selection.
- Replaces sequential convolutions and sorting-based Wasserstein distance with
  a single ``rfft`` power (or binary convolution for tiny supports), closed-form
  null variance, and exact O(M) CDF L1 distance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
from scipy.fft import irfft, next_fast_len, rfft


@dataclass(frozen=True)
class TrikuResult:
    """Output of :func:`triku_scores`."""

    highly_variable: np.ndarray
    distance: np.ndarray
    distance_uncorrected: np.ndarray
    cutoff: float
    k: int
    is_integer_counts: bool


def _as_csc_clean(X) -> sp.csc_matrix:
    """Convert dense / spmatrix / sparray to CSC with no explicit zeros.

    Validates finiteness and non-negativity without mutating the caller's array,
    preserving native float32/int32 storage to avoid doubling memory footprint.
    """
    if sp.issparse(X):
        X_csc = sp.csc_matrix(X, copy=True)
        X_csc.sum_duplicates()
        X_csc.eliminate_zeros()
        data = X_csc.data
    else:
        arr = np.asarray(X)
        if arr.ndim != 2:
            raise ValueError(f"Expected a 2-D expression matrix, got shape {arr.shape}.")
        if arr.size > 0:
            if not np.all(np.isfinite(arr)):
                raise ValueError("Expression matrix contains NaN or infinite values.")
            if float(np.min(arr)) < 0.0:
                raise ValueError(
                    "Expression matrix contains negative values; Triku requires non-negative values."
                )
        X_csc = sp.csc_matrix(arr)
        X_csc.eliminate_zeros()
        return X_csc

    if X_csc.ndim != 2:
        raise ValueError(f"Expected a 2-D expression matrix, got shape {X_csc.shape}.")
    if data.size > 0:
        if not np.all(np.isfinite(data)):
            raise ValueError("Expression matrix contains NaN or infinite values.")
        if float(np.min(data)) < 0.0:
            raise ValueError(
                "Expression matrix contains negative values; Triku requires non-negative values."
            )
    return X_csc


def build_knn_adjacency(
    distances,
    connectivities=None,
    *,
    knn: Optional[int] = None,
    dist_conn: Literal["dist", "conn"] = "dist",
) -> Tuple[sp.csr_matrix, int]:
    """Build binary (N x N) kNN adjacency matrix including self-loops.

    Parameters
    ----------
    distances
        Sparse (N x N) neighbor distance matrix (e.g. ``adata.obsp['distances']``).
        Stored entries define neighbors (preserving zero-distance duplicate cells).
    connectivities
        Optional sparse (N x N) connectivity matrix (required when
        ``dist_conn='conn'``).
    knn
        Total neighborhood size including self (as in Scanpy's ``n_neighbors``).
        Inferred from the median row degree when ``None``.
    dist_conn
        ``'dist'`` uses stored entries of ``distances``; ``'conn'`` picks the
        top ``knn - 1`` off-diagonal entries of ``connectivities`` per row
        (falling back to ``distances`` if a row has fewer connected neighbors).

    Returns
    -------
    knn_adj : scipy.sparse.csr_matrix
        Float64 binary (0/1) CSR matrix with ones on the diagonal.
    k : int
        Effective neighborhood size (including self).
    """
    if dist_conn not in ("dist", "conn"):
        raise ValueError(
            f"dist_conn must be 'dist' or 'conn', got {dist_conn!r}."
        )

    if dist_conn == "dist":
        if distances is None:
            raise ValueError("distances matrix is required when dist_conn='dist'.")
        D = sp.csr_matrix(distances, copy=True)
        n = D.shape[0]
        if D.shape != (n, n):
            raise ValueError(f"distances must be square, got shape {D.shape}.")
        D.sum_duplicates()
        # Use stored sparsity structure so 0-distance duplicate cells are preserved.
        adj = sp.csr_matrix(
            (np.ones(D.indices.size, dtype=np.float64), D.indices.copy(), D.indptr.copy()),
            shape=(n, n),
        )
        adj = adj + sp.eye(n, format="csr", dtype=np.float64)
        adj.sum_duplicates()
        adj.data[:] = 1.0
        adj.sort_indices()
        row_deg = np.diff(adj.indptr)
        k_eff = int(knn) if knn is not None else int(round(float(np.median(row_deg)))) if n > 0 else 0
        # If the graph actually has uniform degree differing from metadata knn (e.g.
        # Scanpy clamped n_neighbors on tiny datasets), prefer actual median degree.
        if n > 0:
            actual_med = int(round(float(np.median(row_deg))))
            if knn is None or actual_med != k_eff:
                k_eff = actual_med
        return adj, k_eff

    # dist_conn == "conn"
    if connectivities is None:
        raise ValueError("connectivities matrix is required when dist_conn='conn'.")
    C = sp.csr_matrix(connectivities, copy=True)
    n = C.shape[0]
    if C.shape != (n, n):
        raise ValueError(f"connectivities must be square, got shape {C.shape}.")
    C.sum_duplicates()
    C.eliminate_zeros()

    D = sp.csr_matrix(distances, copy=True) if distances is not None else None
    if D is not None:
        if D.shape != (n, n):
            raise ValueError(f"distances must be square with shape {(n, n)}, got {D.shape}.")
        D.sum_duplicates()

    if knn is None:
        if D is not None:
            knn = int(round(float(np.median(np.diff(D.indptr))))) + 1
        else:
            knn = int(round(float(np.median(np.diff(C.indptr))))) + 1
    k_eff = min(int(knn), n)
    if k_eff < 1:
        return sp.csr_matrix((n, n), dtype=np.float64), 0

    k_other = k_eff - 1
    out_indices_list = []
    out_indptr = np.empty(n + 1, dtype=np.int64)
    out_indptr[0] = 0

    for row in range(n):
        s, e = C.indptr[row], C.indptr[row + 1]
        idx_row = C.indices[s:e]
        data_row = C.data[s:e]
        # Exclude self-loop from connectivity candidates
        not_self = idx_row != row
        idx_row = idx_row[not_self]
        data_row = data_row[not_self]

        if k_other == 0:
            chosen = np.empty(0, dtype=np.int64)
        elif len(data_row) >= k_other:
            if len(data_row) == k_other:
                chosen = idx_row
            else:
                part = np.argpartition(-data_row, k_other - 1)[:k_other]
                chosen = idx_row[part]
        elif D is not None:
            ds, de = D.indptr[row], D.indptr[row + 1]
            d_idx = D.indices[ds:de]
            d_idx = d_idx[d_idx != row]
            chosen = d_idx[:k_other]
        else:
            chosen = idx_row

        row_nbrs = np.empty(1 + len(chosen), dtype=np.int64)
        row_nbrs[0] = row
        row_nbrs[1:] = chosen
        out_indices_list.append(row_nbrs)
        out_indptr[row + 1] = out_indptr[row] + len(row_nbrs)

    out_indices = np.concatenate(out_indices_list) if out_indices_list else np.empty(0, dtype=np.int64)
    adj = sp.csr_matrix(
        (np.ones(out_indices.size, dtype=np.float64), out_indices, out_indptr),
        shape=(n, n),
    )
    adj.sum_duplicates()
    adj.data[:] = 1.0
    adj.sort_indices()
    return adj, k_eff


def _convolve_null_pmf(y0: np.ndarray, yp: np.ndarray, n_nbrs: int) -> np.ndarray:
    """Compute exact PMF of Y_0 + sum_{r=1}^{n_nbrs} Y_r.

    Uses binary exponentiation via ``np.convolve`` for small output supports
    and a single ``scipy.fft.rfft`` / ``irfft`` pass for larger supports.
    """
    if n_nbrs <= 0:
        return y0.copy()

    out_len = len(y0) + n_nbrs * (len(yp) - 1)
    if out_len <= 64:
        # Exact binary exponentiation for small supports (e.g. binary / low-count genes)
        res = y0
        base = yp
        exp = n_nbrs
        while exp > 0:
            if exp & 1:
                res = np.convolve(res, base)
            exp >>= 1
            if exp > 0:
                base = np.convolve(base, base)
        conv = np.maximum(res, 0.0)
    else:
        n_fft = next_fast_len(out_len, real=True)
        Y0_f = rfft(y0, n_fft)
        Yp_f = rfft(yp, n_fft)
        conv = irfft(Y0_f * (Yp_f ** n_nbrs), n_fft)[:out_len]
        conv = np.maximum(conv, 0.0)

    total = float(conv.sum())
    if total > 0.0:
        conv /= total
    return conv


def subtract_baseline(
    mean_expr: np.ndarray,
    emd: np.ndarray,
    *,
    valid_mask: Optional[np.ndarray] = None,
    n_windows: int = 75,
    method: Literal["median", "mean", "none"] = "median",
    min_window_genes: int = 51,
) -> np.ndarray:
    """Subtract an expression-dependent baseline from uncorrected Triku EMD.

    Uses a 2-pass robust rolling baseline over genes sorted by mean expression:
    1. Fits a coarse rolling baseline and uses the one-sided lower MAD of its
       residuals to identify background genes (excluding upward signal markers
       so a dense band of co-expressed markers cannot hijack the local median).
    2. Fits a clamped equal-count rolling median/mean through the background
       genes and interpolates smoothly in ``log10(mean_expr)`` across all valid
       genes. Emits zero empty-slice warnings and never wipes out isolated
       high-expression markers.
    """
    if method not in ("median", "mean", "none"):
        raise ValueError(
            f"distance_correction must be 'median', 'mean', or 'none', got {method!r}."
        )
    if not isinstance(n_windows, (int, np.integer)) or isinstance(n_windows, bool) or n_windows < 1:
        raise ValueError(f"n_windows must be a positive integer, got {n_windows!r}.")

    mean_expr = np.asarray(mean_expr, dtype=np.float64)
    emd = np.asarray(emd, dtype=np.float64)
    out = emd.copy()

    if method == "none" or len(emd) == 0:
        return out

    if valid_mask is None:
        valid = np.isfinite(mean_expr) & np.isfinite(emd) & (mean_expr > 0.0)
    else:
        valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(mean_expr) & np.isfinite(emd)

    valid_idx = np.flatnonzero(valid)
    n_valid = valid_idx.size
    if n_valid == 0:
        return out

    order = np.argsort(mean_expr[valid_idx], kind="mergesort")
    x_sorted = np.log10(np.maximum(mean_expr[valid_idx[order]], 1e-300))
    y_sorted = emd[valid_idx[order]]

    def _rolling(arr: np.ndarray, w_in: int) -> np.ndarray:
        n = arr.size
        w = max(1, int(w_in))
        if w % 2 == 0:
            w += 1
        if n <= w:
            val = float(np.median(arr) if method == "median" else np.mean(arr))
            return np.full(n, val, dtype=np.float64)
        half = w // 2
        if method == "median":
            # Interior slice [half : n - half] never touches boundary padding.
            interior = ndi.median_filter(arr, size=w, mode="nearest")[half : n - half]
        else:
            cs = np.empty(n + 1, dtype=np.float64)
            cs[0] = 0.0
            np.cumsum(arr, out=cs[1:])
            interior = (cs[w:] - cs[:-w]) / float(w)
        res = np.empty(n, dtype=np.float64)
        res[half : n - half] = interior
        res[:half] = interior[0]
        res[n - half :] = interior[-1]
        return res

    # Pass 1: coarse baseline + one-sided lower MAD to exclude upward signal outliers.
    w_coarse = max(int(min_window_genes), int(n_valid // 5))
    b_coarse = _rolling(y_sorted, w_coarse)
    resid = y_sorted - b_coarse
    med_r = float(np.median(resid))
    lower_dev = med_r - resid[resid <= med_r]
    sigma_lo = 1.4826 * float(np.median(lower_dev)) if lower_dev.size > 0 else 0.0
    if sigma_lo > 0.0:
        bg_mask = resid <= (med_r + 3.5 * sigma_lo)
    else:
        bg_mask = np.ones(n_valid, dtype=bool)

    if int(bg_mask.sum()) < max(5, min(15, n_valid // 4)):
        bg_mask = np.ones(n_valid, dtype=bool)

    # Pass 2: smooth rolling baseline over background genes, interpolated across all valid genes.
    x_bg = x_sorted[bg_mask]
    y_bg = y_sorted[bg_mask]
    w_bg = max(int(min_window_genes), int(y_bg.size // int(n_windows)))
    b_bg = _rolling(y_bg, w_bg)
    baseline_sorted = np.interp(x_sorted, x_bg, b_bg)

    out[valid_idx[order]] = y_sorted - baseline_sorted
    return out


def select_cutoff_curve(scores: np.ndarray, *, s: float = -0.01) -> float:
    """Automatic knee/elbow cutoff on sorted scores via signed distance below secant.

    Parameters
    ----------
    scores
        1-D array of finite gene scores.
    s
        Sensitivity offset around the peak knee distance. Negative values lower
        the cutoff (selecting more genes); positive values raise it (selecting
        fewer genes). Recommended range: ``[-0.1, 0.1]``.

    Returns
    -------
    float
        Cutoff threshold; features with ``scores > cutoff`` are selected.
    """
    y = np.asarray(scores, dtype=np.float64)
    y = y[np.isfinite(y)]
    n = y.size
    if n == 0:
        return float("nan")
    if n == 1:
        return float(y[0])

    sorted_y = np.sort(y)
    min_y, max_y = float(sorted_y[0]), float(sorted_y[-1])
    if max_y <= min_y:
        return max_y

    # Secant from (0, min_y) to (n - 1, max_y); positive h = curve lies below secant.
    u = np.arange(n, dtype=np.float64)
    secant = min_y + (max_y - min_y) * (u / float(n - 1))
    h = secant - sorted_y
    h_max = float(np.max(h))
    if h_max <= 0.0:
        return max_y

    dist_s = (1.0 - abs(float(s))) * h_max
    s_idx = np.flatnonzero(h >= dist_s)
    idx = int(s_idx[-1]) if s >= 0 else int(s_idx[0])
    return float(sorted_y[idx])


def select_features(
    scores: np.ndarray,
    *,
    n_features: Optional[int] = None,
    s: float = -0.01,
    eligible_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Select highly variable features by fixed count or automatic knee curve.

    Returns ``(highly_variable_mask, cutoff)``. When ``n_features`` is an
    integer, selects exactly ``min(n_features, n_eligible)`` genes (stable
    tie-breaking, never raises ``IndexError``).
    """
    scores = np.asarray(scores, dtype=np.float64)
    n_genes = scores.size
    eligible = (
        np.isfinite(scores)
        if eligible_mask is None
        else (np.asarray(eligible_mask, dtype=bool) & np.isfinite(scores))
    )
    elig_idx = np.flatnonzero(eligible)
    n_elig = elig_idx.size
    hvg = np.zeros(n_genes, dtype=bool)

    if n_features is None:
        if n_elig == 0:
            return hvg, float("nan")
        cutoff = select_cutoff_curve(scores[elig_idx], s=s)
        hvg[elig_idx] = scores[elig_idx] > cutoff
        return hvg, cutoff

    if (
        not isinstance(n_features, (int, np.integer))
        or isinstance(n_features, bool)
        or n_features <= 0
    ):
        raise ValueError(f"n_features must be None or a positive integer, got {n_features!r}.")

    if n_elig == 0:
        return hvg, float("nan")

    n_select = min(int(n_features), n_elig)
    if n_select == n_elig:
        hvg[elig_idx] = True
        return hvg, float(np.min(scores[elig_idx]))

    # Stable descending order guarantees exact n_select genes even with ties.
    order = np.argsort(-scores[elig_idx], kind="stable")
    chosen = elig_idx[order[:n_select]]
    hvg[chosen] = True
    cutoff = float(scores[chosen[-1]])
    return hvg, cutoff


def triku_scores(
    X,
    knn_adj,
    *,
    n_features: Optional[int] = None,
    n_divisions: Optional[int] = None,
    n_bins: int = 64,
    integer_exact_max: int = 512,
    s: float = -0.01,
    n_windows: int = 75,
    min_knn: int = 6,
    distance_correction: Literal["median", "mean", "none"] = "median",
) -> TrikuResult:
    """Compute Triku kNN Wasserstein distances and select localized features.

    Parameters
    ----------
    X
        Non-negative ``(n_cells, n_genes)`` dense array or SciPy sparse
        matrix/array. Not mutated.
    knn_adj
        Binary ``(n_cells, n_cells)`` kNN adjacency matrix **including self**
        (e.g. from :func:`build_knn_adjacency`).
    n_features
        Number of features to select, or ``None`` for automatic knee selection.
    n_divisions
        Optional fixed quantization resolution (bins per unit). When ``None``
        (default), exact integer bins are used for integer-valued counts up to
        ``integer_exact_max`` and per-gene adaptive ``n_bins`` binning is used
        for continuous data (guaranteeing exact positive-scale invariance).
    n_bins
        Number of quantization bins per gene for continuous (or very large
        integer) expression when ``n_divisions`` is ``None``. Default ``64``.
    integer_exact_max
        Maximum gene count value kept on an exact 1-per-integer grid when
        ``X`` is integer-valued and ``n_divisions`` is ``None``.
    s
        Sensitivity factor for automatic knee selection when ``n_features`` is
        ``None``.
    n_windows
        Target number of equal-count windows for baseline subtraction.
    min_knn
        Minimum number of expressing cells required for a gene to be scored;
        rarer genes receive uncorrected EMD ``0.0``.
    distance_correction
        Baseline subtraction method: ``'median'`` (default), ``'mean'``, or
        ``'none'``.

    Returns
    -------
    TrikuResult
    """
    if distance_correction not in ("median", "mean", "none"):
        raise ValueError(
            f"distance_correction must be 'median', 'mean', or 'none', got {distance_correction!r}."
        )
    if n_divisions is not None:
        if (
            not isinstance(n_divisions, (int, np.integer))
            or isinstance(n_divisions, bool)
            or n_divisions <= 0
        ):
            raise ValueError(
                f"n_divisions must be None or a positive integer, got {n_divisions!r}."
            )
    if not isinstance(n_bins, (int, np.integer)) or isinstance(n_bins, bool) or n_bins < 2:
        raise ValueError(f"n_bins must be an integer >= 2, got {n_bins!r}.")
    if not isinstance(min_knn, (int, np.integer)) or isinstance(min_knn, bool) or min_knn < 1:
        raise ValueError(f"min_knn must be a positive integer, got {min_knn!r}.")
    if not isinstance(n_windows, (int, np.integer)) or isinstance(n_windows, bool) or n_windows < 1:
        raise ValueError(f"n_windows must be a positive integer, got {n_windows!r}.")
    if n_features is not None and (
        not isinstance(n_features, (int, np.integer))
        or isinstance(n_features, bool)
        or n_features <= 0
    ):
        raise ValueError(f"n_features must be None or a positive integer, got {n_features!r}.")

    X_csc = _as_csc_clean(X)
    n_cells, n_genes = X_csc.shape

    adj = sp.csr_matrix(knn_adj, dtype=np.float64, copy=True)
    if adj.shape != (n_cells, n_cells):
        raise ValueError(
            f"knn_adj shape {adj.shape} does not match n_cells={n_cells}."
        )
    adj.sum_duplicates()
    adj.eliminate_zeros()
    if adj.nnz > 0:
        adj.data[:] = 1.0
    adj.sort_indices()

    if n_cells == 0 or n_genes == 0:
        empty_b = np.zeros(n_genes, dtype=bool)
        empty_f = np.zeros(n_genes, dtype=np.float64)
        return TrikuResult(empty_b, empty_f, empty_f.copy(), float("nan"), 0, True)

    row_deg = np.diff(adj.indptr)
    k = int(round(float(np.median(row_deg))))
    if k < 2:
        zeros_b = np.zeros(n_genes, dtype=bool)
        zeros_f = np.zeros(n_genes, dtype=np.float64)
        return TrikuResult(zeros_b, zeros_f, zeros_f.copy(), float("nan"), k, True)

    is_int_matrix = (
        X_csc.nnz > 0
        and (
            np.issubdtype(X_csc.dtype, np.integer)
            or bool(np.allclose(X_csc.data, np.rint(X_csc.data), atol=1e-6))
        )
    )

    # Fast gather layout when every cell has exact degree k (the common kNN case);
    # falls back to row-sliced CSR dot product for ragged-degree graphs.
    uniform_degree = bool(np.all(row_deg == k))
    nbr_idx = adj.indices.reshape(n_cells, k) if uniform_degree else None

    col_buf = np.zeros(n_cells, dtype=np.int64)
    scored_mask = np.zeros(n_genes, dtype=bool)
    uncorrected = np.zeros(n_genes, dtype=np.float64)
    n_nbrs = k - 1

    for j in range(n_genes):
        s0, e0 = X_csc.indptr[j], X_csc.indptr[j + 1]
        n_nz = e0 - s0
        if n_nz < min_knn:
            continue
        idx_nz = X_csc.indices[s0:e0]
        vals = X_csc.data[s0:e0].astype(np.float64, copy=False)
        vmin = float(vals.min())
        vmax = float(vals.max())
        if vmax <= 0.0:
            continue

        scored_mask[j] = True
        if vmin == vmax:
            # Binary / constant-when-positive gene: unit grid {0, 1} is exact and minimal.
            c_q = np.ones(n_nz, dtype=np.int64)
        elif n_divisions is not None:
            c_q = np.rint(vals * int(n_divisions)).astype(np.int64)
        elif is_int_matrix and vmax <= integer_exact_max:
            c_q = np.rint(vals).astype(np.int64)
        else:
            # Outlier-robust upper reference (99th percentile, dropping >= 1 extreme
            # cell when n_nz >= 20) so a single extreme spike cannot crush all other
            # expressing cells into bin 0; stays strictly positive-scale-invariant.
            drop = max(1, n_nz // 100) if n_nz >= 20 else 0
            v_hi = float(np.partition(vals, n_nz - 1 - drop)[n_nz - 1 - drop])
            if v_hi <= 0.0:
                v_hi = vmax
            scale = float(n_bins) / v_hi
            c_q = np.minimum(np.rint(vals * scale).astype(np.int64), n_bins)

        max_c = int(c_q.max())
        if max_c <= 0:
            continue

        # Compute neighborhood sums strictly at expressing cells using a reusable
        # L1-cache buffer (avoids materializing the dense N x G knn_expr matrix).
        col_buf[idx_nz] = c_q
        if uniform_degree:
            kc_q = col_buf[nbr_idx[idx_nz]].sum(axis=1)
        else:
            kc_q = np.rint(adj[idx_nz].dot(col_buf)).astype(np.int64)
        col_buf[idx_nz] = 0

        p0 = 1.0 - float(n_nz) / float(n_cells)
        y0 = np.bincount(c_q, minlength=max_c + 1).astype(np.float64) / float(n_nz)
        yp = y0 * (1.0 - p0)
        yp[0] += p0  # Add p0 (never overwrite bin 0 mass)

        # Exact closed-form variance of Y_0 + sum_{r=1}^{k-1} Y_r
        bins = np.arange(max_c + 1, dtype=np.float64)
        mu0 = float(np.dot(bins, y0))
        var0 = float(np.dot((bins - mu0) ** 2, y0))
        mup = float(np.dot(bins, yp))
        varp = float(np.dot((bins - mup) ** 2, yp))
        var_total = var0 + float(n_nbrs) * varp
        if var_total <= 1e-18:
            continue
        std = float(np.sqrt(var_total))

        conv = _convolve_null_pmf(y0, yp, n_nbrs)
        out_len = conv.size
        max_kc = int(kc_q.max()) if kc_q.size > 0 else 0
        L = max(out_len, max_kc + 1)

        rp = np.bincount(kc_q, minlength=L).astype(np.float64) / float(n_nz)
        if out_len < L:
            conv = np.pad(conv, (0, L - out_len))

        # Exact 1-Wasserstein distance on contiguous integer grid {0, ..., L-1}
        cdf_diff = np.cumsum(rp) - np.cumsum(conv)
        uncorrected[j] = float(np.abs(cdf_diff[:-1]).sum()) / std

    mean_expr = np.asarray(X_csc.sum(axis=0), dtype=np.float64).ravel() / float(n_cells)
    corrected = subtract_baseline(
        mean_expr,
        uncorrected,
        valid_mask=scored_mask,
        n_windows=n_windows,
        method=distance_correction,
    )

    hvg, cutoff = select_features(
        corrected,
        n_features=n_features,
        s=s,
        eligible_mask=scored_mask,
    )

    return TrikuResult(
        highly_variable=hvg,
        distance=corrected,
        distance_uncorrected=uncorrected,
        cutoff=cutoff,
        k=k,
        is_integer_counts=is_int_matrix,
    )
