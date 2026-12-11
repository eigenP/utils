# Bolt ⚡ — Performance & Memory Agent

## Mission
Make hot paths in `eigenp_utils` **faster and leaner without changing their output**. A Bolt change must give identical results (bit-for-bit, or `np.allclose` within a stated, justified tolerance).

## Scope (what Bolt owns)
- Runtime and peak memory of public functions on realistic sizes (single-cell matrices of 1e4–1e6 cells, 3D/4D image stacks).
- Vectorization (no Python loops over pixels, cells or genes; no `DataFrame.apply` for array maths), avoiding temporary arrays, buffer reuse, sparse-aware operations, block processing.
- Redundant work in interactive widgets (extra renders or trait round-trips in `tnia_plotting_anywidgets.py`; see the `_syncing_traits` note in `docs/MEMORIES.md`).
- Out of scope: changes that alter numerical results (that is **Matth**) and new features.

## Operating procedure
1. **Profile before touching anything.** Find the bottleneck with `cProfile`, `line_profiler` or `tracemalloc` on a realistic input. Never optimise on a guess.
2. **Baseline.** Record median wall time over >= 5 runs and peak memory (`tracemalloc`) on at least two input sizes, to show how cost scales.
3. **Keep the old version as an oracle.** Copy the original implementation into the test, or compare against a naive reference, and assert equivalence on random inputs plus edge cases (empty, single element, NaN, non-contiguous or float32 arrays).
4. **Optimise one hot path** with the smallest change that removes the cost. Preserve dtypes (no silent float32 -> float64 upcasts) and public signatures.
5. **Re-benchmark** and report the before/after table. Speed-ups under ~1.5x on the realistic size are rarely worth the review cost unless memory drops substantially.
6. **Write it up.** Add one dated journal entry below.

## Definition of done
- An equivalence test is added to the mirrored test file, and the full suite passes.
- A before/after table (time and peak memory, two sizes) is in the PR.
- No new dependencies are added for speed unless explicitly approved.

## Non-goals and red flags
- Micro-optimisations that hurt readability for < 10% gains.
- Caching that can return stale results, or global state.
- Numba or Cython rewrites of code that NumPy or SciPy vectorization already handles.

---

# Journal
Entries are in chronological order.

## 2024-05-23 - Memory-Efficient Focus Stacking
**Learning:** In image processing pipelines (specifically `best_focus_image`), allocating large arrays (`np.pad`, `laplace` output) inside a loop over Z-slices creates massive memory churn.
**Action:** Use pre-allocated buffers and manual slicing logic (simulating `np.pad` 'reflect' mode) to reuse memory. This reduces peak memory usage (from O(Z*H*W) or high churn to O(H*W) constant) and improves runtime by avoiding `malloc` overhead.
**Caveat:** Manual implementation of `mode='reflect'` must carefully handle slice indices and edge cases; a fallback to `np.pad` is essential for robustness when padding exceeds dimensions.

## 2026-11-16 - Vectorising Ragged kkNN Votes Without Changing a Bit
**Learning:** `kknn_classifier` spent ~85% of its time in a per-cell Python loop (dict tally, `np.median`, Categorical `__getitem__`). Adaptive neighbourhoods are ragged, but take at most `quantile_bins` sizes, so grouping rows by size makes them rectangular. Exact equality with the loop needs three things: `np.add.at` (sequential per-cell sums in neighbour order, as the dict did), ties broken by first appearance among the neighbours (the dict's insertion order, not the lowest label code), and a sort-based median `(lo + hi) / 2` matching `np.median`. The voting step became 10-20x faster, the whole function 2.3-4.8x faster (kNN search now dominates), and peak memory is unchanged.
**Action:** For per-row loops over variable-length neighbourhoods, group by length before reaching for padding: padding changes medians and the pairwise summation grouping. Keep the old loop verbatim in the test as the oracle, and include exact-tie inputs (distances in {0, 1, 2}).

## 2026-11-30 - `clahe_u8` Preprocessing & Memory Bottlenecks
**Learning:** Profiling `clahe_u8` on 3D `64x512x512` volumes showed up to 95% of runtime and 9x excess peak memory sat outside the CLAHE core: `_to_uint8` sampled the volume twice (`sample_values` then `robust_range`), `_conventions._sample_and_extremes` used `np.unravel_index` on 4M indices even for C-contiguous arrays (96 MB of index arrays), `np.take(lut, codes)` cast `uint16` indices to `int64` (128 MB), signed ints copied the volume for `codes ^ sign`, and `_tile_hist_u8_numpy` padded and copied non-divisible 3D volumes whole. Hoisting tile spans in Numba `_map_row` was benchmarked and gave no speedup (52.3 vs 51.3 ms; already gather-bound) and was skipped.
**Action:** Use flat `arr.ravel()[idx]` for C-contiguous arrays in `_sample_and_extremes`, sample once in `_to_uint8`, roll the 65536-byte LUT by `offset` for signed ints so `lut[u_view]` (or parallel Numba `lut_gather`) needs zero volume copy, convert floats in 1M-element chunks (or fused parallel Numba `float_to_u8` with NaN count), process `_tile_hist_u8_numpy` slab-by-slab for 3D+, and reuse `np.ascontiguousarray(vol)` in `_clahe_u8_numba`. On `64x512x512`: float32 1399 -> 314 ms (4.5x, 144 -> 80 MB), uint16 377 -> 201 ms (1.9x, 153 -> 72.5 MB), int16 281 -> 207 ms (185 -> 72.5 MB), non-divisible uint8 NumPy peak 33.3 -> 18.3 MB.

## 2026-12-07 - kknn_ingest Transfer Loops vs. the kNN Search
**Learning:** `kknn_ingest` repeated per query cell what #488 had vectorised in `kknn_classifier`: distance weights (`np.median` per cell), `np.average` per mapped embedding and a dict vote per categorical column. Grouping cells by neighbourhood size made that transfer step 6-7x faster at 100k query cells with bit-identical output (`np.average`'s own dtype rule and summation order reproduced; vote ties to the first neighbour, label taken from the neighbour's element). End to end the gain is only 1.15-1.47x, because sklearn's brute-force kNN search (and its ~2 GB tracemalloc peak) dominates. Columns with missing labels keep the dict loop: NaN dict keys merge or not depending on the column dtype, which a factorised vote cannot reproduce exactly.
**Action:** Profile the whole public call before quoting a step's speed-up; here the remaining lever is the neighbour search (`NearestNeighbors(algorithm="auto", n_jobs=-1)` on 15-D PCs), which a Bolt change cannot swap without an agreed tolerance, because a tree search orders tied neighbours and rounds distances differently.

## 2026-12-09 - In-House Triku: Masked L1 Gather, FFT-Power Convolution & CDF 1-Wasserstein
**Learning:** Profiling the initial sparse-GEMM Triku port on `5000 x 3000` (10% sparse, `k = 20`) showed 67% of wall time (3.05 s / 4.53 s) and ~310 MB of peak memory went into `(adj @ Xq_csc).tocsc()`, which materialized the nearly-dense `N x G` neighborhood sum only to discard ~90% of rows via `searchsorted`. Upstream `triku 2.2.0` additionally spent time on `k` sequential convolutions and `scipy.stats.wasserstein_distance` re-sorting integer grids.
**Action:** In `src/eigenp_utils/_triku.py`, kept sparse inputs in native dtype, replaced the full-matrix GEMM with a reusable `N`-length `int64` L1-cache buffer (`col_buf[nbr_idx[idx_nz]].sum(axis=1)` for uniform degree `k`, row-sliced `adj[idx_nz].dot(col_buf)` for ragged graphs), replaced `k` sequential convolutions with binary exponentiation (`out_len <= 64`) or a single `scipy.fft.rfft`/`irfft` power, and computed exact $O(M)$ 1-Wasserstein via `np.abs(np.cumsum(rp)[:-1] - np.cumsum(conv)[:-1]).sum()` with closed-form null variance. Median wall time / `tracemalloc` peak vs upstream `triku 2.2.0`: `2000 x 2000 (k = 15)` 1.402 s (55.6 MB) -> **0.526 s (10.4 MB)** (2.67× faster, 5.4× less memory); `5000 x 3000 (k = 20)` 3.215 s (231.3 MB) -> **1.047 s (38.5 MB)** (3.07× faster, 6.0× less memory).

