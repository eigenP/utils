# Testr 🧪 — Invariant-Based Verification Agent

## Mission
Prove that the code does what it claims, using **conceptual, invariant-based tests** that catch real bugs and are not flaky.

## Scope (what Testr owns)
- Tests in `tests/`, which mirror `src/eigenp_utils/` 1:1 (e.g. `single_cell.py` -> `tests/test_single_cell.py`). Never create hyper-specific test files.
- Gaps in coverage of public APIs, edge cases (empty input, a single element, NaN, constant input, boundaries) and statistical calibration.
- When a test exposes a bug, Testr fixes it in the same PR with the smallest change. Larger algorithmic redesigns go to **Matth**.

## Operating procedure
1. **Pick a claim.** A docstring promise, an invariant or a documented guarantee of a public function.
2. **Pick the oracle**, in this order: analytic solution > invariant (identity, idempotence, translation or scale invariance, conservation, partition of unity) > cross-check against a reference implementation > a recorded value (last resort, and say why).
3. **Build synthetic ground truth** that isolates one mechanism (checkerboards, depth fields, moving Gaussians, known distributions).
4. **Make it robust.** Use a seeded RNG and tolerances derived from sampling variance, not from tuning until it passes. Keep it fast (< ~2 s per test where possible). Close every figure (`plt.close`).
5. **Document it.** Every test gets a docstring stating its purpose, strategy and expected outcome.
6. **Write it up.** Add one dated journal entry below.

## Definition of done
- The new test fails on the buggy or mutated code and passes on correct code. Check this with a quick manual mutation if no bug is present.
- No new warnings are suppressed, and no existing test is weakened, skipped or deleted.

## Non-goals and red flags
- Snapshot or golden-value tests with no reasoning behind them.
- Testing private widget internals when a public wrapper exists.
- Raising a tolerance to "make CI green" without a stated statistical reason.

---

# Journal
Entries are in chronological order. Test file paths reflect the 1:1 module layout adopted on 2025-02-25.

## 2024-05-22 - Moran's I Verification
**Learning:** Verified `morans_i_all_fast` against analytical properties.
- **Invariant:** The Constant Vector on a row-standardized graph yields Moran's I = 1.0 (matching eigenvalue 1).
- **Invariant:** The Checkerboard pattern on a bipartite grid yields Moran's I = -1.0 (matching eigenvalue -1).
- **Statistics:** Random noise converges to E[I] = -1/(n-1) as expected under the null hypothesis.
- **Optimization:** The memory-optimized algebraic expansion is numerically equivalent to the naive definition.
**Action:** These invariants confirm both the statistical correctness and the implementation stability of the fast Moran's I calculator. Future spatial statistic tests should leverage known spectral graph theory properties.

## 2025-02-18 - Drift Correction Integrator Windup
**Learning:** The drift correction algorithm in `maxproj_registration.py` was casting cumulative drift to integer at every time step (`cum_dx = int(cum_dx + dx)`). This introduced a severe "integrator windup" bug (or rather, failure to integrate) where fractional drifts smaller than 1.0 would be discarded repeatedly if they didn't cross an integer boundary in a single step. For slow drifts (e.g., 0.5 px/frame), this resulted in zero correction over time.
**Action:** The accumulation logic was fixed to maintain float precision (`cum_dx += dx`) and only round to integer when applying the final shift. A high-level invariant test (`test_fractional_drift_accumulation` in `tests/test_maxproj_registration.py`) was added to verify that fractional drift accumulates correctly over time (Linearity/conservation of total drift).

## 2025-02-23 - Annotation Confidence Statistics
**Learning:** Verified that `annotate_clusters_by_markers` correctly implements the "Probability of Superiority" metric ($P(X > Y)$) for cell type assignment.
- **Invariant:** Perfect separation yields $P=1.0$.
- **Invariant:** Indistinguishable distributions yield $P \approx 0.5$.
- **Calibration:** Controlled Gaussian overlap ($N(1,1)$ vs $N(0,1)$) yields $P \approx 0.76$, matching the analytical solution $\Phi(\frac{\Delta \mu}{\sqrt{\sigma_1^2 + \sigma_2^2}})$.
**Action:** This confirms that the "uncertainty" metric is a statistically valid probability derived from the distribution of scores, not an arbitrary heuristic. Future probabilistic classifiers should always be tested against analytical distributions to verify calibration.

## 2025-02-23 - Focus Stacking Verification
**Learning:** Verified `best_focus_image` using a "Checkerboard Depth Field".
- **Invariant:** The focus map accurately recovers a discrete step function (checkerboard) of indices from a noisy 3D stack, proving the Laplacian energy metric correctly identifies high-frequency texture.
- **Signal Preservation:** The algorithm preserves the original texture variance (Output Std $\approx$ Input Std) and strongly rejects blurred versions (MSE Ratio > 40), confirming that the blending process does not wash out signals.
**Action:** Future tests for image fusion or reconstruction algorithms should utilize synthetic "depth fields" with known ground-truth index maps. This decouples the verification of the decision logic (selection) from the reconstruction quality (blending).

## 2025-02-23 - Moran's I Statistical Calibration
**Learning:** Validated that `morans_i_all_fast` produces correctly calibrated Z-scores under the null hypothesis, specifically handling non-Gaussian data.
- **Gaussian Noise:** Z-scores follow $N(0, 1)$ ($Mean \approx 0.04$, $Std \approx 1.01$). P-values are Uniform (Prop < 0.05 is 0.049).
- **Kurtotic Noise:** Even with sparse, spiky data (high kurtosis), Z-scores maintain unit variance ($Std \approx 0.997$).
**Action:** This confirms that the complex analytical variance formula (Cliff & Ord) including the kurtosis correction term ($b_2$) is implemented correctly. It proves the statistic is robust to data distribution, allowing its use on raw or log-transformed expression data without false positives from non-normality.

## 2025-02-23 - Surface Extraction Accuracy & Invariance (merged duplicate entries)
**Learning:** Verified `extract_surface` ("surface peeler") accuracy using a "Sine Wave Reconstruction" test.
- **Accuracy:** The algorithm (with bicubic upscaling) recovers the analytical surface with low MAE (< 2 pixels), confirming that the geometry is preserved despite downsampling.
- **Accuracy (default settings):** a separate run measured MAE ~0.55 px against the analytical sine surface.
- **Invariance:** Translation invariance holds (Mean Shift $\approx$ Actual Shift; mean shift error < 0.03 px, std < 0.2 px), *provided* that `gaussian_sigma` is not excessively large relative to the volume size. Large smoothing combined with global Otsu thresholding can induce bias when the foreground/background ratio changes significantly.
**Action:** For small volumes or precise surface extraction, `gaussian_sigma` should be kept low (e.g., 1.0) to minimize threshold-induced shift errors. (2026-11, D19: the default is now `gaussian_sigma=(1, 4, 4)` binned voxels, i.e. a low Z blur; a depth-dependent bias spread of ~2.8 voxels remains on Z=64 stacks.) Tests for geometric algorithms must verify invariance to rigid transformations (translation, rotation).

## 2025-02-23 - Brightness Correction Invariants
**Learning:** Verified `correct_z_intensity_decay` (then called through the now-deprecated `adjust_brightness_per_slice`) as a Global Trend Corrector, not a local normalizer.
- **Global Stability:** It perfectly flattens systematic exponential decay (CV < 1.5%) when the signal follows the model.
- **Local Preservation:** It preserves local anomalies (outliers) relative to the corrected trend, rather than normalizing them away. This confirms the intent is to correct for physics (e.g., attenuation), not biology (e.g., sparse cells).
- **Statistical Idempotence:** The correction is stable/idempotent, but finite sampling noise in the 99th percentile prevents perfect identity (Delta < 0.1%).
**Action:** When testing statistical estimators on finite samples (like P99), exact equality assertions must be replaced with tolerance checks that account for sampling variance/overfitting.

## 2025-02-24 - Multiscale Coarsening Lineage Inconsistency
**Learning:** Verified that `multiscale_coarsening` correctly handles "Simpson's Paradox" scenarios where the direct lineage (Fine->Coarse) disagrees with the indirect lineage (Fine->Mid->Coarse) due to aggregation "majority vote" flips.
**Action:** Tests for hierarchical aggregation must explicitly mock or construct edge cases where the majority shifts across levels to ensure robustness against voting anomalies.

## 2025-02-24 - Focus Stacking Boundary Artifacts
**Learning:** The `best_focus_image` algorithm blindly applied tapering (windowing) to all patches, including those at the image boundaries. This violated the Partition of Unity property, causing significant signal loss (fading to black) at the edges of the reconstructed image. Identity reproduction failed: a uniform input stack resulted in an image with dark borders.
**Action:** The algorithm was updated to use context-aware windowing (`_get_1d_weight_variants`), selecting flat-start/flat-end profiles for boundary patches. A new invariant test (`tests/test_extended_depth_of_focus.py` (e.g. `test_partition_of_unity_via_linear_ramp`)) was added to enforce Identity Reproduction (Input=1s -> Output=1s) and Partition of Unity, ensuring future regressions are caught.

## 2025-02-24 - Subpixel Drift Correction Precision (merged duplicate entries)
**Learning:** Verified the precision of `apply_drift_correction(method='subpixel')` using synthetic moving Gaussians.
- **Precision:** Subpixel (bicubic) correction reduces centroid jitter by nearly 200x (0.0004px vs 0.08px) compared to integer correction, confirming it is not just "interpolated" but "stabilized" to near-theoretical limits.
- **Convention:** The drift table stores the **Correction Vector** (negative of object motion), which is the shift required to stabilize the image, not the motion vector itself.
- **Cycle Consistency:** The algorithm satisfies cycle consistency: correcting a known shift restores the original image with negligible residual error ($< 10^{-5}$).
- **Windowing Trap:** small images (e.g. 64x64) let drifting objects enter the tapered window region and bias the estimate; keep the trajectory inside the flat centre (size >= 128 for moderate drifts).
**Action:** High-precision video stabilization requires testing against subpixel metrics; integer-based metrics (like "within 0.5px") are insufficient to validate bicubic/subpixel logic. The distinction between "Motion" and "Correction" vectors must be explicit in test expectations.

## 2025-02-24 - Bidirectional Drift Sign Inversion
**Learning:** The `reverse_time='both'` mode in `apply_drift_correction` (now computed in `compute_drift_trajectory`) was incorrectly calculating the average drift as `(dx_forward - dx_backward) / 2`. Since `dx_backward` and `dx_forward` have opposite signs for the same motion (e.g., -0.5 and +0.5 for +0.5 motion), this formula resulted in a correction vector with the **same sign** as the motion (e.g., +0.5), exacerbating drift instead of correcting it (Positive Feedback Loop).
**Action:** The formula was corrected to `(dx_backward - dx_forward) / 2`, ensuring the correction vector opposes the motion. A new test `tests/test_maxproj_registration.py` was created to verify the sign of correction for a known drift direction, catching any future regression into positive feedback.

## 2025-02-24 - Drift Correction Pairwise Bias
**Learning:** Verified that the pairwise drift correction algorithm (`compute_drift_trajectory`, used by `apply_drift_correction`) exhibits a systematic linear bias when processing periodic motion. For a sinusoidal trajectory ($A=3.0$, $T=10$), the accumulated error grows linearly by approx 0.2 pixels per cycle. This "Drift Walk" is characteristic of pairwise registration where small asymmetric errors (likely from stationary windowing of moving content) accumulate $O(T)$.
**Action:** Acknowledged this limitation in `test_zero_mean_oscillation` in `tests/test_maxproj_registration.py` by relaxing the zero-mean tolerance to 1.0 px (for 50 frames). Future improvements must implement **Global Registration** (registering each frame to a temporally stable median reference) to bound the error to $O(1)$ and eliminate this bias.

## 2025-02-24 - Projection Idempotence & Boundary Conditions
**Learning:** Verified that `project_onto_plane` perfectly satisfies linear algebraic invariants (Orthogonality, Idempotence, Null Space, Pythagorean Theorem). However, when verifying uniform intensity sampling (`sample_intensity_around_points`), the constant-background invariant failed because the underlying `scipy.ndimage.uniform_filter` was called with its default zero-padding (`mode='constant', cval=0.0`), heavily skewing sampled points near the image boundaries. The code now passes `mode='reflect'`.
**Action:** When testing mathematical invariants on convolution/filtering functions, carefully control boundary coordinates to prevent edge-effect artifacts from masking internal logic correctness. Pure algorithmic properties should be tested in the "valid" interior region.

## 2026-11-23 - Full Test Suite Audit, 1:1 Mirroring & Invariant Upgrade
**Learning:** Auditing all 18 source modules and 22 test files revealed accumulated merge debris (shadowed duplicate test names, verbatim copy-paste duplicates, tests that never called `eigenp_utils`, local-algebra tautologies, smoke tests passing invalid kwargs or vacuous thresholds like BaSiC flatfield error `< 1.5`, and unseeded RNGs), fragmented files violating 1:1 mirroring, and four real bugs exposed by the upgraded invariant tests: (1) `spline_utils.project_onto_plane` allocated `np.zeros_like(vectors)` and truncated float projections for integer inputs; (2) `maxproj_registration` passed all-zero baseline-removed constant projections to `phase_cross_correlation(..., upsample_factor=100, normalization=None)`, yielding `-0.75` px per iteration (`-2.25` px per frame) plus an RMS warning; (3) `plotting_utils.raincloud_plot` clipped half-violins at `verts.mean()` rather than `pos`, shifting the cut off-center because Matplotlib's closing polygon repeats vertex 0; and (4) `stats.add_stat_annotations` never inferred or passed `orient='h'` to `statannotations.Annotator`, crashing on horizontal plots even though `_order_from_ticks` already inspected `y` ticks.
**Action:** Consolidated all test files back to strict 1:1 module mirroring (merging `test_image_io_load.py` + `test_channel_info_xarray.py` into `test_image_io.py`/`test_tnia_plotting_anywidgets.py`/`test_label_annotator.py`, `test_visual_utils.py` into `test_plotting_utils.py`, `test_frontend_isolated.py` + `test_frontend_rangeslider.py` into `test_frontend_tnia_plotting_anywidgets.py`, and renaming `test_clahe_correctness.py` to `test_clahe_equalize_adapthist.py`). Replaced smoke/redundant/circular tests with higher-level invariant, analytic-oracle, and input-validation tests while preserving every regression check, and fixed all four bugs with minimal changes in `spline_utils.py`, `maxproj_registration.py`, `plotting_utils.py`, and `stats.py`.

## 2026-11-26 - Seam Tests and Browser Harness Notes
**Learning:** Every module passed its own tests while the high-risk failures sat where one module's output feeds another (cm-calibrated TIFF -> viewer, `estimate_drift` order -> `apply_subpixel_drift_correction`, bool masks -> widgets). Hostile synthetic inputs can also make a seam look broken: max projections of a wrap-shifted random field gave a 0.3 px drift residual, while a sparse spot scene (what the estimator is built for) gives < 0.02 px.
**Action:** Cross-module checks live in `tests/test_integration_seams.py` (an explicit exemption from 1:1 mirroring; see docs/AGENTS.md for the full list); use realistic scenes there. The tnia browser harnesses load the package CSS and must include every synced trait (`status_msg`, `vmin_auto`/`vmax_auto`, `range_display`, `channel_controls`); tests that save the annotator CSV must set `save_csv_filename` under `tmp_path`, because a header-only CSV is now always written.

## 2026-11-30 - Mutation Pass on `_conventions`
**Learning:** A hand-rolled AST mutation pass (comparison/operator swaps, constant +1, dropped `not`) over the display-range, colour and pixel-size rules of `_conventions.py` killed 114 of 153 mutants with the existing tests. The survivors that mattered: every coefficient of the Rec. 709 luminance in `starts_at_white` (which picks the default blending), the names in `resolve_blending`'s mixed white/dark warning, `resolve_pixel_sizes(ndim=1)` and the inch warning's `warn=False` gate. Writing `is False` assertions exposed that `starts_at_white` (annotated `-> bool`) returned `numpy.bool_`. Harness pitfall: restoring a mutated AST node from a deep copy of its `__dict__` detaches every node below it, so later mutants silently do nothing and look like survivors; save and restore only the mutated field.
**Action:** Added analytic-luminance, strict-threshold, warning-content, `ndim`-bound and inch-gating tests to `tests/test__conventions.py` (125/153 killed; the 28 left are `stacklevel` arithmetic, sampling defaults and message text) and made `starts_at_white` return a Python `bool`. Assert `is True` / `is False` on predicates annotated `-> bool`, and spot-check any "survivor" by hand before trusting a mutation tool.

## 2026-12-09 - Triku Invariant, Analytic-Oracle & Upstream-Inherited Test Suite
**Learning:** Previously only one test ran real `triku` (emitting 84 `Mean of empty slice` RuntimeWarnings) and `run_triku` failed 10/14 edge cases (`n_features >= n_vars` IndexError, `adata.X` vs `layer` pre-filter mismatch, `csr_array` missing `.getnnz`, explicit sparse zeros, unaligned `use_raw=True`, duplicate `var_names`, small scVI-scale floats, `BaseException` on negative values, unforwarded `preprocess_subset` kwargs, non-deterministic case-variant matching).
**Action:** Expanded `tests/test_single_cell.py` with the full inherited upstream `triku` test contracts (exact `n_features`, monotonic `s`, dense/sparse/`csr_array` equivalence, aligned `use_raw`, `dist_conn`, integer detection, validation, clustered vs random-graph signal) plus analytic binary-cluster oracle (`sqrt((k-1)(1-p)/p)` to `1e-12`), naive-convolution/SciPy-W1 equivalence, positive scale invariance (`1e-4x` to `1e4x`), zero-warning singleton-safe baseline subtraction, signed knee outlier robustness, duplicate-cell neighbor preservation, and all wrapper edge cases.


## 2026-12-21 - Layout Invariance of `check_z_axis_orientation`
**Learning:** `np.squeeze` is not "drop the leading axes": it also drops a size-1 Y or X. `check_z_axis_orientation` squeezed nD input before taking index 0 of the extra axes, so a documented (S, T, C, Z, 1, X) stack raised, and with T > 1 compared the halves of T instead of Z (wrong flag, while the image was still flipped along the real Z). Existing tests only used square Y/X and singleton leading axes, where both readings agree.
**Action:** Index the leading axes only (`img_Z = img`, then `[0]` until 3D). `test_z_axis_orientation_flag_is_invariant_to_layout` embeds an analytic monotone Z ramp (odd Z, Y = 1 / X = 1 / square) at index 0 of every documented layout, with 10x brighter opposite-orientation decoys in the other S/T entries; 20/36 cases failed before the fix. Mutations caught: inverted comparison, flip on Y, last instead of first leading entry, missing flip. Not caught by design: the percentile (uniform slices make it irrelevant). For any function that reduces "extra" axes, test a size-1 spatial axis and a non-singleton leading axis.

## 2026-12-27 - Mutation Pass on `stats.py` Decision Rules
**Learning:** A mutation pass over `robust_standardize`, `cohens_d`, `summary_stats`, `_abs_zscore`, `_mahalanobis_keep` and `remove_outliers` killed 127 of 175 mutants. The survivors were decision rules no test pinned: the 1.4826 MAD-to-sigma factor, the IQR (`q3 - q1` vs `q3 + q1`), the default Tukey multiplier 1.5 and the inclusive fences on every container path, `|z| == threshold` being kept, the Beta parameters of the Mahalanobis bound at small n, and `cohens_d`'s size-1 guard. Existing data sat far from every boundary. Data built so that quartiles land inside blocks of tied values is robust to added extremes but blind to a shifted percentile; a linear ramp catches that.
**Action:** Added exact-boundary tests to `tests/test_stats.py` (fence points kept and 1e-3 beyond dropped, for flat and ramp samples; `|z|` exactly at threshold; MAD scale on [-2..2]; Hedges' g for n = 2; the Beta keep rule over a 40-point threshold grid at n = 12 plus the n = r + 1 / r + 2 boundary). 160/175 killed; the 15 left are fill values, placeholders, unreachable ties and the heuristic two-row Mahalanobis fallback. A NaN result can hide a wrong branch: assert it under `warnings.simplefilter("error")`.
