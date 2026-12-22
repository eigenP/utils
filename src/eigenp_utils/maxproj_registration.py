# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "numpy",
#     "pandas",
#     "scikit-image",
#     "tqdm",
#     "scipy",
# ]
# ///
#@markdown `maxproj_registration.py`
"""Maximum-projection 2D/3D+t drift estimation and subpixel correction.

Design & Invariants
-------------------
- ``estimate_shift_1d_iterative`` and ``estimate_drift`` subtract each max
  projection's minimum and use unwhitened cross-correlation
  (``phase_cross_correlation(..., normalization=None)``) on Tukey-windowed
  ``float32`` projections. Removing the background pedestal prevents zero-pulling
  and spurious Poisson peaks; keeping projections ``float32`` avoids rounding
  sensitivity on noise-free synthetic profiles under whitening.
- ``estimate_drift`` follows array-axis (STCZYX) ordering: default
  ``order='zyx'`` returns ``(dy, dx)`` for 2D or ``(dz, dy, dx)`` for 3D;
  ``order='yx'`` accepts 2D ``(Y, X)`` frames only and returns ``(dy, dx)``.
  The output passes directly into ``apply_subpixel_drift_correction(image, shift)``.
- ``compute_drift_trajectory`` and ``apply_drift_correction`` support:
  - ``reference='pairwise'`` (default): integrates consecutive pairwise steps
    (compatible with stacks whose content evolves substantially over time, e.g.
    Z slices treated as T), accumulating O(T) linear bias on periodic motion.
  - ``reference='median'``: two-stage global registration — Stage 1 computes a
    coarse pairwise trajectory to align large drifts onto a common frame;
    Stage 2 builds a NaN-safe temporal median 1D template (exposed edges are
    masked with NaN, never zero-padded) and refines each frame directly against
    that template for ``n_refine`` passes, bounding drift error to O(1).
  - ``reference=<int>``: Stage-1 coarse initialization followed by direct
    registration of every frame to frame index ``reference``.
  In all modes, ``cum_d*`` is anchored to 0 at ``anchor`` (``0`` for forward/both,
  ``T - 1`` for reverse, or ``int(reference)`` for integer reference), and step
  deltas ``d*`` stay consistent with ``cum_d*``.
- ``max_step=0.2`` is validated (``None`` or finite > 0) and rejected steps
  warn; progress and diagnostics go through the module logger and ``progress=``.
- Subpixel shifting shares ``_shift_frame_subpixel``: exact zero-shift frames
  are copied verbatim without interpolation, and integer dtypes are rounded
  (``np.rint``) and clipped to dtype bounds to prevent truncation bias and
  wrap-around from bicubic overshoot/undershoot.
"""

### Imports
import logging
import warnings
from typing import Literal, Optional, Union

import numpy as np
import pandas as pd
from scipy.ndimage import shift as ndi_shift
from scipy.signal import windows
from skimage.registration import phase_cross_correlation
from tqdm import tqdm

from ._conventions import _is_dataarray, check_zyx_input

logger = logging.getLogger(__name__)

_ZERO_SHIFT_EPS = 1e-6


def zero_shift_multi_dimensional(arr, shifts=0, fill_value=0, out=None):
    """
    Shift the elements of a multi-dimensional NumPy array along each axis by integer amounts,
    filling the vacant positions with ``fill_value``.

    :param arr: A multi-dimensional NumPy array
    :param shifts: A single integer or a list/tuple/ndarray of integers specifying the shift amounts for each axis
    :param fill_value: An optional value to fill the vacant positions after the shift (default is 0)
    :param out: Optional output buffer with shape matching ``arr``. If None, a new array is allocated.
    :return: Shifted NumPy array (``out`` when provided).
    """
    # Ensure shifts is a list of Python ints with length matching arr.ndim
    if isinstance(shifts, (int, np.integer)):
        shifts = [int(shifts)] * arr.ndim
    elif isinstance(shifts, (list, tuple, np.ndarray)):
        if len(shifts) != arr.ndim:
            raise ValueError("Length of shifts must be equal to the number of dimensions in the array.")
        if not all(isinstance(s, (int, np.integer)) for s in shifts):
            raise TypeError("All shift values must be integers.")
        shifts = [int(s) for s in shifts]
    else:
        raise TypeError("Shifts must be a single integer or a list/tuple of integers.")

    if out is None:
        result = np.empty_like(arr)
    else:
        result = out

    # Fast path when no axis moves
    if all(s == 0 for s in shifts):
        if result is not arr:
            np.copyto(result, arr)
        return result

    # If any shift covers the whole axis, no input elements remain inside bounds
    if any(abs(s) >= size for s, size in zip(shifts, arr.shape)):
        result[...] = fill_value
        return result

    # Build source/destination slices for the overlapping interior region
    slices_input = [slice(None)] * arr.ndim
    slices_output = [slice(None)] * arr.ndim
    for axis, s in enumerate(shifts):
        if s > 0:
            slices_input[axis] = slice(None, -s)
            slices_output[axis] = slice(s, None)
        elif s < 0:
            slices_input[axis] = slice(-s, None)
            slices_output[axis] = slice(None, s)

    result[tuple(slices_output)] = arr[tuple(slices_input)]

    # Fill each exposed boundary strip with fill_value
    for axis, s in enumerate(shifts):
        if s == 0:
            continue
        gap_slices = [slice(None)] * arr.ndim
        gap_slices[axis] = slice(None, s) if s > 0 else slice(s, None)
        result[tuple(gap_slices)] = fill_value

    return result


def _remove_baseline(profile):
    """
    Subtract a projection's background level (its minimum).

    A camera offset or background is a constant pedestal in every max projection.
    Multiplied by the (stationary) window it becomes a large feature shared by both
    profiles at zero shift, which pulls the correlation peak towards zero (with phase
    correlation, offset 500 read a shift of +6.7 as 0). The minimum (not the median)
    leaves no negative pedestal on zero-background data. Integers become float32.
    """
    profile = np.asarray(profile)
    if not np.issubdtype(profile.dtype, np.floating):
        profile = profile.astype(np.float32)
    return profile - profile.min()


def _extract_max_projections(video_data: np.ndarray) -> list[np.ndarray]:
    """Extract vectorized 1D max projections for each spatial axis of ``(T, [Z,] Y, X)`` data."""
    num_spatial_dims = video_data.ndim - 1
    projections = []
    for spatial_axis in range(num_spatial_dims):
        reduce_axes = tuple(1 + a for a in range(num_spatial_dims) if a != spatial_axis)
        projections.append(np.max(video_data, axis=reduce_axes).astype(np.float32, copy=False))
    return projections


def _build_tukey_windows(spatial_shape: tuple[int, ...], alpha: float = 0.1) -> tuple[np.ndarray, ...]:
    """Build float32 1D Tukey windows matching each spatial axis length."""
    return tuple(windows.tukey(n, alpha=alpha).astype(np.float32) for n in spatial_shape)


def _check_max_step(max_step):
    """Raise ValueError unless ``max_step`` is None or a finite number > 0."""
    if max_step is None:
        return
    if (
        isinstance(max_step, (bool, np.bool_))
        or not np.isscalar(max_step)
        or not np.isreal(max_step)
        or not np.isfinite(max_step)
        or max_step <= 0
    ):
        raise ValueError(
            f"max_step must be None or a finite number > 0 (a fraction of the axis "
            f"below 1, pixels from 1), got {max_step!r}."
        )


def _resolve_step_limits(
    max_step: Optional[float],
    shape_limit: Optional[tuple],
    num_dims: int,
) -> list[Optional[float]]:
    """Compute per-axis outlier rejection thresholds in pixels (or None when disabled)."""
    _check_max_step(max_step)
    if max_step is None:
        return [None] * num_dims
    if max_step < 1:
        if not shape_limit:
            return [None] * num_dims
        # Floor fractional limits to whole pixels with a 1 px minimum so short axes
        # (e.g. Z < 5) are still corrected.
        return [max(int(np.floor(n * max_step + 1e-9)), 1) for n in shape_limit]
    return [float(max_step)] * num_dims


def _validate_reference(reference: Union[Literal['pairwise', 'median'], int], n_frames: int):
    """Validate ``reference`` and return normalized ``'pairwise'``, ``'median'``, or ``int``."""
    if isinstance(reference, (bool, np.bool_)):
        raise ValueError(f"reference must be 'pairwise', 'median', or a frame index int, got {reference!r}.")
    if isinstance(reference, (int, np.integer)):
        idx = int(reference)
        if n_frames > 0 and not (0 <= idx < n_frames):
            raise ValueError(f"reference frame index {idx} out of range [0, {n_frames - 1}].")
        return idx
    if reference in ('pairwise', 'median'):
        return reference
    raise ValueError(f"reference must be 'pairwise', 'median', or a frame index int, got {reference!r}.")


def _shift_frame_subpixel(frame: np.ndarray, shift_zyx, fill_value: float) -> np.ndarray:
    """Shift a 2D/3D frame using bicubic interpolation with zero-shift fast path and int clamping."""
    if all(abs(float(s)) < _ZERO_SHIFT_EPS for s in shift_zyx):
        return frame.copy()

    if np.issubdtype(frame.dtype, np.integer):
        info = np.iinfo(frame.dtype)
        shifted = ndi_shift(
            frame.astype(np.float32),
            shift=shift_zyx,
            order=3,
            mode='constant',
            cval=float(fill_value),
        )
        # Round instead of truncating (~0.5 DN downward bias) and clamp bicubic ringing
        # to dtype bounds to prevent unsigned wrap-around.
        np.rint(shifted, out=shifted)
        np.clip(shifted, info.min, info.max, out=shifted)
        return shifted.astype(frame.dtype, copy=False)

    return ndi_shift(
        frame,
        shift=shift_zyx,
        order=3,
        mode='constant',
        cval=float(fill_value),
    )


def estimate_drift(frame1, frame2, order: Literal['zyx', 'yx'] = 'zyx'):
    """
    Estimate the correction that registers ``frame2`` onto ``frame1``.

    Each axis is estimated from the frames' max projections onto that axis (with
    baseline removed and a Tukey(alpha=0.1) window applied) using
    :func:`estimate_shift_1d_iterative`. The result is the shift to *apply* to
    ``frame2`` (the negative of its motion relative to ``frame1``), in
    array-axis (STCZYX) order suitable for :func:`apply_subpixel_drift_correction`.

    :param frame1: Reference frame, 2D ``(Y, X)`` or 3D ``(Z, Y, X)``.
    :param frame2: Moving frame to register, same shape as ``frame1``.
    :param order: ``'zyx'`` (default) accepts 2D ``(Y, X)`` or 3D ``(Z, Y, X)``
        and returns ``(dy, dx)`` or ``(dz, dy, dx)``; ``'yx'`` enforces 2D
        ``(Y, X)`` frames and returns ``(dy, dx)``.
    :return: 1D numpy ndarray containing the correction in array-axis order.

    Changed (0.1.0, 2026-12): default flipped to ``order='zyx'``; removed
    deprecated ``order='xy'`` and ``return_ccm``; added explicit ``order='yx'``
    for 2D frames and ``check_zyx_input`` validation for STCZYX DataArrays.
    """
    check_zyx_input(frame1, "estimate_drift")
    check_zyx_input(frame2, "estimate_drift")

    if order not in ('zyx', 'yx'):
        raise ValueError(f"order must be 'zyx' or 'yx', got {order!r}.")

    frame1 = np.asarray(frame1)
    frame2 = np.asarray(frame2)
    if frame1.shape != frame2.shape:
        raise ValueError(f"frame1 and frame2 must have the same shape, got {frame1.shape} and {frame2.shape}.")
    if order == 'yx' and frame1.ndim != 2:
        raise ValueError(f"order='yx' requires 2D (Y, X) frames, got {frame1.ndim}D; use order='zyx'.")
    if frame1.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (Y, X) or 3D (Z, Y, X) frames, got {frame1.ndim}D.")

    # Decoupled 1D windowing: project along orthogonal axes before applying the
    # Tukey window so objects near image boundaries retain full signal along the
    # orthogonal axis.
    correction = []
    for axis in range(frame1.ndim):
        other = tuple(a for a in range(frame1.ndim) if a != axis)
        p1 = np.max(frame1, axis=other)
        p2 = np.max(frame2, axis=other)
        win = windows.tukey(p1.shape[0], alpha=0.1).astype(np.float32)
        correction.append(float(estimate_shift_1d_iterative(p1, p2, win)))
    return np.array(correction)


def estimate_shift_1d_iterative(
    ref_proj,
    moving_proj,
    window=None,
    max_iter: int = 3,
    tol: float = 0.01,
    initial_shift: float = 0.0,
):
    """
    Estimate 1D shift using iterative windowed cross-correlation to eliminate stationary window bias.

    0. Remove each profile's baseline (minimum), so a background offset does not bias the shift.
    1. Start at ``initial_shift`` (default 0.0).
    2. Shift moving signal by current shift (aligning with ref).
    3. Re-estimate residual shift with unwhitened cross-correlation.
    4. Repeat until ``|residual| < tol`` or ``max_iter`` iterations complete.

    ``window=None`` uses no window (all ones).
    """
    ref_proj = _remove_baseline(ref_proj)
    moving_proj = _remove_baseline(moving_proj)
    if window is None:
        window = np.ones_like(ref_proj)

    ref_win = ref_proj * window
    if not np.any(ref_win) or not np.any(moving_proj):
        return 0.0

    current_shift = float(initial_shift)

    for _ in range(max_iter):
        # cval=0 matches the baseline level after _remove_baseline so no artificial
        # step edge is shifted into the profile.
        if abs(current_shift) > 0.001:
            aligned_mov = ndi_shift(moving_proj, current_shift, order=3, mode='constant', cval=0)
        else:
            aligned_mov = moving_proj

        # Plain cross-correlation (normalization=None), not phase correlation: whitening
        # amplifies high-frequency noise in max projections and creates spurious peaks
        # once the constant background pedestal is removed.
        mov_win = aligned_mov * window
        if not np.any(mov_win):
            break
        res, _, _ = phase_cross_correlation(
            ref_win,
            mov_win,
            upsample_factor=100,
            normalization=None,
        )
        step_res = float(res[0])
        current_shift += step_res

        if abs(step_res) < tol:
            break

    return current_shift


def _compute_pairwise_trajectory(
    projections: list,
    mode: Literal['forward', 'reverse', 'both'],
    step_limits: list[Optional[float]],
    wins: tuple,
    axis_names: tuple[str, ...],
    progress: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Stage 1: compute consecutive pairwise drift steps ``d`` and cumulative ``cum_d``."""
    num_dims = len(projections)
    n_frames = projections[0].shape[0]
    cum_d = np.zeros((3, n_frames), dtype=np.float32)
    d = np.zeros((3, n_frames), dtype=np.float32)

    def clamp(val, d_idx, t):
        limit = step_limits[d_idx]
        if limit is not None and abs(val) > limit:
            warnings.warn(
                f"Drift step at time point {t}, axis {axis_names[d_idx]}: {val:.2f} px "
                f"exceeds max_step ({limit:g} px) and was rejected (set to 0); every later "
                f"frame keeps this offset. Raise max_step or pass max_step=None to keep it.",
                UserWarning,
                stacklevel=4,
            )
            return 0.0
        return val

    def align_pair(ref_idx, mov_idx):
        return [
            estimate_shift_1d_iterative(
                projections[d_idx][ref_idx],
                projections[d_idx][mov_idx],
                wins[d_idx],
            )
            for d_idx in range(num_dims)
        ]

    if mode == 'reverse':
        for t in tqdm(range(n_frames - 1, 0, -1), desc='Computing Drift Trajectory (Reverse)',
                      disable=not progress):
            shifts = align_pair(t, t - 1)
            for d_idx in range(num_dims):
                c = clamp(shifts[d_idx], d_idx, t - 1)
                out_idx = d_idx + (3 - num_dims)
                d[out_idx, t - 1] = c
                cum_d[out_idx, t - 1] = cum_d[out_idx, t] + c
    else:
        for t in tqdm(range(1, n_frames), desc=f'Computing Drift Trajectory ({mode})',
                      disable=not progress):
            if mode == 'both':
                shifts_bwd = align_pair(t - 1, t)
                shifts_fwd = align_pair(t, t - 1)
                shifts = [(b - f) / 2 for b, f in zip(shifts_bwd, shifts_fwd)]
            else:
                shifts = align_pair(t - 1, t)
            for d_idx in range(num_dims):
                c = clamp(shifts[d_idx], d_idx, t)
                out_idx = d_idx + (3 - num_dims)
                d[out_idx, t] = c
                cum_d[out_idx, t] = cum_d[out_idx, t - 1] + c

    return d, cum_d


def _build_nan_safe_median_template(base_projs: list[np.ndarray], shifts: np.ndarray) -> np.ndarray:
    """Shift 1D projections using ``cval=np.nan`` and return their column-wise median template."""
    n_frames = len(base_projs)
    length = base_projs[0].shape[0]
    aligned = np.empty((n_frames, length), dtype=np.float32)

    for t in range(n_frames):
        s = float(shifts[t])
        if abs(s) > 0.001:
            aligned[t] = ndi_shift(base_projs[t], s, order=3, mode='constant', cval=np.nan)
        else:
            aligned[t] = base_projs[t]

    # Mask all-NaN columns explicitly so np.nanmedian never emits a RuntimeWarning.
    template = np.zeros(length, dtype=np.float32)
    valid = np.any(np.isfinite(aligned), axis=0)
    if np.any(valid):
        template[valid] = np.nanmedian(aligned[:, valid], axis=0).astype(np.float32)
    return template


def compute_drift_trajectory(
    projections: list,
    mode: Literal['forward', 'reverse', 'both'] = 'forward',
    shape_limit: tuple = None,
    windows: tuple = None,
    max_step: Optional[float] = 0.2,
    progress: bool = True,
    reference: Union[Literal['pairwise', 'median'], int] = 'pairwise',
    n_refine: int = 2,
) -> pd.DataFrame:
    """
    Compute the drift trajectory (cumulative corrections) for a video from its 1D max projections.

    :param projections: List of ``(T, L_d)`` arrays, one per spatial dimension (e.g. ``[proj_y, proj_x]``
        or ``[proj_z, proj_y, proj_x]``).
    :param mode: ``'forward'``, ``'reverse'``, or ``'both'``.
    :param shape_limit: Tuple of axis lengths that fractional ``max_step`` refers to; None disables fractional limits.
    :param windows: Tuple of 1D windows for each projection axis (None uses unweighted projections).
    :param max_step: Largest plausible step between consecutive frames (or divergence from the
        Stage-1 coarse trajectory during global refinement). Values ``< 1`` are fractions of axis length
        (default ``0.2``: ``max(axis // 5, 1)`` px); values ``>= 1`` are in pixels; ``None`` disables.
    :param progress: Show tqdm progress bars.
    :param reference: Reference strategy:
        - ``'pairwise'`` (default): consecutive pairwise registration (Stage 1 only).
        - ``'median'``: two-stage global registration — Stage-1 coarse pairwise init followed by
          ``n_refine`` passes aligning every frame directly to a NaN-safe temporal median template,
          bounding periodic-motion drift error to O(1).
        - ``int``: Stage-1 coarse init followed by direct registration of every frame to frame index
          ``reference``.
    :param n_refine: Number of median-template refinement passes when ``reference='median'`` (>= 1).
    :return: DataFrame with columns ``['Time Point', 'dx', 'dy', 'dz', 'cum_dx', 'cum_dy', 'cum_dz']``
        where ``cum_d*`` are the shifts needed to align each frame to the anchor.
    """
    if mode not in ('forward', 'reverse', 'both'):
        raise ValueError(f"mode must be 'forward', 'reverse', or 'both', got {mode!r}.")
    if isinstance(n_refine, (bool, np.bool_)) or not isinstance(n_refine, (int, np.integer)) or n_refine < 1:
        raise ValueError(f"n_refine must be an integer >= 1, got {n_refine!r}.")

    num_dims = len(projections)
    n_frames = projections[0].shape[0]
    ref = _validate_reference(reference, n_frames)
    axis_names = ('Z', 'Y', 'X')[-num_dims:]
    wins = windows if windows else (None,) * num_dims
    step_limits = _resolve_step_limits(max_step, shape_limit, num_dims)

    # Stage 1: pairwise trajectory (also serves as coarse initialization for global modes)
    d, cum_d = _compute_pairwise_trajectory(
        projections=projections,
        mode=mode,
        step_limits=step_limits,
        wins=wins,
        axis_names=axis_names,
        progress=progress,
    )

    # Stage 2: global reference refinement ('median' or fixed frame index)
    if ref != 'pairwise' and n_frames > 1:
        if ref == 'median':
            anchor = n_frames - 1 if mode == 'reverse' else 0
        else:
            anchor = ref

        # Re-anchor the coarse trajectory so the chosen anchor starts at 0
        cum_d = cum_d - cum_d[:, anchor:anchor + 1]
        base_projs = [
            [_remove_baseline(projections[d_idx][t]) for t in range(n_frames)]
            for d_idx in range(num_dims)
        ]

        if ref == 'median':
            for pass_idx in range(int(n_refine)):
                for d_idx in range(num_dims):
                    out_idx = d_idx + (3 - num_dims)
                    template = _build_nan_safe_median_template(base_projs[d_idx], cum_d[out_idx])
                    new_cum = np.empty(n_frames, dtype=np.float32)
                    limit = step_limits[d_idx]
                    for t in tqdm(
                        range(n_frames),
                        desc=f'Refining ({axis_names[d_idx]}, pass {pass_idx + 1}/{n_refine})',
                        disable=not progress,
                    ):
                        prev = float(cum_d[out_idx, t])
                        est = float(estimate_shift_1d_iterative(
                            template,
                            base_projs[d_idx][t],
                            wins[d_idx],
                            initial_shift=prev,
                        ))
                        if limit is not None and abs(est - prev) > limit:
                            warnings.warn(
                                f"Global refinement shift at time point {t}, axis {axis_names[d_idx]}: "
                                f"delta {est - prev:.2f} px exceeds max_step ({limit:g} px); keeping "
                                f"previous estimate ({prev:.2f} px).",
                                UserWarning,
                                stacklevel=2,
                            )
                            new_cum[t] = prev
                        else:
                            new_cum[t] = est
                    cum_d[out_idx, :] = new_cum - new_cum[anchor]
        else:
            for d_idx in range(num_dims):
                out_idx = d_idx + (3 - num_dims)
                ref_proj = base_projs[d_idx][anchor]
                new_cum = np.empty(n_frames, dtype=np.float32)
                limit = step_limits[d_idx]
                for t in tqdm(
                    range(n_frames),
                    desc=f'Registering to frame {anchor} ({axis_names[d_idx]})',
                    disable=not progress,
                ):
                    if t == anchor:
                        new_cum[t] = 0.0
                        continue
                    prev = float(cum_d[out_idx, t])
                    est = float(estimate_shift_1d_iterative(
                        ref_proj,
                        base_projs[d_idx][t],
                        wins[d_idx],
                        initial_shift=prev,
                    ))
                    if limit is not None and abs(est - prev) > limit:
                        warnings.warn(
                            f"Reference shift at time point {t}, axis {axis_names[d_idx]}: "
                            f"delta {est - prev:.2f} px exceeds max_step ({limit:g} px); keeping "
                            f"previous estimate ({prev:.2f} px).",
                            UserWarning,
                            stacklevel=2,
                        )
                        new_cum[t] = prev
                    else:
                        new_cum[t] = est
                cum_d[out_idx, :] = new_cum

        # Keep step increments consistent with the refined cumulative trajectory
        d.fill(0.0)
        if mode == 'reverse':
            d[:, :-1] = cum_d[:, :-1] - cum_d[:, 1:]
        else:
            d[:, 1:] = cum_d[:, 1:] - cum_d[:, :-1]

    return pd.DataFrame({
        'Time Point': np.arange(n_frames),
        'dx': d[2],
        'dy': d[1],
        'dz': d[0],
        'cum_dx': cum_d[2],
        'cum_dy': cum_d[1],
        'cum_dz': cum_d[0],
    })


def apply_drift_correction(
    video_data,
    reverse_time=False,
    save_drift_table=False,
    csv_filename='drift_table.csv',
    method: Literal['integer', 'subpixel'] = 'integer',
    max_step: Optional[float] = 0.2,
    progress: bool = True,
    reference: Union[Literal['pairwise', 'median'], int] = 'pairwise',
):
    """
    Apply drift correction to video data (2D+t ``(T, Y, X)`` or 3D+t ``(T, Z, Y, X)``).

    :param video_data: A 3D ``(T, Y, X)`` or 4D ``(T, Z, Y, X)`` array (or DataArray).
    :param reverse_time: ``False`` for forward, ``True`` for reverse (anchors at ``T - 1``),
        or ``'both'`` for bidirectional averaging.
    :param save_drift_table: Write the drift table to ``csv_filename`` when True.
    :param csv_filename: Output CSV path when ``save_drift_table=True``.
    :param method: ``'integer'`` (default) for fast integer shifting, or ``'subpixel'``
        for bicubic interpolation (with rounding and dtype-range clamping for integers).
    :param max_step: Largest plausible step between frames; see :func:`compute_drift_trajectory`.
    :param progress: Show tqdm progress bars.
    :param reference: ``'pairwise'`` (default), ``'median'`` (two-stage global median template),
        or an integer frame index. See :func:`compute_drift_trajectory`.
    :return: ``(corrected_data, drift_table)`` tuple.
    """
    if method not in ('integer', 'subpixel'):
        raise ValueError(f"method must be 'integer' or 'subpixel', got {method!r}.")
    _check_max_step(max_step)

    if _is_dataarray(video_data) and video_data.ndim > 4:
        raise TypeError(
            f"apply_drift_correction expects a 3D (T, Y, X) or 4D (T, Z, Y, X) array, "
            f"got a {video_data.ndim}-D DataArray with dims {getattr(video_data, 'dims', None)}. "
            f"Select a single S/C slice first."
        )

    video_arr = np.asarray(video_data)
    ndim = video_arr.ndim
    if ndim == 3:
        logger.info("Input is 3D (T, Y, X). Proceeding with 2D+t max-projection registration.")
        t_shape = video_arr.shape[0]
        spatial_shape = video_arr.shape[1:]
        num_spatial_dims = 2
    elif ndim == 4:
        logger.info("Input is 4D (T, Z, Y, X). Proceeding with 3D+t max-projection registration.")
        t_shape = video_arr.shape[0]
        spatial_shape = video_arr.shape[1:]
        num_spatial_dims = 3
    else:
        raise ValueError(f"Expected 3D (T, Y, X) or 4D (T, Z, Y, X) data, got {ndim}D data.")

    if reverse_time == 'both':
        mode = 'both'
    elif reverse_time:
        mode = 'reverse'
    else:
        mode = 'forward'

    projections = _extract_max_projections(video_arr)
    windows_tuple = _build_tukey_windows(spatial_shape, alpha=0.1)

    drift_table = compute_drift_trajectory(
        projections,
        mode=mode,
        shape_limit=spatial_shape,
        windows=windows_tuple,
        max_step=max_step,
        progress=progress,
        reference=reference,
    )

    corrected_data = np.empty_like(video_arr)
    min_value = video_arr.min()
    cum_dx = drift_table['cum_dx'].to_numpy()
    cum_dy = drift_table['cum_dy'].to_numpy()
    cum_dz = drift_table['cum_dz'].to_numpy()

    for t in tqdm(range(t_shape), desc='Applying Drift Correction', disable=not progress):
        if num_spatial_dims == 2:
            shift_tuple = (float(cum_dy[t]), float(cum_dx[t]))
        else:
            shift_tuple = (float(cum_dz[t]), float(cum_dy[t]), float(cum_dx[t]))

        if method == 'subpixel':
            corrected_data[t] = _shift_frame_subpixel(video_arr[t], shift_tuple, fill_value=float(min_value))
        else:
            int_shift_tuple = tuple(int(round(s)) for s in shift_tuple)
            zero_shift_multi_dimensional(
                video_arr[t],
                shifts=int_shift_tuple,
                fill_value=min_value,
                out=corrected_data[t],
            )

    if save_drift_table:
        drift_table.to_csv(csv_filename, index=False)

    return corrected_data, drift_table


def apply_subpixel_drift_correction(image, shift):
    """
    Apply subpixel drift correction to a 2D ``(Y, X)`` or 3D ``(Z, Y, X)`` image using bicubic interpolation.

    :param image: Input 2D/3D image array (or DataArray).
    :param shift: Correction to apply in pixels, in array-axis order (``(dy, dx)`` for 2D,
        ``(dz, dy, dx)`` for 3D), e.g. the output of :func:`estimate_drift`.
    :return: Shifted image of the same shape and dtype as ``image`` (integer inputs are
        rounded and clipped to dtype bounds; exact zero shifts return a copy).

    Changed (0.1.0, 2026-12): removed deprecated ``drift=`` alias; added
    ``check_zyx_input`` validation and shared integer rounding/clamping.
    """
    check_zyx_input(image, "apply_subpixel_drift_correction")
    img = np.asarray(image)
    return _shift_frame_subpixel(img, shift, fill_value=float(img.min()))
