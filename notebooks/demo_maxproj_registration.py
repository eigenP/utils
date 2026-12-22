# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "scikit-image",
#     "numpy",
#     "matplotlib",
#     "scipy",
#     "pandas",
#     "tqdm",
#     "anywidget",
#     "traitlets",
#     "eigenp-utils @ git+https://github.com/eigenP/utils.git@main ; sys_platform != 'emscripten'",
# ]
# ///
#
# Run online (all notebooks: notebooks/README.md):
#   in the browser (WASM): https://marimo.app/github.com/eigenP/utils/blob/main/notebooks/demo_maxproj_registration.py
#   on a server (molab):   https://molab.marimo.io/github/eigenP/utils/blob/main/notebooks/demo_maxproj_registration.py

import marimo

__generated_with = "0.24.2"
app = marimo.App(auto_download=["html"])


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
async def _(mo):
    mo.md(
        """
        ## Setup
        Installing the package from GitHub...
        """
    )

    import sys

    def in_wasm():
        return sys.platform in ("emscripten", "wasi")

    OWNER, REPO, REF = "eigenP", "utils", "main"
    if in_wasm():
        # micropip installs wheels only, from CORS-enabled hosts: CI publishes
        # the latest main build to the wasm-wheel branch (build-wasm-wheel.yml)
        GIT_URL = f"https://raw.githubusercontent.com/{OWNER}/{REPO}/wasm-wheel/eigenp_utils-0-py3-none-any.whl"
    else:
        GIT_URL = f"git+https://github.com/{OWNER}/{REPO}.git@{REF}"

    def install_local(url):
        import subprocess, sys, shutil

        if shutil.which("uv"):
            try:
                subprocess.check_call([
                    "uv", "pip", "install",
                    "--python", sys.executable,
                    url,
                ])
                return
            except subprocess.CalledProcessError:
                pass  # fall back to pip

        subprocess.check_call([sys.executable, "-m", "pip", "install", url])

    def local_checkout():
        # A source checkout or editable install (code outside site-packages) is a
        # developer's working copy: never replace it with GitHub main. Setting
        # EIGENP_UTILS_NO_INSTALL also skips the install.
        import importlib.util, os
        if os.environ.get("EIGENP_UTILS_NO_INSTALL"):
            return True
        spec = importlib.util.find_spec("eigenp_utils")
        origin = (spec.origin or "") if spec is not None else ""
        return bool(origin) and not any(d in origin for d in ("site-packages", "dist-packages"))

    def install_github():
        if in_wasm():
            import micropip
            # also install imports of dependencies, which marimo cannot detect
            return micropip.install([GIT_URL, "scikit-image", "tifffile"])
        elif local_checkout():
            print("Using the local eigenp_utils checkout; not installing from GitHub.")
        else:
            install_local(GIT_URL)

    res = install_github()
    if res is not None:
        await res

    import eigenp_utils
    print("eigenp_utils imported from:", eigenp_utils.__file__)
    return


@app.cell
def _(mo):
    mo.md("""
    # Registration / Drift Correction Demo

    Demonstrates `estimate_drift` and `apply_drift_correction` on a synthetically drifted stack.
    """)
    return


@app.cell
def _():
    import matplotlib.pyplot as plt
    import numpy as np
    from skimage.io import imread
    from scipy.ndimage import shift
    from eigenp_utils.io import download_file_async
    from eigenp_utils.maxproj_registration import (
        estimate_drift,
        apply_drift_correction
    )
    from eigenp_utils.tnia_plotting_anywidgets import show_zyx_max_slice_interactive

    # skimage.data.cells3d: voxel size (Z, Y, X) = (0.29, 0.26, 0.26) µm
    CELLS3D_PIXEL_SIZES = {'Z': 0.29, 'Y': 0.26, 'X': 0.26, 'unit': 'µm'}

    return (
        CELLS3D_PIXEL_SIZES,
        apply_drift_correction,
        download_file_async,
        estimate_drift,
        imread,
        np,
        plt,
        shift,
        show_zyx_max_slice_interactive,
    )


@app.cell
async def _(download_file_async):
    # GitLab's API endpoint sends CORS headers (its /-/raw/ URL does not), so this
    # also works in the browser; same file as skimage.data.cells3d()
    url_to_fetch = "https://gitlab.com/api/v4/projects/scikit-image%2Fdata/repository/files/cells3d.tif/raw?ref=master"
    cells_path = await download_file_async(url_to_fetch, "./cells3d.tif")
    return (cells_path,)


@app.cell
def _(cells_path, imread, np, shift):
    # Use cells3d
    cells = imread(cells_path)
    # Take a smaller subset of frames/slices to speed up
    # Treat Z as Time for this demo
    original_stack = cells[:20, 1, :, :] # Nuclei channel

    # Introduce synthetic drift
    drifted_stack = np.zeros_like(original_stack)
    true_drifts = []

    rng = np.random.default_rng(0)  # seeded: the same drift on every run
    current_dx, current_dy = 0, 0
    for t in range(original_stack.shape[0]):
        # Random walk drift
        if t > 0:
            current_dx += int(rng.integers(-2, 3))
            current_dy += int(rng.integers(-2, 3))

        drifted_stack[t] = shift(original_stack[t], shift=(current_dy, current_dx), mode='constant')
        true_drifts.append((current_dy, current_dx))
    return cells, drifted_stack, original_stack, true_drifts


@app.cell
def _(CELLS3D_PIXEL_SIZES, cells, show_zyx_max_slice_interactive):
    nuclei = cells[:, 1, :, :]
    membrane = cells[:, 0, :, :]
    show_zyx_max_slice_interactive([nuclei, membrane], colormap=['lime', 'magenta'], pixel_sizes=CELLS3D_PIXEL_SIZES)
    return


@app.cell
def _(CELLS3D_PIXEL_SIZES, drifted_stack, show_zyx_max_slice_interactive):
    # Z is used as time here: draw one frame as thick as one XY pixel
    show_zyx_max_slice_interactive(drifted_stack, pixel_sizes={**CELLS3D_PIXEL_SIZES, 'Z': 0.26})
    return


@app.cell
def _(drifted_stack, estimate_drift, mo, original_stack, true_drifts):
    # One pair of frames: the shift that registers the drifted last frame onto its
    # undrifted original, in array-axis order (dy, dx) -- the default and the order
    # apply_subpixel_drift_correction takes. (Consecutive frames here are different
    # Z planes, so their content differs; the pair below differs only by the drift.)
    _t = drifted_stack.shape[0] - 1
    last_shift = estimate_drift(original_stack[_t], drifted_stack[_t])
    _true = tuple(-v for v in true_drifts[_t])
    mo.md(
        f"`estimate_drift(original[{_t}], drifted[{_t}])` = "
        f"({last_shift[0]:.2f}, {last_shift[1]:.2f}); true correction: {_true}"
    )
    return


@app.cell
def _(apply_drift_correction, drifted_stack):
    corrected_stack, drift_table = apply_drift_correction(drifted_stack, reference="pairwise")
    return corrected_stack, drift_table


@app.cell
def _(drift_table, mo):
    mo.ui.table(drift_table)
    return


@app.cell
def _(CELLS3D_PIXEL_SIZES, corrected_stack, show_zyx_max_slice_interactive):
    # Z is used as time here: draw one frame as thick as one XY pixel
    show_zyx_max_slice_interactive(corrected_stack, pixel_sizes={**CELLS3D_PIXEL_SIZES, 'Z': 0.26})
    return


@app.cell
def _(corrected_stack, drifted_stack, plt):
    # Visualize Max Projections
    fig, axes = plt.subplot_mosaic([["drifted", "corrected"]], figsize=(10, 5))

    axes["drifted"].imshow(drifted_stack.max(axis=0), cmap='inferno')
    axes["drifted"].set_title("Drifted Stack (Max Proj)")
    axes["drifted"].axis('off')

    axes["corrected"].imshow(corrected_stack.max(axis=0), cmap='inferno')
    axes["corrected"].set_title("Corrected Stack (Max Proj)")
    axes["corrected"].axis('off')

    fig.tight_layout()
    fig
    return


@app.cell
def _(mo):
    mo.md("""
    ## Comparing `reference='pairwise'` vs `reference='median'`

    On stacks where morphology stays stable across time (e.g. a real time-lapse),
    consecutive **`pairwise`** registration can accumulate an *O(T)* linear bias on
    periodic motion. Opt-in **`reference='median'`** runs a coarse pairwise pass first
    (so large drifts do not collapse the median template) and then refines every frame
    directly against a NaN-safe temporal median 1D template, bounding error to *O(1)*.

    On stacks where each "time point" is actually a different Z plane (like `cells3d`
    above), morphology changes from frame to frame so pairwise registration is typically
    preferred. Compare both modes below!
    """)
    return


@app.cell
def _(apply_drift_correction, drifted_stack, np, plt, true_drifts):
    # Compare pairwise vs median on the cells3d stack (where content evolves across Z)
    _, _tbl_pw_z = apply_drift_correction(drifted_stack, reference="pairwise", method="subpixel", progress=False)
    _, _tbl_med_z = apply_drift_correction(drifted_stack, reference="median", method="subpixel", progress=False)
    _true_arr = np.asarray(true_drifts, dtype=np.float64)
    _true_corr_y, _true_corr_x = -_true_arr[:, 0], -_true_arr[:, 1]
    _t = np.arange(len(_true_corr_x))

    _err_pw_z = np.hypot(_tbl_pw_z["cum_dy"].to_numpy() - _true_corr_y, _tbl_pw_z["cum_dx"].to_numpy() - _true_corr_x)
    _err_med_z = np.hypot(_tbl_med_z["cum_dy"].to_numpy() - _true_corr_y, _tbl_med_z["cum_dx"].to_numpy() - _true_corr_x)

    fig_cells_cmp, _ax = plt.subplot_mosaic([["err"]], figsize=(8, 3.6))
    _ax["err"].plot(_t, _err_pw_z, marker="o", ms=3.5, label=f"pairwise (max={_err_pw_z.max():.2f} px)")
    _ax["err"].plot(_t, _err_med_z, marker="s", ms=3.5, label=f"median (max={_err_med_z.max():.2f} px)")
    _ax["err"].set_xlabel("Frame (Z plane treated as T)")
    _ax["err"].set_ylabel("Euclidean error (px)")
    _ax["err"].set_title("cells3d stack: evolving content across frames")
    _ax["err"].legend()
    fig_cells_cmp.tight_layout()
    fig_cells_cmp
    return


@app.cell
def _(apply_drift_correction, mo, np, original_stack, plt, shift):
    # Synthetic multi-cycle periodic oscillation on a fixed scene (same 2D image shifted over time)
    _scene = original_stack[original_stack.shape[0] // 2].astype(np.float32)
    _n_cycles, _period, _amp = 5, 10, 3.0
    _n_frames = _n_cycles * _period
    _osc_video = np.zeros((_n_frames, *_scene.shape), dtype=np.float32)
    _gt_corr = np.zeros((_n_frames, 2), dtype=np.float64)
    for _i in range(_n_frames):
        _angle = 2 * np.pi * _i / _period
        _dy = _amp * np.cos(_angle)
        _dx = _amp * np.sin(_angle)
        _osc_video[_i] = shift(_scene, shift=(_dy, _dx), order=3, mode="constant", cval=float(_scene.min()))
        _gt_corr[_i] = (-_dy, -_dx)
    # Anchor ground truth at t=0 to match forward/both registration tables
    _gt_corr -= _gt_corr[0]

    _, _tbl_pw = apply_drift_correction(_osc_video, method="subpixel", reverse_time="both", reference="pairwise", progress=False)
    _, _tbl_med = apply_drift_correction(_osc_video, method="subpixel", reverse_time="both", reference="median", progress=False)

    _t = np.arange(_n_frames)
    _err_pw_x = _tbl_pw["cum_dx"].to_numpy() - _gt_corr[:, 1]
    _err_pw_y = _tbl_pw["cum_dy"].to_numpy() - _gt_corr[:, 0]
    _err_med_x = _tbl_med["cum_dx"].to_numpy() - _gt_corr[:, 1]
    _err_med_y = _tbl_med["cum_dy"].to_numpy() - _gt_corr[:, 0]

    _pw_max_end = float(max(
        np.max(np.abs(_err_pw_x[_period::_period])),
        np.max(np.abs(_err_pw_y[_period::_period])),
    ))
    _med_max_end = float(max(
        np.max(np.abs(_err_med_x[_period::_period])),
        np.max(np.abs(_err_med_y[_period::_period])),
    ))

    fig_osc, _axes = plt.subplot_mosaic([["dx_err", "dy_err"]], figsize=(10, 3.8))
    _axes["dx_err"].plot(_t, _err_pw_x, label="pairwise (both)")
    _axes["dx_err"].plot(_t, _err_med_x, label="median (global)")
    _axes["dx_err"].axhline(0, color="k", lw=0.7, ls="--")
    _axes["dx_err"].set_title("X cumulative error (px)")
    _axes["dx_err"].set_xlabel("Frame")
    _axes["dx_err"].legend()

    _axes["dy_err"].plot(_t, _err_pw_y, label="pairwise (both)")
    _axes["dy_err"].plot(_t, _err_med_y, label="median (global)")
    _axes["dy_err"].axhline(0, color="k", lw=0.7, ls="--")
    _axes["dy_err"].set_title("Y cumulative error (px)")
    _axes["dy_err"].set_xlabel("Frame")
    _axes["dy_err"].legend()

    fig_osc.tight_layout()
    mo.vstack([
        mo.md(
            f"**Periodic motion ({_n_cycles} cycles, A={_amp} px):** "
            f"max cycle-endpoint error — `pairwise`: **{_pw_max_end:.3f} px**, "
            f"`median`: **{_med_max_end:.3f} px**."
        ),
        fig_osc,
    ])
    return


if __name__ == "__main__":
    app.run()
