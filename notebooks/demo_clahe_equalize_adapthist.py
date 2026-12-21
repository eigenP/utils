# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "matplotlib",
#     "numpy",
#     "scikit-image",
#     "anywidget",
#     "traitlets",
#     "eigenp-utils @ git+https://github.com/eigenP/utils.git@main ; sys_platform != 'emscripten'",
# ]
# ///
#
# Run online (all notebooks: notebooks/README.md):
#   in the browser (WASM): https://marimo.app/github.com/eigenP/utils/blob/main/notebooks/demo_clahe_equalize_adapthist.py
#   on a server (molab):   https://molab.marimo.io/github/eigenP/utils/blob/main/notebooks/demo_clahe_equalize_adapthist.py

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
    # CLAHE Demo

    Demonstrating `clahe_u8` from `eigenp_utils.clahe_equalize_adapthist`:
    fast N-D 8-bit CLAHE for segmentation preprocessing (uint8 output), on a
    2D slice and on the whole 3D stack. It replaces the deprecated
    `_my_clahe_`; the reference below is scikit-image's
    `skimage.exposure.equalize_adapthist`, the algorithm `_my_clahe_` was
    adapted from (same `clip_limit` scale; float output in [0, 1]).
    """)
    return


@app.cell
def _():
    import importlib.util
    import time

    import matplotlib.pyplot as plt
    import numpy as np
    from skimage.io import imread
    from eigenp_utils.io import download_file_async
    from skimage.exposure import equalize_adapthist
    from eigenp_utils.clahe_equalize_adapthist import clahe_u8
    from eigenp_utils.tnia_plotting_anywidgets import show_zyx_max_slice_interactive

    # skimage.data.cells3d: voxel size (Z, Y, X) = (0.29, 0.26, 0.26) µm
    CELLS3D_PIXEL_SIZES = {'Z': 0.29, 'Y': 0.26, 'X': 0.26, 'unit': 'µm'}

    return (
        CELLS3D_PIXEL_SIZES,
        clahe_u8,
        download_file_async,
        equalize_adapthist,
        imread,
        importlib,
        np,
        plt,
        show_zyx_max_slice_interactive,
        time,
    )


@app.cell
async def _(download_file_async):
    # GitLab's API endpoint sends CORS headers (its /-/raw/ URL does not), so this
    # also works in the browser; same file as skimage.data.cells3d()
    url_to_fetch = "https://gitlab.com/api/v4/projects/scikit-image%2Fdata/repository/files/cells3d.tif/raw?ref=master"
    cells_path = await download_file_async(url_to_fetch, "./cells3d.tif")
    return (cells_path,)


@app.cell
def _(cells_path, imread):
    # cells3d shape: (Z, C, Y, X). C=0 membrane, C=1 nuclei.
    cells = imread(cells_path)
    # Pick a middle slice of the membrane channel
    membrane_slice = cells[30, 0, :, :]
    return cells, membrane_slice


@app.cell
def _(CELLS3D_PIXEL_SIZES, cells, show_zyx_max_slice_interactive):
    nuclei = cells[:, 1, :, :]
    membrane = cells[:, 0, :, :]
    show_zyx_max_slice_interactive([nuclei, membrane], colormap=['lime', 'magenta'], pixel_sizes=CELLS3D_PIXEL_SIZES)
    return


@app.cell
def _(mo):
    clip_slider = mo.ui.slider(start=0.0, stop=0.1, step=0.005, value=0.01, label="Clip Limit")
    kernel_size_slider = mo.ui.slider(start=8, stop=128, step=8, value=32, label="Kernel Size")

    mo.vstack([clip_slider, kernel_size_slider])
    return clip_slider, kernel_size_slider


@app.cell
def _(clahe_u8, clip_slider, kernel_size_slider, membrane_slice):
    # uint16 slice -> uint8 between the 0.1 / 99.9 percentiles, then CLAHE
    clahe_img = clahe_u8(
        membrane_slice,
        clip_limit=clip_slider.value,
        kernel_size=kernel_size_slider.value,
    )
    return (clahe_img,)


@app.cell
def _(clahe_img, membrane_slice, plt):
    fig, axes = plt.subplot_mosaic([["original", "clahe"]], figsize=(10, 5))
    axes["original"].imshow(membrane_slice, cmap='gray')
    axes["original"].set_title("Original")
    axes["original"].axis('off')

    axes["clahe"].imshow(clahe_img, cmap='gray')
    axes["clahe"].set_title("CLAHE")
    axes["clahe"].axis('off')
    fig.tight_layout()
    fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Fast 3D CLAHE with `clahe_u8`

    `clahe_u8` returns uint8 and is meant for segmentation preprocessing,
    not quantitative intensities. Non-uint8 input (here the raw uint16 stack)
    is mapped to 8 bits between the 0.1 and 99.9 percentiles, so a few hot or
    dead pixels do not set the range (this is why it looks brighter than
    `equalize_adapthist`, which maps the stack's min/max). Contextual regions are 3D, so contrast
    varies smoothly along Z too, without slice-to-slice banding (XZ views).
    The sliders above set the clip limit and the Y/X tile size; the Z tile is
    1/8 of the stack.

    With `numba` installed it runs fused, multithreaded loops (the first call
    in a fresh environment compiles for a few seconds); otherwise, e.g. in
    the browser, it falls back to an identical NumPy implementation.
    """)
    return


@app.cell
def _(
    cells,
    clahe_u8,
    clip_slider,
    equalize_adapthist,
    importlib,
    kernel_size_slider,
    time,
):
    membrane_stack = cells[:, 0, :, :]
    kernel_3d = (max(membrane_stack.shape[0] // 8, 1),) + (kernel_size_slider.value,) * 2
    clahe_backend = "numba" if importlib.util.find_spec("numba") else "numpy"
    # warm-up: excludes numba's one-off compilation / cache load from the timing
    clahe_u8(membrane_stack[:2, :16, :16])

    # scikit-image's CLAHE (what the deprecated _my_clahe_ wrapped): timing reference
    _t0 = time.perf_counter()
    volume_ref = equalize_adapthist(membrane_stack, clip_limit=clip_slider.value, kernel_size=kernel_3d)
    t_ref = time.perf_counter() - _t0

    _t0 = time.perf_counter()
    volume_fast = clahe_u8(membrane_stack, clip_limit=clip_slider.value, kernel_size=kernel_3d)
    t_fast = time.perf_counter() - _t0
    return clahe_backend, kernel_3d, membrane_stack, t_fast, t_ref, volume_fast, volume_ref


@app.cell
def _(clahe_backend, kernel_3d, membrane_stack, mo, t_fast, t_ref):
    mo.md(f"""
    3D CLAHE of the {membrane_stack.shape} membrane stack, tiles {kernel_3d}:
    scikit-image `equalize_adapthist` **{t_ref * 1e3:.0f} ms**, `clahe_u8` ({clahe_backend} backend)
    **{t_fast * 1e3:.0f} ms** (**{t_ref / t_fast:.0f}x** faster).
    """)
    return


@app.cell
def _(CELLS3D_PIXEL_SIZES, clip_slider, membrane_stack, np, plt, volume_fast, volume_ref):
    z_show = membrane_stack.shape[0] // 2
    y_show = membrane_stack.shape[1] // 2
    # cells3d's Z step / XY pixel size: 0.29 / 0.26 = 1.12
    z_aspect = CELLS3D_PIXEL_SIZES['Z'] / CELLS3D_PIXEL_SIZES['X']
    panels = [
        ("Original", membrane_stack),
        ("skimage equalize_adapthist", volume_ref),
        ("clahe_u8", volume_fast),
    ]
    fig_3d, axes_3d = plt.subplot_mosaic(
        [
            [f"{name}_xy" for name, _ in panels],
            [f"{name}_xz" for name, _ in panels],
        ],
        figsize=(12, 6),
        height_ratios=[membrane_stack.shape[1], z_aspect * membrane_stack.shape[0]],
    )
    for name, vol in panels:
        axes_3d[f"{name}_xy"].imshow(vol[z_show], cmap="gray")
        axes_3d[f"{name}_xy"].set_title(f"{name}: XY, z={z_show}")
        # physical aspect: one Z step is z_aspect XY pixels tall
        axes_3d[f"{name}_xz"].imshow(
            np.asarray(vol[:, y_show, :], dtype=np.float32), cmap="gray", aspect=z_aspect
        )
        axes_3d[f"{name}_xz"].set_title(f"XZ, y={y_show}")
    for ax in axes_3d.values():
        ax.axis("off")
    fig_3d.suptitle(f"3D CLAHE, clip_limit={clip_slider.value:.3f}")
    fig_3d.tight_layout()
    fig_3d
    return


if __name__ == "__main__":
    app.run()
