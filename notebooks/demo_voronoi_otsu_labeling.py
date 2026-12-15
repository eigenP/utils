# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "scikit-image",
#     "matplotlib",
#     "tifffile",
#     "eigenp-utils @ git+https://github.com/eigenP/utils.git@main ; sys_platform != 'emscripten'",
# ]
# ///

import marimo

__generated_with = "0.24.2"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Anisotropic 3D `voronoi_otsu_labeling` Demo

    Interactive baseline nuclear / blob segmentation for 2D and 3D `(Z, Y, X)` microscopy stacks:

    - **Physical-space calibration**: pass `pixel_sizes` in µm (or any length unit, auto-converted) so blurs, DoG scales, EDT shape fields, and seed suppression distance (`min_distance`) operate consistently across anisotropic Z/XY axes.
    - **Seed detection (`seed_method`)**: `'dog'` (Difference of Gaussians, default — resists bright neighbors swallowing dimmer touching nuclei), `'gaussian'`, or `'edt'`.
    - **Connected-component splitting (`split_method`)**: `'hybrid'` (default 50/50 normalized anisotropic EDT + normalized intensity watershed), `'voronoi'`, `'edt'`, or `'intensity'`.
    - **Thresholds & unseeded objects**: `'otsu'`, `'multiotsu'` (bright-outlier resilient), `'li'`, `'triangle'`, numeric, or callable; `keep_unseeded=True` (default) retains single-peakless foreground components rather than silently dropping them.
    - **Execution backend**: `backend='auto'` uses parallel Numba kernels when `eigenp-utils[fast]` is installed and falls back transparently to NumPy/SciPy (including in WASM / Pyodide).
    """)
    return


@app.cell(hide_code=True)
async def _():
    import importlib.util
    import os
    import shutil
    import subprocess
    import sys

    def in_wasm() -> bool:
        return sys.platform in ("emscripten", "wasi")

    OWNER, REPO, REF = "eigenP", "utils", "main"
    if in_wasm():
        GIT_URL = f"https://raw.githubusercontent.com/{OWNER}/{REPO}/wasm-wheel/eigenp_utils-0-py3-none-any.whl"
    else:
        GIT_URL = f"git+https://github.com/{OWNER}/{REPO}.git@{REF}"

    def install_local(url):
        if shutil.which("uv"):
            try:
                subprocess.check_call([
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    sys.executable,
                    url,
                ])
                return
            except subprocess.CalledProcessError:
                pass
        subprocess.check_call([sys.executable, "-m", "pip", "install", url])

    def local_checkout() -> bool:
        import importlib.util
        import os

        if os.environ.get("EIGENP_UTILS_NO_INSTALL"):
            return True
        spec = importlib.util.find_spec("eigenp_utils")
        origin = (spec.origin or "") if spec is not None else ""
        return bool(origin) and not any(d in origin for d in ("site-packages", "dist-packages"))

    def install_github():
        if in_wasm():
            import micropip

            return micropip.install([GIT_URL, "scikit-image", "tifffile"])
        elif local_checkout():
            return None
        else:
            install_local(GIT_URL)
            return None

    _res = install_github()
    if _res is not None:
        await _res

    wasm_ready = True
    return in_wasm, install_github, local_checkout, wasm_ready


@app.cell(hide_code=True)
def _(wasm_ready):
    from pathlib import Path
    import tempfile
    import time

    import matplotlib.pyplot as plt
    import numpy as np

    from eigenp_utils.image_and_labels_utils import label_outlines, voronoi_otsu_labeling
    from eigenp_utils.plotting_utils import label_rgba
    from eigenp_utils.tnia_plotting_anywidgets import show_zyx_max_slice_interactive

    def voxels_to_um(counts, pixel_sizes):
        """Convert voxel slab half-thicknesses (Z, Y, X) to physical µm for viewers."""
        pz, py, px = float(pixel_sizes["Z"]), float(pixel_sizes["Y"]), float(pixel_sizes["X"])
        return tuple(None if c is None else float(c) * s for c, s in zip(counts, (pz, py, px)))

    return (
        Path,
        label_outlines,
        label_rgba,
        np,
        plt,
        show_zyx_max_slice_interactive,
        tempfile,
        time,
        voronoi_otsu_labeling,
        voxels_to_um,
    )


@app.cell
async def _(Path, np, tempfile):
    PIXEL_SIZES = {"Z": 0.29, "Y": 0.26, "X": 0.26, "unit": "µm"}
    source_note = "skimage.data.cells3d (nuclei channel)"
    try:
        import skimage.data as _skdata

        nuclei_vol = np.asarray(_skdata.cells3d()[:, 1, :, :])
    except Exception:
        try:
            import tifffile as _tif
            from eigenp_utils.io import download_file_async

            _url = (
                "https://gitlab.com/api/v4/projects/scikit-image%2Fdata/"
                "repository/files/cells3d.tif/raw?ref=master"
            )
            _dest = Path(tempfile.gettempdir()) / "cells3d.tif"
            _path = await download_file_async(_url, _dest)
            nuclei_vol = np.asarray(_tif.imread(_path)[:, 1, :, :])
            source_note = "cells3d.tif downloaded via GitLab CORS API (nuclei channel)"
        except Exception:
            # Offline fallback synthetic 3D nuclear volume at cells3d voxel scale
            _rng = np.random.default_rng(7)
            _shape = (44, 128, 128)
            _vol = np.zeros(_shape, dtype=np.float32)
            _zz, _yy, _xx = np.ogrid[:_shape[0], :_shape[1], :_shape[2]]
            _centers = [
                (14, 42, 40, 2.6, 1.0),
                (16, 44, 58, 1.8, 0.7),
                (22, 78, 56, 2.8, 0.95),
                (24, 92, 68, 2.0, 0.85),
                (28, 52, 92, 2.5, 1.0),
                (18, 86, 98, 2.2, 0.8),
            ]
            for _cz, _cy, _cx, _r_um, _amp in _centers:
                _d2 = (
                    ((_zz - _cz) * PIXEL_SIZES["Z"]) ** 2
                    + ((_yy - _cy) * PIXEL_SIZES["Y"]) ** 2
                    + ((_xx - _cx) * PIXEL_SIZES["X"]) ** 2
                ) / (_r_um * _r_um)
                _vol = np.maximum(_vol, _amp * np.clip(1.0 - _d2, 0.0, 1.0))
            _vol += _rng.normal(0.05, 0.02, size=_shape).clip(min=0.0).astype(np.float32)
            nuclei_vol = np.clip(_vol * 24000.0, 0.0, 65535.0).astype(np.uint16)
            source_note = "offline synthetic 3D nuclear phantom (0.29 x 0.26 x 0.26 µm)"

    return PIXEL_SIZES, nuclei_vol, source_note


@app.cell(hide_code=True)
def _(mo, nuclei_vol, source_note):
    spot_slider = mo.ui.slider(
        0.4, 3.6, step=0.2, value=1.8, label="spot_sigma (µm)"
    )
    outline_slider = mo.ui.slider(
        0.2, 2.0, step=0.1, value=0.5, label="outline_sigma (µm)"
    )
    seed_dd = mo.ui.dropdown(
        ["dog", "gaussian", "edt"], value="dog", label="seed_method"
    )
    split_dd = mo.ui.dropdown(
        ["hybrid", "voronoi", "edt", "intensity"], value="hybrid", label="split_method"
    )
    thresh_dd = mo.ui.dropdown(
        ["otsu", "multiotsu", "li", "triangle"], value="otsu", label="threshold"
    )
    keep_cb = mo.ui.checkbox(value=True, label="keep_unseeded")
    outlines_cb = mo.ui.checkbox(value=True, label="Overlay outlines instead of filled labels")

    mo.vstack([
        mo.md(f"## 1. Interactive 3D Explorer\n\nDataset: `{source_note}` — shape `{nuclei_vol.shape}` (`uint16`)."),
        mo.hstack([spot_slider, outline_slider], gap=2),
        mo.hstack([seed_dd, split_dd, thresh_dd, keep_cb, outlines_cb], gap=1.5),
    ])
    return (
        keep_cb,
        outline_slider,
        outlines_cb,
        seed_dd,
        split_dd,
        spot_slider,
        thresh_dd,
    )


@app.cell
def _(
    PIXEL_SIZES,
    keep_cb,
    label_outlines,
    mo,
    np,
    nuclei_vol,
    outline_slider,
    outlines_cb,
    seed_dd,
    show_zyx_max_slice_interactive,
    split_dd,
    spot_slider,
    thresh_dd,
    time,
    voronoi_otsu_labeling,
    voxels_to_um,
):
    _t0 = time.perf_counter()
    labels_live = voronoi_otsu_labeling(
        nuclei_vol,
        spot_sigma=spot_slider.value,
        outline_sigma=outline_slider.value,
        pixel_sizes=PIXEL_SIZES,
        threshold=thresh_dd.value,
        seed_method=seed_dd.value,
        split_method=split_dd.value,
        keep_unseeded=keep_cb.value,
    )
    _elapsed_ms = (time.perf_counter() - _t0) * 1e3
    _n_labels = int(labels_live.max())
    _fg_frac = 100.0 * float(np.count_nonzero(labels_live)) / float(labels_live.size)
    _overlay = label_outlines(labels_live) if outlines_cb.value else labels_live

    _viewer = show_zyx_max_slice_interactive(
        [nuclei_vol, _overlay],
        colormap=["lime", "labels_cmap"],
        slabs_thickness=voxels_to_um(
            (max(1, nuclei_vol.shape[0] // 8 - 1), max(1, nuclei_vol.shape[1] // 16 - 1), None),
            PIXEL_SIZES,
        ),
        show_crosshair=True,
        sync_on_hover=True,
        pixel_sizes=PIXEL_SIZES,
        channel_labels=["Nuclei", "Outlines" if outlines_cb.value else "Labels"],
        figsize_scale=0.75,
    )
    mo.vstack([
        mo.md(
            f"**Segmented objects**: `{_n_labels}` | "
            f"**Foreground voxels**: `{_fg_frac:.1f}%` | "
            f"**Elapsed**: `{_elapsed_ms:.1f} ms`"
        ),
        mo.ui.anywidget(_viewer),
    ])
    return (labels_live,)


@app.cell
def _(label_rgba, mo, np, plt, voronoi_otsu_labeling):
    # Anisotropy test: Z step = 2.0 um vs XY = 0.325 um (6.15x anisotropy)
    _ps_aniso = {"Z": 2.0, "Y": 0.325, "X": 0.325, "unit": "µm"}
    _shape = (24, 96, 96)
    _zz, _yy, _xx = np.ogrid[:_shape[0], :_shape[1], :_shape[2]]
    _z_um = _zz * _ps_aniso["Z"]
    _y_um = _yy * _ps_aniso["Y"]
    _x_um = _xx * _ps_aniso["X"]
    _spheres_um = [
        (14.0, 12.0, 15.0, 5.2, 1.0),
        (28.0, 14.0, 16.0, 5.0, 0.9),
        (22.0, 21.0, 21.0, 4.8, 0.85),
    ]
    _rng = np.random.default_rng(19)
    _vol = np.zeros(_shape, dtype=np.float32)
    for _cz, _cy, _cx, _r, _amp in _spheres_um:
        _d2 = ((_z_um - _cz) ** 2 + (_y_um - _cy) ** 2 + (_x_um - _cx) ** 2) / (_r ** 2)
        _vol = np.maximum(_vol, _amp * np.clip(1.0 - _d2, 0.0, 1.0))
    _vol += _rng.normal(0.05, 0.03, size=_shape).clip(min=0.0).astype(np.float32)

    _lbl_px = voronoi_otsu_labeling(_vol, spot_sigma=1.5 / 0.325, outline_sigma=0.6 / 0.325)
    _lbl_um = voronoi_otsu_labeling(_vol, spot_sigma=1.5, outline_sigma=0.6, pixel_sizes=_ps_aniso)

    _aspect_xz = _ps_aniso["Z"] / _ps_aniso["X"]
    _xc = 48
    _zc = 7
    fig_aniso, ax_aniso = plt.subplot_mosaic(
        [["raw_xz", "px_xz", "um_xz"], ["raw_xy", "px_xy", "um_xy"]],
        figsize=(11, 5.8),
    )
    ax_aniso["raw_xz"].imshow(_vol[:, :, _xc], cmap="gray", aspect=_aspect_xz)
    ax_aniso["raw_xz"].set_title("Input XZ (physical aspect)")
    ax_aniso["px_xz"].imshow(label_rgba(_lbl_px[:, :, _xc], background="black"), aspect=_aspect_xz, interpolation="nearest")
    ax_aniso["px_xz"].set_title(f"No pixel_sizes (count={int(_lbl_px.max())})")
    ax_aniso["um_xz"].imshow(label_rgba(_lbl_um[:, :, _xc], background="black"), aspect=_aspect_xz, interpolation="nearest")
    ax_aniso["um_xz"].set_title(f"With pixel_sizes (count={int(_lbl_um.max())})")

    ax_aniso["raw_xy"].imshow(_vol[_zc], cmap="gray")
    ax_aniso["raw_xy"].set_title("Input XY slice")
    ax_aniso["px_xy"].imshow(label_rgba(_lbl_px[_zc], background="black"), interpolation="nearest")
    ax_aniso["px_xy"].set_title("No pixel_sizes XY")
    ax_aniso["um_xy"].imshow(label_rgba(_lbl_um[_zc], background="black"), interpolation="nearest")
    ax_aniso["um_xy"].set_title("With pixel_sizes XY")
    for _ax in ax_aniso.values():
        _ax.axis("off")
    fig_aniso.tight_layout()

    mo.vstack([
        mo.md(
            "## 2. Anisotropic Z Calibration Check\n\n"
            f"Three ground-truth nuclei (`Z = 2.0 µm`, `XY = 0.325 µm`, 6.15× Z anisotropy): "
            f"uncalibrated run finds **`{int(_lbl_px.max())}`** labels because applying the XY pixel sigma across Z "
            f"over-blurs along Z and merges Z-stacked nuclei, while passing `pixel_sizes` recovers **`{int(_lbl_um.max())}`** objects."
        ),
        fig_aniso,
    ])
    return


@app.cell
def _(label_rgba, mo, np, plt, voronoi_otsu_labeling):
    def _pair_miou(got, truth):
        _ious = []
        for _tid in range(1, int(truth.max()) + 1):
            _tmask = truth == _tid
            _pids, _cnts = np.unique(got[_tmask], return_counts=True)
            _valid = _pids > 0
            if not np.any(_valid):
                _ious.append(0.0)
                continue
            _best = int(_pids[_valid][np.argmax(_cnts[_valid])])
            _pmask = got == _best
            _ious.append(np.count_nonzero(_tmask & _pmask) / np.count_nonzero(_tmask | _pmask))
        return float(np.mean(_ious))

    # Case A: Unequal touching blobs (R=8 vs R=3.5) comparing split_method
    _yy, _xx = np.ogrid[:64, :72]
    _d1 = np.sqrt((_yy - 32) ** 2 + (_xx - 24) ** 2)
    _d2 = np.sqrt((_yy - 32) ** 2 + (_xx - 36) ** 2)
    _img_unequal = np.maximum(
        np.clip(1.0 - (_d1 / 8.5) ** 2, 0.0, 1.0),
        np.clip(1.0 - (_d2 / 4.0) ** 2, 0.0, 1.0),
    ).astype(np.float32)
    _truth_u = np.zeros((64, 72), dtype=np.int32)
    _in1, _in2 = _d1 <= 8.5, _d2 <= 4.0
    _truth_u[_in1 & (~_in2 | (_d1 / 8.5 <= _d2 / 4.0))] = 1
    _truth_u[_in2 & (~_in1 | (_d2 / 4.0 < _d1 / 8.5))] = 2

    _lbl_hyb = voronoi_otsu_labeling(_img_unequal, spot_sigma=2.0, outline_sigma=0.8, threshold=0.15, split_method="hybrid")
    _lbl_vor = voronoi_otsu_labeling(_img_unequal, spot_sigma=2.0, outline_sigma=0.8, threshold=0.15, split_method="voronoi")

    # Case B: Bright (1.0) + dim (0.55) touching pair comparing seed_method
    _db1 = np.sqrt((_yy - 32) ** 2 + (_xx - 26) ** 2)
    _db2 = np.sqrt((_yy - 32) ** 2 + (_xx - 35) ** 2)
    _img_bd = np.maximum(
        1.0 * np.clip(1.0 - (_db1 / 6.0) ** 2, 0.0, 1.0),
        0.55 * np.clip(1.0 - (_db2 / 4.5) ** 2, 0.0, 1.0),
    ).astype(np.float32)
    _lbl_dog = voronoi_otsu_labeling(_img_bd, spot_sigma=2.5, outline_sigma=0.7, threshold="li", seed_method="dog")
    _lbl_gau = voronoi_otsu_labeling(_img_bd, spot_sigma=2.5, outline_sigma=0.7, threshold="li", seed_method="gaussian")

    # Case C: Bright outlier artifact (6x) alongside normal nuclei (1.0) comparing threshold
    _img_out = np.zeros((64, 72), dtype=np.float32)
    for _cy, _cx, _amp in [(24, 18, 1.0), (44, 24, 1.0), (32, 54, 6.0)]:
        _do = np.sqrt((_yy - _cy) ** 2 + (_xx - _cx) ** 2)
        _img_out = np.maximum(_img_out, _amp * np.clip(1.0 - (_do / 5.5) ** 2, 0.0, 1.0))
    _lbl_otsu = voronoi_otsu_labeling(_img_out, spot_sigma=1.5, outline_sigma=0.6, threshold="otsu")
    _lbl_multi = voronoi_otsu_labeling(_img_out, spot_sigma=1.5, outline_sigma=0.6, threshold="multiotsu")

    # Case D: Unseeded small neighbor suppressed by min_distance=16
    _img_un = np.maximum(
        1.0 * np.clip(1.0 - (np.sqrt((_yy - 32) ** 2 + (_xx - 26) ** 2) / 4.5) ** 2, 0.0, 1.0),
        0.75 * np.clip(1.0 - (np.sqrt((_yy - 32) ** 2 + (_xx - 39) ** 2) / 4.5) ** 2, 0.0, 1.0),
    ).astype(np.float32)
    _lbl_keep = voronoi_otsu_labeling(_img_un, spot_sigma=1.0, outline_sigma=0.5, min_distance=16, threshold=0.25, keep_unseeded=True)
    _lbl_drop = voronoi_otsu_labeling(_img_un, spot_sigma=1.0, outline_sigma=0.5, min_distance=16, threshold=0.25, keep_unseeded=False)

    fig_gal, ax_gal = plt.subplot_mosaic(
        [
            ["u_truth", "u_hyb", "u_vor", "bd_dog", "bd_gau"],
            ["out_in", "out_otsu", "out_multi", "un_keep", "un_drop"],
        ],
        figsize=(13, 5.2),
    )
    _panels = [
        ("u_truth", label_rgba(_truth_u, "black"), "Truth (R=8.5 vs 4)"),
        ("u_hyb", label_rgba(_lbl_hyb, "black"), f"hybrid (mIoU={_pair_miou(_lbl_hyb, _truth_u):.2f})"),
        ("u_vor", label_rgba(_lbl_vor, "black"), f"voronoi (mIoU={_pair_miou(_lbl_vor, _truth_u):.2f})"),
        ("bd_dog", label_rgba(_lbl_dog, "black"), f"dog seeds (n={int(_lbl_dog.max())})"),
        ("bd_gau", label_rgba(_lbl_gau, "black"), f"gaussian seeds (n={int(_lbl_gau.max())})"),
        ("out_in", _img_out, "Outlier scene (6x vs 1x)"),
        ("out_otsu", label_rgba(_lbl_otsu, "black"), f"otsu (n={int(_lbl_otsu.max())})"),
        ("out_multi", label_rgba(_lbl_multi, "black"), f"multiotsu (n={int(_lbl_multi.max())})"),
        ("un_keep", label_rgba(_lbl_keep, "black"), f"keep_unseeded=True (n={int(_lbl_keep.max())})"),
        ("un_drop", label_rgba(_lbl_drop, "black"), f"keep_unseeded=False (n={int(_lbl_drop.max())})"),
    ]
    for _k, _im, _t in _panels:
        ax_gal[_k].imshow(_im, cmap="magma" if _im.ndim == 2 else None, interpolation="nearest")
        ax_gal[_k].set_title(_t, fontsize=9)
        ax_gal[_k].axis("off")
    fig_gal.tight_layout()

    mo.vstack([
        mo.md(
            "## 3. Synthetic Behavior Comparison Gallery\n\n"
            f"- **Unequal radii**: `hybrid` achieves **`mIoU = {_pair_miou(_lbl_hyb, _truth_u):.2f}`** "
            f"vs equal-distance `voronoi` **`mIoU = {_pair_miou(_lbl_vor, _truth_u):.2f}`**.\n"
            f"- **Bright/dim touching pair**: `dog` detects **`{int(_lbl_dog.max())}`** objects vs "
            f"`gaussian` **`{int(_lbl_gau.max())}`**.\n"
            f"- **Outlier resilience**: `otsu` detects **`{int(_lbl_otsu.max())}`** objects vs "
            f"`multiotsu` **`{int(_lbl_multi.max())}`**.\n"
            f"- **Unseeded foreground**: `keep_unseeded=True` retains **`{int(_lbl_keep.max())}`** labels vs "
            f"`False` **`{int(_lbl_drop.max())}`**."
        ),
        fig_gal,
    ])
    return


@app.cell
def _(PIXEL_SIZES, mo, np, nuclei_vol, plt, time, voronoi_otsu_labeling):
    import importlib.util as _ilu

    _has_numba = _ilu.find_spec("numba") is not None

    def _median_ms(fn, repeats=3):
        _ = fn()
        _times = []
        for _ in range(repeats):
            _t0 = time.perf_counter()
            _res = fn()
            _times.append((time.perf_counter() - _t0) * 1e3)
        return float(np.median(_times)), _res

    _ms_scipy, _lbl_scipy = _median_ms(
        lambda: voronoi_otsu_labeling(
            nuclei_vol, spot_sigma=1.8, outline_sigma=0.5, pixel_sizes=PIXEL_SIZES, backend="scipy"
        )
    )
    _rows = [("scipy (NumPy/SciPy)", _ms_scipy, int(_lbl_scipy.max()), 1.0)]
    if _has_numba:
        _ms_numba, _lbl_numba = _median_ms(
            lambda: voronoi_otsu_labeling(
                nuclei_vol, spot_sigma=1.8, outline_sigma=0.5, pixel_sizes=PIXEL_SIZES, backend="numba"
            )
        )
        _agree = 100.0 * float(np.mean(_lbl_scipy == _lbl_numba))
        _rows.append(("numba (fast)", _ms_numba, int(_lbl_numba.max()), _ms_scipy / _ms_numba))
    else:
        _agree = 100.0

    fig_bm, ax_bm = plt.subplots(figsize=(5.5, 2.8))
    _names = [r[0] for r in _rows]
    _vals = [r[1] for r in _rows]
    ax_bm.barh(_names, _vals, color=["#4c78a8", "#f58518"][: len(_rows)])
    ax_bm.set_xlabel("Median runtime (ms)")
    ax_bm.set_title(f"3D stack {nuclei_vol.shape} backend benchmark")
    fig_bm.tight_layout()

    _tbl_lines = "\n".join(
        f"| {r[0]} | {r[1]:.1f} ms | {r[2]} | {r[3]:.2f}x |" for r in _rows
    )
    _extra = (
        f"Voxel agreement between `scipy` and `numba`: **`{_agree:.3f}%`**."
        if _has_numba
        else "`numba` is not available in this environment (e.g. WASM/Pyodide); `backend='auto'` uses `scipy` cleanly."
    )
    mo.vstack([
        mo.md(
            "## 4. Runtime Benchmark (`backend='scipy'` vs `'numba'`)\n\n"
            "| Backend | Median time | Labels | Speedup vs SciPy |\n"
            "|---|---|---|---|\n"
            + _tbl_lines
            + "\n\n"
            + _extra
        ),
        fig_bm,
    ])
    return


if __name__ == "__main__":
    app.run()
