# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "numpy",
#     "pandas",
#     "matplotlib",
#     "anywidget",
#     "traitlets",
#     "eigenp-utils @ git+https://github.com/eigenP/utils.git@main ; sys_platform != 'emscripten'",
# ]
# ///
#
# Run online (all notebooks: notebooks/README.md):
#   in the browser (WASM): https://marimo.app/github.com/eigenP/utils/blob/main/notebooks/demo_lineage_trackscheme.py
#   on a server (molab):   https://molab.marimo.io/github/eigenP/utils/blob/main/notebooks/demo_lineage_trackscheme.py

import marimo

__generated_with = "0.24.2"
app = marimo.App(width="medium", auto_download=["html"])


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
            return micropip.install([GIT_URL])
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Lineage browsing in a notebook: a Mastodon-style TrackScheme + image view

    [Mastodon](https://github.com/mastodon-sc/mastodon) (Girstmair *et al.*,
    *Development* 2026, [doi:10.1242/dev.205569](https://doi.org/10.1242/dev.205569))
    is a Fiji plugin for tracking and curating cell lineages in large 3D+t images. This
    notebook reproduces the parts of its interface that matter for *browsing and
    analysis* with `eigenp_utils`:

    | Mastodon | here |
    |---|---|
    | memory-local spot/link graph | `Lineage`: flat NumPy arrays (rows sorted by time, `parent`, CSR children, branch graph) |
    | TrackScheme (lineage tree, level of detail) | `TrackSchemeWidget` (anywidget, canvas) |
    | BigDataViewer with spots | `LineageOrthoWidget` (the ortho slab viewer + spot overlay over time) |
    | linked windows | `link_lineage_views` (traitlets links in the kernel) |
    | Table / Grapher views | `mo.ui.table`, Matplotlib on `Lineage.to_table()` / `Lineage.branches()` |
    | import / export | `read_trackmate_xml` (TrackMate, MaMuT), `read_mastodon` (optional *Mastodon-Reader*), `open_bdv` (BDV XML/HDF5), `write_trackmate_xml` |

    Editing (adding/linking spots), detection and automated tracking are **not** here: curate
    in Mastodon, analyse here, and move data with MaMuT/TrackMate XML.

    The data below are simulated (Brownian nuclei that divide every 14-22 frames) so the
    notebook runs anywhere, including in the browser.
    """)
    return


@app.cell
def _():
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from eigenp_utils.lineage import simulate_lineage, render_spots
    from eigenp_utils.lineage_widgets import TrackSchemeWidget, LineageOrthoWidget, link_lineage_views

    return (
        LineageOrthoWidget,
        TrackSchemeWidget,
        link_lineage_views,
        np,
        plt,
        render_spots,
        simulate_lineage,
    )


@app.cell
def _(np, render_spots, simulate_lineage):
    PIXEL_SIZES = {"Z": 2.0, "Y": 1.0, "X": 1.0, "unit": "µm"}
    SHAPE = (16, 96, 96)  # (Z, Y, X) voxels
    N_FRAMES = 60

    lineage = simulate_lineage(
        n_founders=4, n_frames=N_FRAMES, extent=(32.0, 96.0, 96.0), radius=3.0,
        death_rate=0.002, seed=0,
    )
    frames = np.stack([
        render_spots(lineage, t, SHAPE, pixel_sizes=(2.0, 1.0, 1.0), noise_sd=15.0, seed=t)
        for t in range(N_FRAMES)
    ])
    lineage
    return PIXEL_SIZES, frames, lineage


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Loading real data instead

    ```python
    from eigenp_utils.lineage import read_trackmate_xml, read_mastodon, open_bdv

    lineage = read_trackmate_xml("embryo_mamut.xml")    # Mastodon: File > Export > Export to MaMuT
    # lineage = read_mastodon("embryo.mastodon")        # needs `pip install Mastodon-Reader`
    bdv = open_bdv(lineage.meta["image_file"])          # BigDataViewer XML/HDF5 (needs h5py)
    # frames are read lazily, one time point at a time; a coarser pyramid level keeps
    # large light-sheet volumes responsive (pixel sizes and spot positions follow it)
    ortho = LineageOrthoWidget(lineage=lineage, **bdv.viewer_args(setups=[0], level=1))
    ```
    """)
    return


@app.cell
def _(mo):
    color_by = mo.ui.dropdown(
        options=["track", "generation", "founder", "cell"], value="generation", label="colour by"
    )
    color_by
    return (color_by,)


@app.cell
def _(LineageOrthoWidget, PIXEL_SIZES, TrackSchemeWidget, frames, lineage, link_lineage_views, mo):
    scheme = TrackSchemeWidget(lineage, color_by="generation", height=420)
    ortho = LineageOrthoWidget(
        frames, lineage, pixel_sizes=PIXEL_SIZES,
        slabs_thickness={"Z": 3.0, "Y": 6.0, "X": 6.0}, tail_frames=6,
    )
    link_lineage_views(scheme, ortho)
    scheme_ui = mo.ui.anywidget(scheme)
    ortho_ui = mo.ui.anywidget(ortho)
    return ortho_ui, scheme, scheme_ui


@app.cell
def _(color_by, scheme):
    # recolours the tree and, through the link, the spots in the image view
    scheme.set_color_by(color_by.value)
    return


@app.cell(hide_code=True)
def _(mo, ortho_ui, scheme_ui):
    mo.vstack([
        mo.md(
            "Click a spot or branch in the tree: the image view jumps to that frame and "
            "centres its slabs on the cell (the selected spot is ringed in magenta). "
            "Use ◀ / ▶ or `,` `.` to step in time; click the tree first, then the wheel "
            "zooms (shift: columns only, alt: time only), ↑/↓ walk to parent/child."
        ),
        scheme_ui,
        ortho_ui,
    ])
    return


@app.cell
def _(lineage, mo, scheme_ui):
    _rows = list(scheme_ui.value.get("selected", []))
    selection = lineage.to_table().iloc[_rows]
    mo.vstack([
        mo.md(f"**Selection**: {len(_rows)} spot(s) at t = {scheme_ui.value.get('current_t')}"),
        mo.ui.table(selection, selection=None, page_size=8),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Cell-cycle durations from the branch graph

    A *branch* is a cell between two divisions. Only branches that both start at a division
    and end in one are complete cycles; roots may have started before the movie and leaves
    are right-censored (`fate == "ends_at_last_frame"`), so their durations are lower bounds
    and are excluded. The simulation draws cycle lengths uniformly from 14-22 frames, so the
    complete cycles should fall in that range (a positive control for the branch table).
    """)
    return


@app.cell
def _(lineage, np, plt):
    br = lineage.branches()
    complete = br[(br.fate == "divides") & (br.parent_branch >= 0)]
    fig, axes = plt.subplot_mosaic([["hist", "gen"]], figsize=(9, 3.2), layout="constrained")
    axes["hist"].hist(complete.duration, bins=np.arange(10, 27) - 0.5, color="0.4")
    axes["hist"].axvspan(14 - 0.5, 22 + 0.5, color="tab:blue", alpha=0.12, label="simulated range")
    axes["hist"].set(xlabel="cycle length (frames)", ylabel="cells", title="complete cycles")
    axes["hist"].legend(frameon=False)
    _gens = sorted(complete.generation.unique())
    axes["gen"].boxplot([complete.duration[complete.generation == g] for g in _gens],
                        tick_labels=[str(g) for g in _gens])
    axes["gen"].set(xlabel="generation", ylabel="cycle length (frames)", title="by generation")
    fig
    return


if __name__ == "__main__":
    app.run()
