# Marimo & `marimo-pair` Guide

Rules and workflows for working with `notebooks/*.py` (marimo reactive apps) and collaborating inside live notebooks via `marimo-pair`.

## Upstream Official Skills & Precedence

Use upstream official skills for general marimo authoring and live kernel pairing, and apply **this document** for `eigenp_utils`-specific notebook structure, WASM setup, API rules, and locked-version compatibility:

- **`marimo-pair`** ([repo](https://github.com/marimo-team/marimo-pair), [docs](https://docs.marimo.io/guides/generate_with_ai/marimo_pair/)): Drops coding agents directly inside a running marimo kernel (`marimo pair` CLI / MCP + `marimo._code_mode`; requires `marimo >= 0.26` or `uv`).
  - Install: `npx skills add marimo-team/marimo-pair` or `uvx deno -A npm:skills add marimo-team/marimo-pair` (Claude Code: `/plugin marketplace add marimo-team/marimo-pair` then `/plugin install marimo-pair@marimo-pair`; Codex: `codex plugin marketplace add marimo-team/marimo-pair` then `codex plugin add marimo-pair@marimo-pair`).
- **Official `marimo-team/skills`** ([repo](https://github.com/marimo-team/skills), [docs](https://docs.marimo.io/guides/generate_with_ai/skills/)): Covers `marimo-notebook`, `anywidget-generator`, `wasm-compatibility`, `jupyter-to-marimo`, and `marimo-batch`.
  - Install: `uvx deno -A npm:skills add marimo-team/skills` or `npx skills add marimo-team/skills`.

## Live Pairing Workflow (`marimo-pair`)

- **Active runtime is the source of truth:** During an active `marimo pair` session, **do NOT edit the `.py` file directly on disk**. Direct file edits will not reach the running kernel or UI and may be overwritten on save.
- **Work through the kernel (`marimo._code_mode` / Pair CLI):**
  - Start a new session with `/marimo-pair with me on notebooks/<name>.py` (or `$marimo-pair ...`), or attach to an open local / [molab](https://molab.marimo.io) notebook via *Actions → Pair an agent → Copy command* (authenticated remote servers use `MARIMO_TOKEN`).
  - Use the ephemeral scratchpad first to inspect live in-memory arrays, `DataArray` dims/coords, `AnnData` slots, and `eigenp_utils` widget traits before committing cells to the notebook.
  - Persist clean, minimal cells once verified, and remove temporary scratchpad experiments before finishing.
- **Version mismatch note:** `uv.lock` pins `marimo 0.20.4` and `pixi.lock` pins `marimo 0.25.1`, while `marimo-pair` requires `marimo >= 0.26` (run e.g. `uvx --from "marimo>=0.26" marimo ...` for pairing). After a pairing session saves changes, re-verify the notebook under the repo's locked marimo versions (especially the `0.20.4` recursive cell-private rule below).

## Reactive DAG & Naming Rules

These rules apply to both `marimo-pair` edits and offline file edits:

- **DAG contract:** No cycles between cells, no public redefinitions across cells (every public variable has exactly one owning cell), and no wildcard imports (`from ... import *`).
- **Offline edits:** When editing a `notebooks/*.py` file directly (not paired), edit only the bodies of `@app.cell` functions; marimo derives each cell's arguments and return tuple from the names it uses and defines.
- **Cell-private names (`_`):** Names starting with `_` (`_fig`, `_axes`, `_im`) are private to their cell and can be reused freely across cells. To share a private package helper across cells, import it under a public alias and return it (e.g. `from eigenp_utils.tnia_plotting_anywidgets import _rotate_expand as rotate_expand`).
- **Pinned `marimo 0.20.4` recursion quirk:** `marimo 0.20.4` cannot resolve a *recursive* cell-private function (`def _walk(...)` calling `_walk` raises `NameError`, though `0.25.1+` accepts it). Write tree/graph walks in cells as explicit stack loops.

## Demo Notebook Layout (`notebooks/*.py`)

1. **PEP 723 header (`# /// script`):**
   - Must declare `requires-python = ">=3.11"` and no hard `==` pins (enforced by `tests/test_package_metadata.py`).
   - Dependencies without a Pyodide/WASM build (`git+` URLs, `numba`, `scanpy`, `pacmap`, `pot`, ...) carry `; sys_platform != 'emscripten'` so marimo WASM skips them instead of failing header installation.
2. **Cell 1:** `import marimo as mo`, `return (mo,)`.
3. **Cell 2 (`hide_code=True`, `async def`):** The setup cell.
   - Defines `in_wasm()` (`sys.platform in ("emscripten", "wasi")`).
   - In WASM, `await`s a **single** `micropip.install([...])` call with the `wasm-wheel` branch wheel (`eigenp_utils-0-py3-none-any.whl` alias) plus pure-Python extras (micropip never upgrades a package installed by an earlier call).
   - Natively, installs from GitHub with `uv pip` (pip fallback) unless `local_checkout()` is true (source checkout / editable install outside `site-packages`, or `EIGENP_UTILS_NO_INSTALL` set). `tests/test_notebook_setup.py` AST-compiles and tests `local_checkout` and branch ordering.
4. **Notebook body:**
   - **Current API only:** `tests/test_notebook_setup.py` rejects deprecated function/module names (`_my_clahe_`, `hist_imshow`, `adjust_*_per_slice`, `numpy_to_stczyx_xarray`, ...) and deprecated viewer kwargs (`colors=`, `sxy`/`sz`, `x_s`..`z_t`).
   - **Physical units:** Once a viewer receives `pixel_sizes=`, `slabs_position` / `slabs_thickness` are in µm (never pass literal voxel-count tuples; `tests/test_notebook_setup.py` checks this). For `skimage.data.cells3d()`, the axis order is `(Z, C, Y, X)` with `C=0` membrane and `C=1` nuclei, and demos use `CELLS3D_PIXEL_SIZES = {'Z': 0.29, 'Y': 0.26, 'X': 0.26, 'unit': 'µm'}`.
   - **Async downloads:** Use `await eigenp_utils.io.download_file_async(...)` (returns the path so marimo orders reads after the download; CORS-enabled hosts required in WASM).
   - **Non-WASM notebooks (`demo_sc_*`):** Include a top header comment and a WASM-only `mo.callout(..., kind="warn")` pointing to [molab](https://molab.marimo.io) or `uvx marimo edit --sandbox <file>`.

## Display, UI Controls & AnyWidgets

- **Matplotlib:** Use the object-oriented interface (`fig, ax = plt.subplots(...)`, or `plt.subplot_mosaic(...)` with named panel keys), keep figures `<= 12 in` per side (split larger views with `mo.vstack` or `mo.carousel`), return `fig` as the cell's last expression, and save with `savefig_svg(path, fig=fig)`. Never end a cell with `plt.gca()` or `plt.show()`.
- **AnyWidgets (`LabelAnnotator`, ortho viewers):** Wrap in `mo.ui.anywidget(widget)` when downstream cells react to widget traits, and display the wrapper as the cell's last expression. Widget chrome is always white/light.
- **Reactivity & gates:** Create UI elements in one cell and read `.value` in downstream cells; gate expensive work or side effects with `mo.stop(...)` or `mo.ui.form(...)`.
- **Prose numbers:** Derive numbers quoted in `mo.md(...)` dynamically from cell outputs (e.g., `readout1` in `blog_gene_distances_ot.py`) rather than hard-coding values that go stale when simulations change.

## Online Launch Links

- Every `notebooks/*.py` has a row in `notebooks/README.md` and plain-text URLs in a comment right after its PEP 723 block with its *Open in molab* link (`https://molab.marimo.io/github/eigenP/utils/blob/main/notebooks/<file>`) and, unless its header says `"Not runnable in the browser"` (`demo_sc_*`), its *Open in marimo* WASM link (`https://marimo.app/github.com/eigenP/utils/blob/main/notebooks/<file>`, which mounts the whole repo).
- From marimo.app, *Share → Create notebook in molab* sends a detached copy to molab (not synced to GitHub).
- Links point at `main` (where the `wasm-wheel` is built). `.ipynb` files and non-demo marimo apps (`tests/marimo_app.py`, `task_calendar_scheduler.py`) get no launch links.
- Enforced by `tests/test_notebook_links.py` — add both the README row and header comment links when adding a new notebook.

## Verification

1. **Static & lint check:** `marimo check notebooks/<name>.py` (necessary, not sufficient).
2. **Headless execution:** `PYTHONPATH=src EIGENP_UTILS_NO_INSTALL=1 python notebooks/<name>.py` (runs `app.run()` and exits non-zero on cell errors). If an environment lacks `marimo`, install it into a scratch directory (`pip install --target <dir> marimo`) and prepend it to `PYTHONPATH` rather than modifying the shared venv.
3. **Locked-version matrix:** Verify changed notebooks under both `0.20.4` (`uv.lock`) and `0.25.1` (`pixi.lock` / `uv run --with marimo==0.25.1 python notebooks/<name>.py`; pass `--with pot --with wigglystuff` for `blog_gene_distances_ot.py`).
4. **Repo tests:** Run `PYTHONPATH=src pytest tests/test_notebook_setup.py tests/test_notebook_links.py tests/test_package_metadata.py`.
