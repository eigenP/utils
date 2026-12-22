# Project Memories and Guidelines

Concise repo-wide rules, maintainer constraints, and cross-module gotchas.

**Where to record learnings (and what does NOT belong here):**
- **Module-specific architecture, invariants & private helpers** → top-level docstring in `src/eigenp_utils/<module>.py` (do **not** duplicate them here).
- **Repo-wide rules & cross-module gotchas** → here (`docs/MEMORIES.md`). Never add lockfile version snapshots or machine-specific paths.
- **Marimo notebooks & `marimo-pair`** → `docs/MARIMO_skill.md`.
- **General development, testing & style rules** → `docs/AGENTS.md`.
- **Persona derivations, verification & benchmarks** → `docs/matth.md`, `docs/testr.md`, `docs/bolt.md`.

## Before Editing or Using a Module

- **Read the module docstring first:** Module-specific architecture, coordinate/wire conventions, invariants, and edge-case policies live in the top-level docstring of each `src/eigenp_utils/<module>.py`. Check that docstring before using or modifying a module, and update it whenever module invariants change.
- **Shared package conventions (`src/eigenp_utils/_conventions.py`):** Single source of truth for µm length units (`resolve_pixel_sizes`, `to_um`, `format_length`), viewer display ranges (`default_display_range`), processing percentiles (`robust_range`), default palettes (`PALETTE`, `PALETTE_MINIMUM`, `default_colors`), blending (`resolve_blending`), the `(Z, Y, X)` xarray guard (`check_zyx_input`), and deprecation warnings (`warn_deprecated`). Read `_conventions.py`'s docstring rather than duplicating its rules here.
- **Dimension ordering:** Image volumes and 3D points follow `(Z, Y, X)` ordering; canonical xarray layout is `STCZYX`.

## Maintainer Rules & Boundaries

- **Always-white widget chrome:** Every widget's chrome (ortho viewers, `IsoScatterWidget`, `LabelAnnotator`) is always white/light (`color-scheme: light`), never dark and never following host dark mode.
- **No vendor-reader dependencies:** Keep `image_io` format-agnostic (TIFF built-in; arrays or DataArrays from callers otherwise). Never add vendor-specific readers (e.g., `nd2`) as package dependencies.
- **Documentation exclusion:** Never document or mention `task_calendar_scheduler.py` in user-facing documentation (such as `README.md`).
- **Warnings discipline:** Never blindly suppress `RuntimeWarning`s (e.g. divide-by-zero or empty-slice means) with `warnings.catch_warnings()` — fix root causes natively with safe masks or explicit all-NaN handling. Leave internal 3rd-party `UserWarning`s (from `anndata`, `scanpy`, `seaborn`) unsuppressed.
- **PR separation & comments:** Never bundle dependency or lockfile changes (`pyproject.toml`, `uv.lock`, `pixi.lock`) into documentation-only updates. Preserve helpful code comments unless rendered incorrect by code edits.

## Dependencies, Locks & WASM

- **NumPy & dual lockfiles:** Support `numpy >= 2`; never bound `numpy < 2`. Keep `uv.lock` (`pyproject.toml`) and `pixi.lock` (`pixi.toml`) in sync (`uv lock --check`, `pixi lock --check`); relock with targeted `uv lock --upgrade-package <pkg>` / `pixi update <pkg>`; bump `marimo` only on purpose and in both lockfiles (`marimo-lens` sets its floor). `pixi lock`/`pixi update` must reach `conda-mapping.prefix.dev` (conda→PyPI name map); `pixi install`/`pixi run` from an up-to-date lock do not.
- **WASM-safe lazy import boundary:** Top-level `import eigenp_utils` must stay free of `scikit-image` so core + viewers work in Pyodide / marimo WASM (`__init__.py` uses PEP 562 `__getattr__`; only `plotting_utils` is imported eagerly to register colormaps). In `single_cell.py`, `scanpy` and `anndata` use `_LazyModule` — never touch `sc.` or `anndata.` at module level. See `README.md` (*Browser / WASM*) and `docs/MARIMO_skill.md` for `micropip` / wheel / notebook details.
- **Standalone asset loading:** Load widget JS/CSS/font assets via `Path(__file__).parent` (not `importlib.resources("eigenp_utils")`) so modules run standalone via PEP 723 metadata.
- **UTF-8 text I/O:** Every text-mode `open()`, `read_text()`, and `write_text()` in `src/` must pass `encoding="utf-8"` (keep `errors="replace"` where used), enforced by `tests/test_text_encoding.py` in an ASCII/C locale subprocess.

## Cross-Module & Upstream Gotchas

- **Matplotlib box/violin plots:** `violinplot` / `boxplot` deprecated `vert=`; use `orientation='vertical'|'horizontal'` (requires Matplotlib >= 3.10, currently unpinned).
- **Scanpy Leiden:** Call `sc.tl.leiden` with `flavor='igraph'`, `n_iterations=2`, and `directed=False`.
- **Upstream `igraph` / `sc.tl.paga` bug:** `sc.tl.paga` raises `ValueError: mismatching number of index arrays` when no neighbour-graph edges cross between groups (`sc.pl.paga` also fails on all-zero PAGA connectivities); `tl_pacmap(init='paga')` falls back with a warning.
- **Upstream `scanpy` / `umap-learn` (`<= 1.11.x` + `>= 0.6`, and `1.13`):** On Python 3.11 (`scanpy 1.11.x` + `umap-learn >= 0.6`), `sc.pp.neighbors` on sparse `float32` `.X` (triggered when `use_rep=None` and `n_vars <= 50` with `< 8192` cells) passes a non-contiguous distance view to numba and raises `TypingError`; pass explicit `use_rep="X_pca"` (or contiguous `float64` `obsm`) and pass `np.ascontiguousarray` into `fuzzy_simplicial_set`. Also note `scanpy 1.13` (Python >= 3.13) deprecates `use_rep`/`neighbors_key`/`layer` → `use` and `key_added`/`score_name` → `out` (`FutureWarning`). Revisit when the Python floor moves to 3.12 or `umap-learn`/`scanpy` changes.
- **NaN policy across module seams:** `median_filter_fast` propagates NaN; `clahe_u8` maps NaN to 0 with a warning; BaSiC raises; Z-decay skips all-NaN slices; Z-orientation check ignores NaN; slab projections ignore NaN voxels (only all-NaN rays stay NaN). Cross-module seam tests live in `tests/test_integration_seams.py`.
- **Marimo & `marimo-pair`:** Follow `docs/MARIMO_skill.md` whenever creating or editing `notebooks/*.py` or collaborating inside a live `marimo pair` session.

## Testing & CI Gotchas

- **Local imports in checkouts & worktrees:** Always set `PYTHONPATH=src` when running tests or notebooks from a checkout or git worktree so local source files are imported instead of an editable or cached install in another path.
- **Pyodide (WASM) test constraints:** Pyodide cannot start subprocesses (`OSError: [Errno 138]`). Skip subprocess tests on `sys.platform == "emscripten"`, and test missing optional dependencies in-process via `monkeypatch.setitem(sys.modules, name, None)` + fresh import (see `tests/test_clahe_no_skimage.py`, `_import_fresh_with_blocked` in `tests/test_median_filter.py`). Offline Pyodide runs use `PYODIDE_INDEX_URL` pointing to an extracted `pyodide-<ver>.tar.bz2` (and `NODE_USE_ENV_PROXY=1` behind an HTTPS proxy).
- **AnyWidget browser tests:** Frontend tests needing DOM/`Proxy` behaviour use `pytest-playwright` with a local `http.server` hosting `_esm`. Always close test HTTP servers with `server.shutdown(); server.server_close()` (`shutdown()` alone leaks the listening socket and emits `ResourceWarning`).
- **Matplotlib test isolation & pixel fixtures:** Tests applying a Matplotlib style must run inside `plt.rc_context()`. Golden-image fixtures hash decoded RGBA pixels under pinned rcParams (`style.context("default")` + DejaVu Sans) gated on Matplotlib and FreeType versions — never raw PNG bytes (see `tests/_tnia_um_reference.py`).
