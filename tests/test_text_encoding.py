"""Text files in the package are read and written as UTF-8, whatever the locale.

``Path.read_text()`` / ``open()`` without ``encoding`` use the locale encoding
(cp1252 on Windows). The widget assets contain non-ASCII characters, so importing
``tnia_plotting_anywidgets`` or ``label_annotator`` used to raise
``UnicodeDecodeError: 'charmap' codec can't decode byte 0x9d`` on Windows unless
``PYTHONUTF8=1`` was set.
"""

import ast
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import eigenp_utils

PKG_DIR = Path(eigenp_utils.__file__).resolve().parent
SOURCES = sorted(PKG_DIR.glob("*.py"))
ASSETS = sorted([*PKG_DIR.glob("*.js"), *PKG_DIR.glob("*.css"), *PKG_DIR.glob("*.mplstyle")])
WIDGET_MODULES = ("eigenp_utils.tnia_plotting_anywidgets", "eigenp_utils.label_annotator", "eigenp_utils.lineage_widgets")


def _text_calls_without_encoding(tree: ast.AST):
    """Yield (lineno, description) for text-mode file calls that rely on the locale.

    Checked: ``open(...)`` / ``io.open(...)`` unless the mode is a constant
    containing ``b``, and every ``.read_text(...)`` / ``.write_text(...)``.
    Other ``.open`` attributes (``gzip.open``, ``zarr.open``, ...) are not checked.
    """
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        kw = {k.arg for k in node.keywords}
        if "encoding" in kw or None in kw:  # None: **kwargs, cannot tell
            continue
        if isinstance(func, ast.Attribute) and func.attr in ("read_text", "write_text"):
            # write_text(data, encoding) may pass it positionally
            if func.attr == "write_text" and len(node.args) >= 2:
                continue
            if func.attr == "read_text" and len(node.args) >= 1:
                continue
            yield node.lineno, f".{func.attr}()"
            continue
        is_open = (isinstance(func, ast.Name) and func.id == "open") or (
            isinstance(func, ast.Attribute)
            and func.attr == "open"
            and isinstance(func.value, ast.Name)
            and func.value.id == "io"
        )
        if not is_open:
            continue
        if len(node.args) >= 4:  # open(file, mode, buffering, encoding)
            continue
        mode = node.args[1] if len(node.args) >= 2 else next(
            (k.value for k in node.keywords if k.arg == "mode"), None
        )
        if isinstance(mode, ast.Constant) and isinstance(mode.value, str) and "b" in mode.value:
            continue
        yield node.lineno, "open()"


def test_checker_flags_locale_dependent_calls():
    """Negative control: the AST check catches the patterns it is meant to catch."""
    bad = textwrap.dedent(
        """
        p.read_text()
        p.write_text("x")
        open(f)
        open(f, "w")
        io.open(f, mode="r")
        open(f, mode)
        """
    )
    good = textwrap.dedent(
        """
        p.read_text(encoding="utf-8")
        p.read_text(encoding="utf-8", errors="replace")
        p.write_text("x", encoding="utf-8")
        open(f, "rb")
        open(f, mode="wb")
        open(f, "w", encoding="utf-8")
        gzip.open(f, "rb")
        zarr.open(store, mode="r")
        """
    )
    assert len(list(_text_calls_without_encoding(ast.parse(bad)))) == 6
    assert list(_text_calls_without_encoding(ast.parse(good))) == []


@pytest.mark.parametrize("src", SOURCES, ids=lambda p: p.name)
def test_text_file_calls_pass_encoding(src):
    tree = ast.parse(src.read_text(encoding="utf-8"), filename=str(src))
    offenders = [f"{src.name}:{line} {what}" for line, what in _text_calls_without_encoding(tree)]
    assert not offenders, (
        "text-mode file I/O without an explicit encoding uses the locale encoding "
        "(cp1252 on Windows); pass encoding='utf-8':\n" + "\n".join(offenders)
    )


def test_assets_are_utf8():
    assert {p.name for p in ASSETS} >= {
        "tnia_plotting_anywidgets.js",
        "tnia_plotting_anywidgets.css",
        "iso_scatter.js",
        "label_annotator.js",
        "label_annotator.css",
        "lineage_trackscheme.js",
        "lineage_trackscheme.css",
    }
    for path in ASSETS:
        path.read_bytes().decode("utf-8")  # raises UnicodeDecodeError if not UTF-8


@pytest.mark.skipif(sys.platform == "emscripten", reason="no subprocesses in Pyodide")
def test_widgets_import_under_non_utf8_locale():
    """Reproduces the Windows failure on any OS: import with a non-UTF-8 locale.

    UTF-8 mode and C-locale coercion are switched off, so the locale encoding is
    ASCII under ``LC_ALL=C`` (Linux, macOS) and the ANSI code page (cp1252) on
    Windows. Reading the assets without ``encoding`` then raises UnicodeDecodeError.
    """
    env = {
        **os.environ,
        "PYTHONUTF8": "0",
        "PYTHONCOERCECLOCALE": "0",
        "LC_ALL": "C",
        "LANG": "C",
        "MPLBACKEND": "Agg",
    }
    env.pop("PYTHONIOENCODING", None)
    code = textwrap.dedent(
        f"""
        import locale, sys
        enc = locale.getencoding()
        if sys.flags.utf8_mode or enc.lower().replace("-", "") in ("utf8",):
            print("SKIP", enc)
            raise SystemExit(0)
        import importlib
        for mod in {WIDGET_MODULES!r}:
            importlib.import_module(mod)
        print("OK", enc)
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=300,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    if proc.stdout.startswith("SKIP"):
        pytest.skip(f"could not get a non-UTF-8 locale encoding ({proc.stdout.strip()})")
    assert proc.stdout.startswith("OK"), proc.stdout
