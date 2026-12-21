"""The online launch links of the demo notebooks stay complete and correct.

Every ``notebooks/*.py`` gets an *Open in molab* link (server kernel) and, when
it can run in Pyodide, an *Open in marimo* link (marimo.app WASM playground),
both in ``notebooks/README.md`` and in its own header comment. Notebooks that
cannot run in the browser say "Not runnable in the browser" in their header
and must have no WASM link (it would only fail on import).
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
NB_DIR = ROOT / "notebooks"
NOTEBOOKS = sorted(NB_DIR.glob("*.py")) if NB_DIR.exists() else []
NOT_WASM = "Not runnable in the browser"
BLOB = "eigenP/utils/blob/main/notebooks/"

pytestmark = pytest.mark.skipif(not NOTEBOOKS, reason="notebooks/ not available")


def wasm_url(name):
    return f"https://marimo.app/github.com/{BLOB}{name}"


def molab_url(name):
    return f"https://molab.marimo.io/github/{BLOB}{name}"


def _header(path):
    """Comment lines before the first line of code."""
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            break
        lines.append(line)
    return "\n".join(lines)


def _readme_rows():
    """README table rows keyed by the notebook file they link to."""
    rows = {}
    for line in (NB_DIR / "README.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"\| \[[^\]]+\]\(([^)]+\.py)\) \|", line)
        if m:
            rows[m.group(1)] = line
    return rows


def test_readme_lists_exactly_the_notebooks():
    """Positive and negative control at once: no notebook missing, no stale row."""
    assert sorted(_readme_rows()) == [p.name for p in NOTEBOOKS]


def test_wasm_and_non_wasm_notebooks_both_exist():
    """Both branches of the parametrized checks below are exercised."""
    flags = {NOT_WASM in _header(p) for p in NOTEBOOKS}
    assert flags == {True, False}


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_links_in_readme_and_header(path):
    name = path.name
    header = _header(path)
    row = _readme_rows()[name]
    wasm_ok = NOT_WASM not in header

    for text in (header, row):
        assert molab_url(name) in text
        assert (wasm_url(name) in text) is wasm_ok
        # Only this notebook's own links (catches copy-paste from a neighbour).
        for url in re.findall(r"https://(?:marimo\.app|molab\.marimo\.io)/\S+?\.py", text):
            assert url in (wasm_url(name), molab_url(name)), url
