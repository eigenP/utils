"""Browser tests of the TrackSchemeWidget front end (real ESM, mock anywidget model).

The initial state comes from a real Python ``TrackSchemeWidget``; the expected screen
positions of spots are computed from the Python layout (``Lineage.layout``) through the
widget's own view transform, so a click is checked against the Python lineage.
"""

import base64
import functools
import http.server
import json
import tempfile
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eigenp_utils.lineage import Lineage, simulate_lineage
from eigenp_utils.lineage_widgets import TrackSchemeWidget

VIEW_PX = 700

_HARNESS = """<!DOCTYPE html>
<html><head><link rel="stylesheet" href="lineage_trackscheme.css"></head><body style="margin:0">
<div id="c" style="width:%(view)dpx"></div>
<script type="module">
import widget from './lineage_trackscheme.js';
const init = %(state)s;
function b64ToDataView(s) {
  const bin = atob(s); const u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  return new DataView(u.buffer);
}
const state = {};
for (const [k, v] of Object.entries(init)) state[k] = (v && v.__b64__ !== undefined) ? b64ToDataView(v.__b64__) : v;
const listeners = {};
window.state = state;
window.mockModel = {
  get(k) { return state[k]; },
  set(k, v) { state[k] = v; (listeners['change:' + k] || []).forEach((f) => f()); },
  on(evt, cb) { (listeners[evt] = listeners[evt] || []).push(cb); },
  off(evt, cb) { listeners[evt] = (listeners[evt] || []).filter((f) => f !== cb); },
  save_changes() {},
};
const el = document.getElementById('c');
widget.render({ model: window.mockModel, el });
window.api = el.__lineage;
window.ready = true;
</script></body></html>
"""


def _state_json(w):
    out = {}
    for name in ("scheme", "spot_rgb", "selected", "current_t", "height", "centre_request"):
        v = getattr(w, name)
        out[name] = {"__b64__": base64.b64encode(bytes(v)).decode()} if isinstance(v, bytes) else v
    return json.dumps(out)


@pytest.fixture
def serve():
    servers = []

    def _serve(widget):
        tmp = tempfile.TemporaryDirectory()
        base = Path(tmp.name)
        (base / "lineage_trackscheme.js").write_text(TrackSchemeWidget._esm, encoding="utf-8")
        (base / "lineage_trackscheme.css").write_text(TrackSchemeWidget._css, encoding="utf-8")
        (base / "index.html").write_text(_HARNESS % {"view": VIEW_PX, "state": _state_json(widget)}, encoding="utf-8")
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(base))
        httpd = http.server.HTTPServer(("localhost", 0), handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append((httpd, tmp))
        return f"http://localhost:{httpd.server_address[1]}/index.html"

    yield _serve
    for httpd, tmp in servers:
        httpd.shutdown()
        httpd.server_close()
        tmp.cleanup()


def _open(page, url):
    page.goto(url)
    page.wait_for_function("window.ready === true")


def _client_xy(page, row, lineage):
    """Client coordinates of spot ``row`` from the Python layout and the JS view transform."""
    col = float(lineage.layout()[row])
    t = int(lineage.spots["t"].iat[row])
    x, y = page.evaluate(f"[window.api.sx({col}), window.api.sy({t})]")
    box = page.evaluate("(() => { const b = document.querySelector('canvas.lineage-canvas').getBoundingClientRect(); return [b.left, b.top]; })()")
    return box[0] + x, box[1] + y


def test_click_selects_the_spot_python_laid_out_there(page, serve):
    """A click at a spot's laid-out position selects that spot's row and frame.

    Strategy: a small simulated lineage fits with >= 5 px per row and column, so
    spots are drawn (``data-mode = 'spots'``). Click the screen position computed
    from the Python column and time of a dividing spot. Expected: ``selected`` is
    exactly that row and ``current_t`` its frame; ArrowUp then selects its parent
    (the Python ``parent`` array), ArrowDown returns to a child of that parent.
    """
    lin = simulate_lineage(n_founders=2, n_frames=30, seed=3)
    w = TrackSchemeWidget(lin, height=400)
    _open(page, serve(w))
    assert page.evaluate("document.querySelector('canvas.lineage-canvas').dataset.mode") == "spots"
    row = int(lin.branch_last[np.flatnonzero(lin.n_children[lin.branch_last] == 2)[0]])
    page.mouse.click(*_client_xy(page, row, lin))
    assert page.evaluate("window.state.selected") == [row]
    assert page.evaluate("window.state.current_t") == int(lin.spots["t"].iat[row])
    page.keyboard.press("ArrowUp")
    assert page.evaluate("window.state.selected") == [int(lin.parent[row])]
    page.keyboard.press("ArrowDown")
    assert page.evaluate("window.state.selected") == [row]


def test_level_of_detail_aggregates_dense_columns(page, serve):
    """With many more leaf columns than screen pixels the tree is aggregated per screen column.

    Strategy: 3000 independent one-spot-per-frame tracks over 5 frames lay out as
    3000 columns in a ~650 px canvas (< 1.5 px per column). Expected: the fitted
    view is in 'aggregate' mode and draws no spots; a click still selects a spot
    (picked through the nearest branch) whose frame matches the clicked row.
    """
    n, T = 3000, 5
    ids = np.arange(n * T)
    t = np.repeat(np.arange(T), n)
    parent = np.where(t > 0, ids - n, -1)
    lin = Lineage.from_tables(pd.DataFrame({"id": ids, "t": t, "x": 0.0, "y": 0.0, "parent_id": parent}))
    w = TrackSchemeWidget(lin, height=300)
    _open(page, serve(w))
    canvas = "document.querySelector('canvas.lineage-canvas')"
    assert page.evaluate(f"{canvas}.dataset.mode") == "aggregate"
    assert page.evaluate(f"{canvas}.dataset.spotsDrawn") == "0"
    row = int(lin.spots_at(3)[1500])
    page.mouse.click(*_client_xy(page, row, lin))
    sel = page.evaluate("window.state.selected")
    assert len(sel) == 1 and int(lin.spots["t"].iat[sel[0]]) == 3
