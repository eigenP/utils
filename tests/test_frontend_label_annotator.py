"""Browser tests of the LabelAnnotator front end (real ESM, mock anywidget model).

The widget's initial state comes from a real Python ``LabelAnnotator``; label
messages the browser sends back are decoded with the Python wire decoder and
applied to the Python widget, so both halves of the protocol are exercised.
"""

import base64
import functools
import http.server
import json
import tempfile
import threading
from pathlib import Path

import numpy as np
import pytest

from eigenp_utils.label_annotator import LabelAnnotator, decode_label_slice, encode_label_slice

H, W = 40, 40
VIEW_PX = 400  # viewport width -> zoom 10 (one image pixel = 10 CSS px)

_HARNESS = """<!DOCTYPE html>
<html><head><link rel="stylesheet" href="label_annotator.css"></head><body style="margin:0">
<div id="c" style="width:%(view)dpx"></div>
<script type="module">
import widget from './label_annotator.js';
const init = %(state)s;
function b64ToDataView(s) {
  const bin = atob(s); const u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  return new DataView(u.buffer);
}
const state = {};
for (const [k, v] of Object.entries(init)) state[k] = (v && v.__b64__ !== undefined) ? b64ToDataView(v.__b64__) : v;
const listeners = {};
window.sent = [];
window.mockModel = {
  get(k) { return state[k]; },
  set(k, v) { state[k] = v; (listeners['change:' + k] || []).forEach((f) => f()); },
  on(evt, cb) { (listeners[evt] = listeners[evt] || []).push(cb); },
  off(evt, cb) { listeners[evt] = (listeners[evt] || []).filter((f) => f !== cb); },
  save_changes() { window.sent.push(Object.keys(state).length); },
};
window.lastLabelsB64 = () => {
  const v = state.labels_from_js;
  if (!v) return null;
  const u = new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
  let s = ''; for (const b of u) s += String.fromCharCode(b);
  return btoa(s);
};
window.widget = widget;
window.b64ToDataView = b64ToDataView;
widget.render({ model: window.mockModel, el: document.getElementById('c') });
window.ready = true;
</script></body></html>
"""


def _state_json(w: LabelAnnotator) -> str:
    out = {}
    for name in w.trait_names(sync=True):
        if name.startswith("_") or name in ("layout", "comm", "keys", "log", "tabbable", "tooltip"):
            continue
        v = getattr(w, name)
        if isinstance(v, (bytes, bytearray, memoryview)):
            out[name] = {"__b64__": base64.b64encode(bytes(v)).decode()}
        elif v is None or isinstance(v, (bool, int, float, str, list, dict)):
            out[name] = v
    return json.dumps(out)


@pytest.fixture
def serve():
    servers = []

    def _serve(widget: LabelAnnotator, css: bool = True) -> str:
        tmp = tempfile.TemporaryDirectory()
        base = Path(tmp.name)
        (base / "label_annotator.js").write_text(LabelAnnotator._esm)
        (base / "label_annotator.css").write_text(LabelAnnotator._css if css else "")
        (base / "index.html").write_text(_HARNESS % {"view": VIEW_PX + (230 if css else 0), "state": _state_json(widget)})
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
    page.wait_for_function(
        f"""() => {{
            const c = document.querySelector('canvas.lbl-img');
            const vp = document.querySelector('.lbl-viewport');
            const st = document.querySelector('.lbl-stage');
            if (!c || !vp || !st || c.width !== {W}) return false;
            const cw = c.getBoundingClientRect().width;
            return vp.clientWidth > 0 && st.style.transform.includes('scale(')
                && Math.abs(cw - vp.clientWidth) <= 1;
        }}"""
    )


def _client_xy(page, x, y):
    r = page.evaluate("(() => { const b = document.querySelector('canvas.lbl-img').getBoundingClientRect(); return [b.left, b.top, b.width, b.height]; })()")
    return r[0] + (x + 0.5) * r[2] / W, r[1] + (y + 0.5) * r[3] / H


def _stroke(page, pts):
    page.mouse.move(*_client_xy(page, *pts[0]))
    page.mouse.down()
    for p in pts[1:]:
        page.mouse.move(*_client_xy(page, *p), steps=4)
    page.mouse.up()


def _last_labels(page):
    b64 = page.evaluate("window.lastLabelsB64()")
    assert b64 is not None, "front end sent no labels"
    return decode_label_slice(base64.b64decode(b64))


def _widget(**kw):
    img = np.random.default_rng(0).random((H, W)).astype(np.float32)
    return LabelAnnotator(img, brush_radius=0, **kw)


def test_closed_stroke_is_filled_and_python_receives_it(page, serve):
    """Closed brush strokes auto-fill their interior and round-trip to Python.

    Strategy: draw a closed square perimeter from (10, 10) to (30, 30) with
    ``brush_radius=0`` in instance mode (``auto_fill=True``), decode the wire
    payload emitted by JS, and feed it into ``w.labels_from_js``.
    Expected outcome: the decoded mask equals the exact filled ``[10..30]^2``
    square with exterior pixels at 0, Python updates ``w.labels`` identically,
    and ``w.active_label`` advances to 2.
    """
    w = _widget()
    _open(page, serve(w))
    square = [(10, 10), (30, 10), (30, 30), (10, 30), (10, 10)]
    _stroke(page, square)
    z, lab = _last_labels(page)
    assert z == 0
    assert lab[20, 20] == 1, "interior of a closed stroke is filled (auto_fill)"
    assert lab[10, 20] == 1 and lab[30, 30] == 1, "stroke pixels are labelled"
    assert lab[5, 5] == 0 and lab[35, 35] == 0, "exterior stays unlabelled"
    # closed-form oracle: the filled square with radius-0 brush is exactly [10..30]^2
    expected = np.zeros((H, W), np.uint16)
    expected[10:31, 10:31] = 1
    np.testing.assert_array_equal(lab, expected)
    # Python side applies the message and advances the instance id
    w.labels_from_js = base64.b64decode(page.evaluate("window.lastLabelsB64()"))
    np.testing.assert_array_equal(w.labels, expected)
    assert w.active_label == 2


def test_painting_coordinates_do_not_depend_on_host_css(page, serve):
    """Hosts that fail to inject the stylesheet must not shift the paint position.

    Strategy: serve the widget with an empty CSS file (``css=False``) and tap a
    single pixel ``(7, 12)`` with ``brush_radius=0`` and ``auto_fill=False``.
    Expected outcome: only pixel ``[12, 7]`` is labelled with id 1.
    """
    w = _widget()
    w.auto_fill = False
    _open(page, serve(w, css=False))
    _stroke(page, [(7, 12), (7, 12)])
    _, lab = _last_labels(page)
    assert lab[12, 7] == 1 and lab.sum() == 1


def test_open_stroke_without_fill_and_eraser_and_undo(page, serve):
    """Open strokes, the eraser hotkey, and Ctrl+Z undo behave consistently.

    Strategy: disable ``auto_fill``, paint a horizontal line across ``y=20``,
    press ``e`` to select the eraser and cross the line vertically at ``x=20``,
    then press ``Control+z`` to undo the erasure.
    Expected outcome: the initial stroke paints 31 pixels, erasing removes only
    the single intersection ``(20, 20)``, and undo restores all 31 pixels.
    """
    w = _widget()
    w.auto_fill = False
    _open(page, serve(w))
    _stroke(page, [(5, 20), (35, 20)])
    _, lab = _last_labels(page)
    assert lab[20, 5:36].tolist() == [1] * 31 and lab.sum() == 31
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("e")
    _stroke(page, [(20, 15), (20, 25)])
    _, lab = _last_labels(page)
    assert lab[20, 20] == 0 and lab.sum() == 30, "eraser removes exactly the crossed pixel"
    page.keyboard.press("Control+z")
    _, lab = _last_labels(page)
    assert lab[20, 20] == 1 and lab.sum() == 31, "undo restores the erased pixel"


def test_no_overwrite_protects_existing_labels(page, serve):
    """With ``overwrite=False`` (default), painting across an existing label preserves it.

    Strategy: pre-populate column 20 with label 7 and paint a horizontal stroke
    crossing column 20 at row 10.
    Expected outcome: ``lab[10, 20]`` remains 7 while unlabelled pixels along
    the stroke receive ``w.active_label``.
    """
    init = np.zeros((H, W), np.uint32)
    init[:, 20] = 7
    w = _widget(labels=init)
    w.auto_fill = False
    _open(page, serve(w))
    _stroke(page, [(5, 10), (35, 10)])  # crosses column 20 at row 10
    _, lab = _last_labels(page)
    assert lab[10, 20] == 7, "overwrite=False keeps other labels"
    assert lab[10, 5] == w.active_label


def test_semantic_fill_tool_and_class_hotkeys(page, serve):
    """Semantic class hotkeys switch ``active_label`` and ``f`` triggers flood fill.

    Strategy: open a semantic annotator with two classes, press ``2`` to select
    class 2, press ``f`` for flood fill, and click inside the empty canvas.
    Expected outcome: ``active_label`` becomes 2 and the entire slice is filled
    with class id 2.
    """
    w = LabelAnnotator(np.zeros((H, W), np.float32), mode="semantic", classes=["mito", "perox"], brush_radius=0)
    _open(page, serve(w))
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("2")
    assert page.evaluate("window.mockModel.get('active_label')") == 2
    page.keyboard.press("f")
    page.mouse.click(*_client_xy(page, 3, 3))
    _, lab = _last_labels(page)
    assert (lab == 2).all(), "flood fill of an empty slice labels every pixel"


def test_hidden_classes_left_out_of_menu_and_hotkeys(page, serve):
    """Hidden classes are not offered: the class menu omits them (ids unchanged) and their
    number key is refused with a status message; shown classes' keys still work."""
    w = LabelAnnotator(np.zeros((H, W), np.float32), mode="semantic", classes=["mito", "perox", "cytosol"],
                       hidden_classes=["perox"], brush_radius=0)
    _open(page, serve(w))
    opts = page.evaluate("[...document.querySelector('select.lbl-class').options].map(o => [o.value, o.text])")
    assert opts == [["0", "0: unlabelled"], ["1", "1: mito"], ["3", "3: cytosol"]]
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("3")
    assert _get_model(page, "active_label") == 3
    page.keyboard.press("2")
    assert _get_model(page, "active_label") == 3
    assert "hidden" in page.locator(".lbl-status").inner_text()


def _get_model(page, name):
    return page.evaluate(f"window.mockModel.get('{name}')")


# ---------------------------------------------------------------- z-linking
def _widget3d(**kw):
    img = np.random.default_rng(1).random((3, H, W)).astype(np.float32)
    lab = np.zeros((3, H, W), np.uint32)
    lab[0, 5:15, 5:15] = 4  # z=0 only
    lab[1, 25:35, 25:35] = 6
    return LabelAnnotator(img, axes="ZYX", labels=lab, brush_radius=0, **kw), lab


def _get(page, name):
    return page.evaluate(f"window.mockModel.get('{name}')")


def test_alt_arrows_step_z_and_keep_label_toggle(page, serve):
    """Alt+ArrowRight/Left step z by +1/-1 (like ArrowUp/Down); 'keep label' sets ``auto_increment`` False."""
    w, _ = _widget3d()
    _open(page, serve(w))
    assert _get(page, "z") == 1
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("Alt+ArrowRight")
    assert _get(page, "z") == 2
    page.keyboard.press("Alt+ArrowRight")  # clamped at the last slice
    assert _get(page, "z") == 2
    page.keyboard.press("Alt+ArrowLeft")
    page.keyboard.press("Alt+ArrowLeft")
    assert _get(page, "z") == 0
    assert _get(page, "auto_increment") is True
    page.locator("input.lbl-keep_label").check()
    assert _get(page, "auto_increment") is False


def test_merge_tool_sends_request_and_undo_routes_to_python(page, serve):
    """The merge tool asks Python to merge the clicked id into the active id; undo then targets that op.

    Strategy: active id 6, press ``m`` and click the id-4 mask (on slice 0);
    apply the request in Python, mirror ``track_undo_ids`` into the page and
    press ctrl+z.
    Expected outcome: the request is ``{op: merge, src: 4, dst: 6}``; Python
    relabels 4 -> 6; ctrl+z sends ``{op: undo, serial: <that op>}``, which
    restores id 4 in Python.
    """
    w, lab = _widget3d()
    w.z = 0
    w.active_label = 6
    _open(page, serve(w))
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("m")
    assert _get(page, "tool") == "merge"
    page.mouse.click(*_client_xy(page, 10, 10))
    req = _get(page, "track_request")
    assert {k: req[k] for k in ("op", "src", "dst")} == {"op": "merge", "src": 4, "dst": 6}
    w.track_request = req
    assert not (w.labels == 4).any()
    page.evaluate(f"window.mockModel.set('track_undo_ids', {w.track_undo_ids})")
    page.keyboard.press("Control+z")
    req = _get(page, "track_request")
    assert req["op"] == "undo" and req["serial"] == w.track_undo_ids[-1]
    w.track_request = req
    np.testing.assert_array_equal(w.labels, lab)


def test_adjacent_outlines_drawn_only_on_mask_edges(page, serve):
    """With ``show_adjacent`` the id-4 mask of slice z-1 appears as a (dotted) outline on slice z."""
    w, _ = _widget3d(show_adjacent=True)
    assert w.z == 1
    _open(page, serve(w))
    alpha = page.evaluate(
        """() => { const c = document.querySelector('canvas.lbl-adj');
        const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
        const a = []; for (let i = 3; i < d.length; i += 4) a.push(d[i]); return a; }"""
    )
    a = np.asarray(alpha).reshape(H, W)
    edge = np.zeros((H, W), bool)
    edge[5:15, 5:15] = True
    edge[6:14, 6:14] = False
    assert a[~edge].max() == 0, "only the outline of the neighbour's mask is drawn"
    assert (a[edge] > 0).sum() >= edge.sum() // 2 - 1, "dotted outline covers about half the edge pixels"
    page.locator("input.lbl-show_adjacent").uncheck()
    assert _get(page, "show_adjacent") is False


def test_modified_letter_keys_do_not_switch_tools(page, serve):
    """ctrl+s / ctrl+f / ctrl+p (host shortcuts) must not arm split / fill / picker; plain keys still do."""
    w, _ = _widget3d()
    _open(page, serve(w))
    page.locator(".lbl-viewport").focus()
    for key in ("Control+s", "Control+f", "Control+p", "Meta+m", "Control+n"):
        page.keyboard.press(key)
        assert _get(page, "tool") == "brush", key
    assert _get(page, "new_label_trigger") == 0
    page.keyboard.press("s")
    assert _get(page, "tool") == "split"


def test_evicted_track_marker_is_not_readded_above_later_strokes(page, serve):
    """A track-op marker pushed off the bounded undo stack must not come back on top.

    Strategy: Python reports track op 1; then more single-pixel strokes than
    the undo stack holds evict its marker; then Python reports op 2. Press
    ctrl+z twice.
    Expected outcome: the first undo asks Python to undo op 2; the second undoes
    the newest stroke (a slice undo), not op 1 (which predates every stroke).
    """
    w, _ = _widget3d()
    w.auto_fill = False
    w.auto_increment = False
    _open(page, serve(w))
    page.evaluate("window.mockModel.set('track_undo_ids', [1])")
    for i in range(32):  # UNDO_MAX = 30
        _stroke(page, [(i + 2, 2), (i + 2, 2)])
    page.evaluate("window.mockModel.set('track_undo_ids', [1, 2])")
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("Control+z")
    req = _get(page, "track_request")
    assert req["op"] == "undo" and req["serial"] == 2
    page.evaluate("window.mockModel.set('track_undo_ids', [1])")  # Python undid op 2
    page.keyboard.press("Control+z")
    assert _get(page, "track_request")["n"] == req["n"], "second undo must not go to Python"
    _, lab = _last_labels(page)
    assert lab[2, 33] == 0 and lab[2, 32] != 0, "the newest stroke was undone"


def test_track_request_counter_continues_from_model(page, serve):
    """A (re-)rendered view numbers requests after the model's last one, so identical requests still change the trait."""
    w, _ = _widget3d()
    w.z = 0
    w.active_label = 6
    w.track_request = {"op": "noop", "n": 7}  # unknown op: ignored by Python
    _open(page, serve(w))
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("m")
    page.mouse.click(*_client_xy(page, 10, 10))
    assert _get(page, "track_request")["n"] == 8


def test_labels_rev_reloads_slice_with_unchanged_bytes(page, serve):
    """A ``labels_rev`` change reloads ``labels_to_js`` even if its bytes did not change.

    Strategy: paint a stroke (local only), then bump ``labels_rev`` without
    changing ``labels_to_js`` (Python rewrote the slice to exactly what it last
    sent), then paint a second stroke elsewhere.
    Expected outcome: the second message holds the second stroke but not the
    first (the browser reloaded Python's slice instead of keeping stale pixels).
    """
    w, _ = _widget3d()
    w.auto_fill = False
    _open(page, serve(w))
    _stroke(page, [(2, 2), (8, 2)])
    _, lab = _last_labels(page)
    assert lab[2, 2:9].all()
    page.evaluate("window.mockModel.set('labels_rev', 1)")
    _stroke(page, [(2, 38), (8, 38)])
    _, lab = _last_labels(page)
    assert lab[38, 2:9].all() and not lab[2, 2:9].any()


def test_label_input_is_clamped_to_uint16(page, serve):
    """Typing an id above 65535 sets 65535 (uint16 painting would wrap larger ids)."""
    w, _ = _widget3d()
    _open(page, serve(w))
    page.locator("input.lbl-label").fill("70000")
    page.locator("input.lbl-label").dispatch_event("change")
    assert _get(page, "active_label") == 65535


# ------------------------------------------------- sparse annotation: background, delete
def test_background_brush_paints_open_scribbles_with_reserved_id(page, serve):
    """The background brush (``g``) paints 65535 as an open scribble, never filled, in a hatched grey.

    Strategy: ``background=True``; press ``g`` and draw the same closed square
    that the cell brush would fill; read the label canvas.
    Expected outcome: the stroke pixels are 65535 and the interior stays 0
    (no fill, although ``auto_fill`` is on); Python applies the message
    without advancing the active id; background pixels are drawn grey
    (r == g == b) and opaque enough to see; ``g`` does nothing without
    ``background``.
    """
    w = _widget(background=True)
    assert w.auto_fill is True
    _open(page, serve(w))
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("g")
    assert _get(page, "tool") == "background"
    square = [(10, 10), (30, 10), (30, 30), (10, 30), (10, 10)]
    _stroke(page, square)
    _, lab = _last_labels(page)
    assert lab[10, 20] == 65535 and lab[30, 30] == 65535
    assert lab[20, 20] == 0, "background strokes are not closed / filled"
    assert set(np.unique(lab).tolist()) == {0, 65535}
    active = w.active_label
    w.labels_from_js = base64.b64decode(page.evaluate("window.lastLabelsB64()"))
    assert w.active_label == active
    assert w.counts()["background_px"] == int((lab == 65535).sum())
    rgba = page.evaluate(
        """() => { const c = document.querySelector('canvas.lbl-lab');
        return Array.from(c.getContext('2d').getImageData(20, 10, 1, 1).data); }"""
    )
    assert rgba[0] == rgba[1] == rgba[2] and rgba[3] >= 140, rgba
    page.locator("input.lbl-display").check()
    rgba = page.evaluate(
        """() => { const c = document.querySelector('canvas.lbl-lab');
        return Array.from(c.getContext('2d').getImageData(20, 10, 1, 1).data); }"""
    )
    assert rgba[3] > 0, "background stays visible in outline mode"
    assert page.locator('button[data-tool="background"]').is_visible()

    w2 = _widget()
    _open(page, serve(w2))
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("g")
    assert _get(page, "tool") == "brush"
    assert not page.locator('button[data-tool="background"]').is_visible()


def test_delete_tool_requests_slice_or_all_slices_and_undo_routes_to_python(page, serve):
    """``x`` arms delete: click -> delete on this slice, shift+click -> all slices; ctrl+z undoes in Python.

    Strategy: 3-slice volume (id 4 on z=0); on z=0 press ``x``, click the
    mask, apply the request in Python; mirror ``track_undo_ids``; ctrl+z;
    then shift+click the mask.
    Expected outcome: the first request is ``{op: delete, id: 4, z: 0}`` and
    removes id 4; ctrl+z sends the undo for that serial, which restores it;
    shift+click sends ``z: null`` (all slices). Clicking unannotated pixels
    sends nothing.
    """
    w, lab = _widget3d()
    w.z = 0
    _open(page, serve(w))
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("x")
    assert _get(page, "tool") == "delete"
    page.mouse.click(*_client_xy(page, 30, 30))  # unannotated on z=0
    assert not _get(page, "track_request")
    page.mouse.click(*_client_xy(page, 10, 10))
    req = _get(page, "track_request")
    assert {k: req[k] for k in ("op", "id", "z")} == {"op": "delete", "id": 4, "z": 0}
    w.track_request = req
    assert not (w.labels == 4).any()
    page.evaluate(f"window.mockModel.set('track_undo_ids', {w.track_undo_ids})")
    page.keyboard.press("Control+z")
    req = _get(page, "track_request")
    assert req["op"] == "undo" and req["serial"] == w.track_undo_ids[-1]
    w.track_request = req
    np.testing.assert_array_equal(w.labels, lab)
    page.keyboard.down("Shift")
    page.mouse.click(*_client_xy(page, 10, 10))
    page.keyboard.up("Shift")
    req = _get(page, "track_request")
    assert req["op"] == "delete" and req["id"] == 4 and req["z"] is None


def test_background_is_not_merged_split_or_picked_as_active_id(page, serve):
    """Clicking background with merge / split is refused locally; the picker arms the background brush."""
    init = np.zeros((H, W), np.uint32)
    init[0:5, :] = 65535
    init[20:25, 20:25] = 3
    w = _widget(labels=init, background=True)
    _open(page, serve(w))
    page.locator(".lbl-viewport").focus()
    active = _get(page, "active_label")
    page.keyboard.press("m")
    page.mouse.click(*_client_xy(page, 10, 2))
    assert not _get(page, "track_request")
    assert "annotated background" in page.locator(".lbl-status").inner_text()
    page.keyboard.press("p")
    page.mouse.click(*_client_xy(page, 10, 2))
    assert _get(page, "tool") == "background" and _get(page, "active_label") == active
    page.locator("input.lbl-label").fill("70000")
    page.locator("input.lbl-label").dispatch_event("change")
    assert _get(page, "active_label") == 65534, "the background id cannot be typed in as a cell id"


def test_counts_readout_shows_python_counts(page, serve):
    """The counts row shows ``counts_text`` and follows its changes."""
    init = np.zeros((H, W), np.uint32)
    init[0:2, :] = 65535
    init[20:25, 20:25] = 3
    w = _widget(labels=init, background=True)
    _open(page, serve(w))
    assert page.locator(".lbl-counts").inner_text() == w.counts_text
    assert "1 cell, 80 bg px, 105 annotated px" in w.counts_text
    page.evaluate("window.mockModel.set('counts_text', 'x')")
    assert page.locator(".lbl-counts").inner_text() == "x"


def _lab_rgba(page, x, y):
    return page.evaluate(
        f"""() => Array.from(document.querySelector('canvas.lbl-lab').getContext('2d').getImageData({x}, {y}, 1, 1).data)"""
    )


def test_outlined_display_draws_coloured_boundary_over_black_border(page, serve):
    """Outlined mode: id-4 square (5:15) gets a coloured edge, black band outside it, faint interior; key ``o`` toggles."""
    w, _ = _widget3d(display="outlined", outline_px=1, outline_border_px=2)
    w.z = 0
    _open(page, serve(w))
    edge = _lab_rgba(page, 5, 10)
    assert edge[3] == 255 and max(edge[:3]) > 0, edge
    border = _lab_rgba(page, 4, 10)
    assert border[:3] == [0, 0, 0] and border[3] == 255, border
    assert _lab_rgba(page, 2, 10)[3] == 0, "nothing beyond the border band"
    inner = _lab_rgba(page, 10, 10)
    assert 0 < inner[3] < 60, "interior only faintly tinted"
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("o")
    assert _get(page, "display") == "filled"
    assert _lab_rgba(page, 10, 10)[3] > 60
    page.keyboard.press("o")
    assert _get(page, "display") == "outlined"


def _viewport_png(page):
    return page.locator(".lbl-viewport").screenshot()


def test_labels_toggle_hides_the_labels_layer_and_refuses_blind_edits(page, serve):
    """``show_labels`` (box ``labels``, key ``v``) hides labels, background hatching and z±1 outlines.

    Strategy: ``background=True`` 3D widget at opacity 0 with z±1 outlines on
    and a background scribble on the shown slice (hatching is drawn at alpha
    >= 140 whatever the opacity, so the opacity slider cannot hide it).
    Screenshot the viewport (a) as rendered, (b) after ``v``, (c) with the
    label canvases removed (image only), (d) after ``v`` again. While hidden,
    draw a stroke, then pick an id.
    Expected outcome: (+) b == c (nothing of the labels reaches the screen)
    and d == a (showing again restores the same pixels without a redraw);
    (−) a != c (the control: labels are visible when shown). The stroke is
    refused (no labels sent, the readout says why) while the picker still
    sets the active id; the box mirrors the model; a Python-side change of
    ``show_labels`` hides / shows the layer too; ``v`` during a stroke is
    ignored.
    """
    w, lab = _widget3d(background=True, show_adjacent=True, opacity=0.0)
    w.set_labels(np.where(np.arange(W)[None, None, :] == 2, 65535, lab).astype(np.uint32))
    _open(page, serve(w))
    box = page.locator("input.lbl-show_labels")
    assert box.is_checked()
    shown = _viewport_png(page)
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("v")
    assert _get(page, "show_labels") is False and not box.is_checked()
    vis = page.evaluate("['lbl-lab', 'lbl-adj'].map((c) => document.querySelector('canvas.' + c).style.visibility)")
    assert vis == ["hidden", "hidden"]
    hidden = _viewport_png(page)
    page.evaluate("for (const c of ['lbl-lab', 'lbl-adj']) document.querySelector('canvas.' + c).style.display = 'none'")
    image_only = _viewport_png(page)
    page.evaluate("for (const c of ['lbl-lab', 'lbl-adj']) document.querySelector('canvas.' + c).style.display = ''")
    assert shown != image_only, "control: the labels (hatched background, masks, z±1 outlines) are on screen"
    assert hidden == image_only, "hidden labels leave only the image on screen"

    _stroke(page, [(10, 10), (30, 10), (30, 30), (10, 30), (10, 10)])
    assert page.evaluate("window.lastLabelsB64()") is None, "no edit while the labels are hidden"
    assert "labels hidden (v): edits refused" in page.locator(".lbl-status").text_content()
    page.keyboard.press("p")
    page.mouse.click(*_client_xy(page, 30, 30))
    assert _get(page, "active_label") == 6, "the picker works on hidden labels"

    page.keyboard.press("v")
    assert _get(page, "show_labels") is True and box.is_checked()
    assert _viewport_png(page) == shown
    box.uncheck()
    assert _get(page, "show_labels") is False
    page.evaluate("window.mockModel.set('show_labels', true)")
    assert box.is_checked()
    assert page.evaluate("document.querySelector('canvas.lbl-lab').style.visibility") == ""
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("b")
    assert _get(page, "tool") == "brush"
    page.mouse.move(*_client_xy(page, 20, 2))
    page.mouse.down()
    page.keyboard.press("v")
    assert _get(page, "show_labels") is True, "v is ignored mid-stroke (the rest would be painted blind)"
    page.mouse.move(*_client_xy(page, 20, 4), steps=4)
    page.mouse.up()
    _, sent = _last_labels(page)
    assert sent[3, 20] != 0, "edits work again once the labels are shown"


def test_labels_row_in_channel_panel_shares_show_labels_and_opacity(page, serve):
    """The channel panel's ``labels`` row is the labels layer: its box is ``show_labels``, its α is ``opacity``.

    Strategy: two 2D stacks with a mask on stack 0. Uncheck the row's box,
    then press ``v``, then click the toolbar box, then set ``show_labels``
    from Python (mirrored into the page); after each step read the row box,
    the toolbar box, the model and the label canvas' visibility. While
    hidden via the row, draw a stroke. Move the row's α slider, then the
    toolbar α, then set ``opacity`` from Python. Switch stack while hidden.
    Expected outcome: the row box, the toolbar box and ``show_labels`` agree
    after every step whichever control acted, and the label canvas is
    hidden exactly when ``show_labels`` is False; the stroke is refused (no
    label message); both α sliders show the one ``opacity`` value (no second
    opacity); the row is the last panel row, after the image channels, and
    the hidden state survives a stack switch.
    """
    img = np.random.default_rng(6).random((2, H, W)).astype(np.float32)
    lab = np.zeros((H, W), np.uint32)
    lab[5:15, 5:15] = 3
    w = LabelAnnotator([img, img.copy()], axes="CYX", labels=[lab, None], brush_radius=0)
    w.auto_fill = False
    _open(page, serve(w))
    names = page.evaluate("[...document.querySelectorAll('.lbl-channels .lbl-chan .lbl-cname')].map((e) => e.textContent)")
    assert names == ["ch0", "ch1", "labels"], "one row per image channel, then the labels row"
    row, bar = page.locator("input.lbl-labels-vis"), page.locator("input.lbl-show_labels")

    def state():
        canvas = page.evaluate("document.querySelector('canvas.lbl-lab').style.visibility")
        return _get(page, "show_labels"), row.is_checked(), bar.is_checked(), canvas != "hidden"

    assert state() == (True, True, True, True)
    row.uncheck()
    assert state() == (False, False, False, False)
    _stroke(page, [(20, 20), (25, 20)])
    assert page.evaluate("window.lastLabelsB64()") is None, "no edit while hidden via the row"
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("v")
    assert state() == (True, True, True, True)
    bar.uncheck()
    assert state() == (False, False, False, False)
    w.show_labels = True
    _push(page, w, ["show_labels"])
    assert state() == (True, True, True, True)

    op_row, op_bar = page.locator("input.lbl-labels-opacity"), page.locator("input.lbl-opacity")
    op_row.fill("20")  # sets the value and fires input
    assert _get(page, "opacity") == pytest.approx(0.2) and op_bar.input_value() == "20"
    op_bar.fill("70")
    assert _get(page, "opacity") == pytest.approx(0.7) and op_row.input_value() == "70"
    w.opacity = 0.35
    _push(page, w, ["opacity"])
    assert op_row.input_value() == op_bar.input_value() == "35"
    assert page.locator(".lbl-chan-labels .lbl-val").inner_text() == "0.35"

    row.uncheck()
    w.show_labels = False
    w.stack = 1
    _push(page, w, _STACK_SWITCH)
    assert state() == (False, False, False, False), "the hidden state survives a stack switch"
    row.check()
    assert state() == (True, True, True, True)


def test_stack_keys_and_z_buttons(page, serve):
    """PageDown/PageUp step ``stack`` (wrapping); the z ‹ › buttons step ``z``."""
    img = np.random.default_rng(2).random((3, H, W)).astype(np.float32)
    w = LabelAnnotator([img, img.copy()], axes="ZYX", stack_names=["a", "b"])
    _open(page, serve(w))
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("PageDown")
    assert _get(page, "stack") == 1
    page.keyboard.press("PageDown")
    assert _get(page, "stack") == 0
    z0 = _get(page, "z")
    page.locator(".lbl-zrow .lbl-step").nth(3).click()  # z ›
    assert _get(page, "z") == min(z0 + 1, 2)


# ------------------------------------------------- review fixes (2026-11-25)
# what Python changes on a stack switch (``_on_stack``) and on ``set_labels``
_STACK_SWITCH = ["stack", "shape_zyx", "track_undo_ids", "z", "image_to_js", "labels_to_js",
                 "labels_prev_to_js", "labels_next_to_js", "labels_rev", "undo_epoch", "active_label"]
_SET_LABELS = ["track_undo_ids", "labels_to_js", "labels_prev_to_js", "labels_next_to_js", "labels_rev",
               "undo_epoch", "active_label"]
_TRACK_OP = ["track_undo_ids", "labels_to_js", "labels_prev_to_js", "labels_next_to_js", "labels_rev"]


def _push(page, w, names):
    """Mirror the Python traits ``names`` into the page's mock model, one ``set`` (and change event) each, in order.

    Hosts deliver the traits of one Python update in no fixed order (marimo
    emits one change per key), so tests pass several orders. Names the widget
    does not have are skipped.
    """
    st = json.loads(_state_json(w))
    for n in names:
        if n in st:
            page.evaluate(
                "([k, v]) => window.mockModel.set(k, (v && v.__b64__ !== undefined) ? window.b64ToDataView(v.__b64__) : v)",
                [n, st[n]],
            )


def _apply_last(page, w):
    """Apply the page's last ``labels_from_js`` message to the Python widget (as the host would)."""
    w.labels_from_js = base64.b64decode(page.evaluate("window.lastLabelsB64()"))


@pytest.mark.parametrize("epoch_first", [False, True])
def test_undo_after_stack_switch_does_not_restore_the_other_stack(page, serve, epoch_first):
    """ctrl+z after PageDown must not write the previous stack's slice into the shown stack (R4-01).

    Strategy: two 2D stacks (z is always 0); stack 1 holds a 100-px mask with
    id 5. Paint a stroke on stack 0 and apply it in Python, switch Python to
    stack 1 and mirror its traits into the page (``undo_epoch`` last or
    first), then press ctrl+z.
    Expected outcome: nothing is sent (the only snapshot belongs to stack 0),
    the status says there is nothing to undo, and the page still shows the
    id-5 mask. Before the fix ctrl+z sent stack 0's empty slice, which
    Python wrote into stack 1 and erased the mask.
    """
    img = np.random.default_rng(3).random((H, W)).astype(np.float32)
    lab1 = np.zeros((H, W), np.uint32)
    lab1[10:20, 10:20] = 5
    w = LabelAnnotator([img, img.copy()], labels=[None, lab1], brush_radius=0)
    w.auto_fill = False
    _open(page, serve(w))
    _stroke(page, [(5, 30), (35, 30)])
    _apply_last(page, w)
    sent = page.evaluate("window.lastLabelsB64()")
    w.stack = 1
    order = ["undo_epoch"] + [n for n in _STACK_SWITCH if n != "undo_epoch"] if epoch_first else _STACK_SWITCH
    _push(page, w, order)
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("Control+z")
    assert page.evaluate("window.lastLabelsB64()") == sent, "undo sent another stack's slice"
    assert "nothing to undo" in page.locator(".lbl-status").inner_text()
    assert (w.stack_labels[1] == 5).sum() == 100
    _stroke(page, [(5, 2), (8, 2)])  # the page still holds stack 1's mask
    z, lab = _last_labels(page)
    assert z == 0 and (lab == 5).sum() == 100 and lab[2, 5:9].all()


def test_undo_right_after_pagedown_does_not_send_the_previous_stack(page, serve):
    """ctrl+z after PageDown, before Python has answered the switch, sends nothing (R4-01).

    Strategy: two 2D stacks; stack 1 holds a 100-px mask with id 5. Paint a
    stroke on stack 0 and apply it in Python, press PageDown (the page's
    ``stack`` becomes 1, Python's answer is still in flight, e.g. busy kernel)
    and press ctrl+z at once. Then Python switches.
    Expected outcome: ctrl+z sends no label message (Python, which applies
    messages after the switch, would write the stack-0 snapshot into stack 1)
    and says there is nothing to undo; stack 1 keeps its mask. Negative
    control: the same ctrl+z without PageDown still undoes the stroke.
    """
    img = np.random.default_rng(3).random((H, W)).astype(np.float32)
    lab1 = np.zeros((H, W), np.uint32)
    lab1[10:20, 10:20] = 5
    w = LabelAnnotator([img, img.copy()], labels=[None, lab1], brush_radius=0)
    w.auto_fill = False
    _open(page, serve(w))
    _stroke(page, [(5, 30), (35, 30)])
    _apply_last(page, w)
    sent = page.evaluate("window.lastLabelsB64()")
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("PageDown")
    assert _get(page, "stack") == 1
    page.keyboard.press("Control+z")
    assert page.evaluate("window.lastLabelsB64()") == sent, "undo sent stack 0's slice after PageDown"
    assert "nothing to undo" in page.locator(".lbl-status").inner_text()
    w.stack = 1
    assert (w.stack_labels[1] == 5).sum() == 100

    w2 = LabelAnnotator([img, img.copy()], labels=[None, lab1], brush_radius=0)
    w2.auto_fill = False
    _open(page, serve(w2))
    _stroke(page, [(5, 30), (35, 30)])
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("Control+z")
    z, lab = _last_labels(page)
    assert z == 0 and not lab.any(), "negative control: ctrl+z undoes the stroke"


@pytest.mark.parametrize("via", ["button", "PageDown", "select"])
def test_click_right_after_a_stack_switch_is_not_written_into_the_new_stack(page, serve, via):
    """A click between a stack request and the new slice's arrival edits nothing (R4-01).

    Strategy: the reported case: stack 0 has 1 z, stack 1 has 2 z and its
    saved z is 1. Paint a stroke on stack 0 and apply it; request the next
    stack (toolbar ›, PageDown or the stack selector) and click on the image
    at once, before Python's answer. Then Python switches and receives
    whatever the page sent (as a kernel would, in that order); then the page
    receives the switch and a stroke is painted on the new slice.
    Expected outcome: the early click sends nothing and the status says the
    stack is loading (before the fix the page sent stack 0's slice plus the
    dot, and Python wrote it into stack 1's z0); stack 1 stays empty and
    stack 0 keeps its stroke; once the new slice has arrived, painting works
    again and lands on stack 1 at z=1 only.
    """
    rng = np.random.default_rng(5)
    a = rng.random((1, H, W)).astype(np.float32)
    b = rng.random((2, H, W)).astype(np.float32)
    w = LabelAnnotator([a, b], axes="ZYX", stack_names=["s0", "s1"], brush_radius=0)
    w.auto_fill = False
    w.stack, w.z, w.stack = 1, 1, 0  # stack 1 remembers z=1
    _open(page, serve(w))
    _stroke(page, [(5, 30), (35, 30)])
    _apply_last(page, w)
    first = w.stack_labels[0].copy()
    sent = page.evaluate("window.lastLabelsB64()")
    if via == "button":
        page.locator(".lbl-zrow .lbl-step").nth(1).click()  # stack ›
    elif via == "PageDown":
        page.locator(".lbl-viewport").focus()
        page.keyboard.press("PageDown")
    else:
        page.locator(".lbl-stack").select_option("1")
    assert _get(page, "stack") == 1
    _stroke(page, [(20, 20), (20, 20)])
    w.stack = 1
    if page.evaluate("window.lastLabelsB64()") != sent:
        _apply_last(page, w)  # the host delivers the page's edit after the switch
    assert not w.stack_labels[1].any(), "the early click wrote into stack 1"
    np.testing.assert_array_equal(w.stack_labels[0], first)
    assert page.evaluate("window.lastLabelsB64()") == sent, "the early click sent a label message"
    assert "loading" in page.locator(".lbl-status").inner_text()
    _push(page, w, _STACK_SWITCH)
    assert "loading" not in page.locator(".lbl-status").inner_text()
    _stroke(page, [(20, 20), (20, 20)])
    _apply_last(page, w)
    assert w.z == 1 and w.labels[1, 20, 20] and w.labels[1].sum() == w.labels[1, 20, 20]
    assert not w.labels[0].any()


def test_undo_after_set_labels_does_not_revert_it(page, serve):
    """ctrl+z after ``set_labels`` must not restore a slice snapshot taken before it (R4-01).

    Strategy: paint a stroke and apply it in Python, then ``set_labels`` fills
    the slice with id 3 and the page receives Python's update; press ctrl+z.
    Expected outcome: nothing is sent and the page keeps showing id 3 (the
    snapshot predates ``set_labels``, whose docstring promises only to clear
    the track undo history; reverting the replacement on one slice is wrong).
    """
    w = _widget()
    w.auto_fill = False
    _open(page, serve(w))
    _stroke(page, [(5, 20), (35, 20)])
    _apply_last(page, w)
    sent = page.evaluate("window.lastLabelsB64()")
    w.set_labels(np.full((H, W), 3, np.uint32))
    _push(page, w, _SET_LABELS)
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("Control+z")
    assert page.evaluate("window.lastLabelsB64()") == sent
    assert (w.labels == 3).all()


@pytest.mark.parametrize("ids_first", [False, True])
def test_track_undo_routes_to_python_on_every_stack(page, serve, ids_first):
    """Track ops on a second stack, and on the first after a round trip, stay undoable from the page (R4-02).

    Strategy: two 3D stacks with id 4 on z=0 and id 6 on z=1. On stack 0
    merge 4 -> 6 (Python), mirror the result; switch to stack 1 (traits in
    two orders) and merge there; ctrl+z; apply the request; switch back to
    stack 0; ctrl+z again.
    Expected outcome: each ctrl+z sends ``{op: undo, serial}`` for the shown
    stack's own last op and Python restores that stack exactly. Before the
    fix stack 1's first op reused serial 1, which the page had already seen,
    so it got no undo marker; and the round trip dropped stack 0's markers.
    """
    _, lab = _widget3d()
    img = np.random.default_rng(1).random((3, H, W)).astype(np.float32)
    w = LabelAnnotator([img, img.copy()], axes="ZYX", labels=[lab, lab.copy()], brush_radius=0)
    _open(page, serve(w))
    page.locator(".lbl-viewport").focus()
    switch = (["track_undo_ids"] + [n for n in _STACK_SWITCH if n != "track_undo_ids"]) if ids_first else _STACK_SWITCH
    assert w.merge_ids(4, 6)
    _push(page, w, _TRACK_OP)
    w.stack = 1
    _push(page, w, switch)
    assert w.merge_ids(4, 6)
    _push(page, w, _TRACK_OP)
    page.keyboard.press("Control+z")
    req = _get(page, "track_request")
    assert req.get("op") == "undo" and req["serial"] == w.track_undo_ids[-1]
    w.track_request = req
    np.testing.assert_array_equal(w.labels, lab)
    _push(page, w, _TRACK_OP)
    w.stack = 0
    _push(page, w, switch)
    page.keyboard.press("Control+z")
    req = _get(page, "track_request")
    assert req.get("op") == "undo" and req["serial"] == w.track_undo_ids[-1]
    w.track_request = req
    np.testing.assert_array_equal(w.labels, lab)


def _client_xy_in(page, view, x, y):
    r = page.evaluate(
        f"(() => {{ const b = document.querySelectorAll('canvas.lbl-img')[{view}].getBoundingClientRect();"
        " return [b.left, b.top, b.width, b.height]; })()"
    )
    return r[0] + (x + 0.5) * r[2] / W, r[1] + (y + 0.5) * r[3] / H


def _stroke_in(page, view, pts):
    page.mouse.move(*_client_xy_in(page, view, *pts[0]))
    page.mouse.down()
    for p in pts[1:]:
        page.mouse.move(*_client_xy_in(page, view, *p), steps=4)
    page.mouse.up()


def test_second_view_adopts_strokes_of_the_first(page, serve):
    """Two views of one model must not overwrite each other's strokes (R4-03).

    Strategy: render a second view of the same mock model next to the first
    (JupyterLab "new view for output", the widget displayed twice); paint row
    2 in view 1, then row 30 in view 2.
    Expected outcome: view 2's message holds both strokes (it adopted view
    1's message instead of sending its stale copy, which erased row 2 in
    Python), and view 1 shows view 2's stroke too.
    """
    page.set_viewport_size({"width": 1400, "height": 900})
    w = _widget()
    w.auto_fill = False
    _open(page, serve(w))
    page.evaluate(
        """() => { const box = document.createElement('div'), d = document.createElement('div');
        box.style.cssText = 'position:absolute; left:680px; top:0; width:630px';
        box.appendChild(d); document.body.appendChild(box);
        window.widget.render({ model: window.mockModel, el: d }); }"""
    )
    page.wait_for_function(
        """() => { const c = document.querySelectorAll('canvas.lbl-img');
        return c.length === 2 && c[1].width === 40 && document.querySelectorAll('.lbl-stage')[1].style.transform.includes('scale('); }"""
    )
    _stroke_in(page, 0, [(2, 2), (10, 2)])
    _stroke_in(page, 1, [(2, 30), (10, 30)])
    _, lab = _last_labels(page)
    assert lab[2, 2:11].all() and lab[30, 2:11].all(), "view 2 sent a stale slice without view 1's stroke"
    _stroke_in(page, 0, [(20, 20), (20, 20)])
    _, lab = _last_labels(page)
    assert lab[2, 2:11].all() and lab[30, 2:11].all() and lab[20, 20]


def test_view_rendered_after_strokes_resyncs_before_painting(page, serve):
    """A view rendered after strokes (page reload, re-display) asks Python for the current slice (R4-03).

    Strategy: apply a stroke on row 2 in Python (painted in an earlier view;
    Python does not echo strokes, so ``labels_to_js`` is stale), open a new
    page from the widget state, hand the page's ``labels_resync`` request to
    Python and mirror Python's answer; then paint row 30.
    Expected outcome: the page requested a resync, Python re-sent the slice,
    and the new stroke's message keeps row 2 (before the fix it was sent
    without it and Python lost the earlier stroke).
    """
    w = _widget()
    w.auto_fill = False
    edit = np.zeros((H, W), np.uint16)
    edit[2, 2:11] = 1
    w.labels_from_js = encode_label_slice(edit, 0)
    _open(page, serve(w))
    req = _get(page, "labels_resync")
    assert req, "the view did not ask Python to resync"
    w.labels_resync = req
    _push(page, w, ["labels_to_js", "labels_prev_to_js", "labels_next_to_js", "labels_rev"])
    _stroke(page, [(2, 30), (10, 30)])
    _apply_last(page, w)
    assert w.labels[2, 2:11].all() and w.labels[30, 2:11].all()


def test_z_and_stack_keys_are_ignored_while_painting(page, serve):
    """ArrowUp/Down, Alt+arrows and PageUp/Down do nothing during a drag (R4-05).

    Strategy: 3D widget at z=1; press the mouse on row 5, drag, press each
    navigation key, drag further and release.
    Expected outcome: ``z`` stays 1 and the whole stroke is sent for z=1.
    Afterwards ArrowUp steps z again (negative control).
    """
    w, _ = _widget3d()
    w.auto_fill = False
    _open(page, serve(w))
    page.locator(".lbl-viewport").focus()
    page.mouse.move(*_client_xy(page, 2, 5))
    page.mouse.down()
    page.mouse.move(*_client_xy(page, 15, 5), steps=4)
    for key in ("ArrowUp", "ArrowDown", "Alt+ArrowRight", "PageDown"):
        page.keyboard.press(key)
        assert _get(page, "z") == 1, key
    page.mouse.move(*_client_xy(page, 30, 5), steps=4)
    page.mouse.up()
    z, lab = _last_labels(page)
    assert z == 1 and lab[5, 2:31].all()
    page.keyboard.press("ArrowUp")
    assert _get(page, "z") == 2


def test_slice_replaced_mid_stroke_cancels_the_stroke(page, serve):
    """A slice reload from Python during a drag cancels the stroke instead of splitting it (R4-05).

    Strategy: 3D widget at z=1; start a drag on row 5, then Python moves to
    z=2 (traits mirrored into the page), continue the drag and release; then
    paint a dot. Repeat with a same-slice reload (``labels_rev`` bump) mid-drag.
    Expected outcome: no message carries the cancelled stroke (before the fix
    its first part was lost and the rest was sent as an edit of z=2); the
    status says it was cancelled; the following dot is sent for z=2 alone.
    """
    w, lab = _widget3d()
    w.auto_fill = False
    _open(page, serve(w))
    page.mouse.move(*_client_xy(page, 2, 5))
    page.mouse.down()
    page.mouse.move(*_client_xy(page, 15, 5), steps=4)
    w.z = 2
    _push(page, w, ["z", "image_to_js", "labels_to_js", "labels_prev_to_js", "labels_next_to_js"])
    assert "cancelled" in page.locator(".lbl-status").inner_text()  # before hovering overwrites it
    page.mouse.move(*_client_xy(page, 30, 5), steps=4)
    page.mouse.up()
    assert page.evaluate("window.lastLabelsB64()") is None
    _stroke(page, [(20, 38), (20, 38)])
    z, sent = _last_labels(page)
    assert z == 2 and not sent[5].any() and sent[38, 20] and sent.sum() == sent[38, 20]

    page.mouse.move(*_client_xy(page, 2, 5))
    page.mouse.down()
    page.mouse.move(*_client_xy(page, 15, 5), steps=4)
    before = page.evaluate("window.lastLabelsB64()")
    page.evaluate("window.mockModel.set('labels_rev', 5)")
    assert "cancelled" in page.locator(".lbl-status").inner_text()
    page.mouse.move(*_client_xy(page, 30, 5), steps=4)
    page.mouse.up()
    assert page.evaluate("window.lastLabelsB64()") == before


def test_view_cleanup_removes_window_listener_and_resize_observer(page, serve):
    """Removing a view must release its window ``resize`` listener and ResizeObserver (R4-18).

    Strategy: spy on ``window.add/removeEventListener`` and
    ``ResizeObserver.prototype.disconnect``, render a second view, call the
    cleanup function ``render`` returned.
    Expected outcome: the ``resize`` handler added by the view is removed and
    its observer disconnected (before the fix both kept every discarded view,
    with its image, labels and undo snapshots, alive).
    """
    w = _widget()
    _open(page, serve(w))
    out = page.evaluate(
        """() => {
        const added = [], removed = []; let disconnected = 0;
        const oa = window.addEventListener, orm = window.removeEventListener, od = ResizeObserver.prototype.disconnect;
        window.addEventListener = function (t, f, o) { if (t === 'resize') added.push(f); return oa.call(this, t, f, o); };
        window.removeEventListener = function (t, f, o) { if (t === 'resize') removed.push(f); return orm.call(this, t, f, o); };
        ResizeObserver.prototype.disconnect = function () { disconnected++; return od.call(this); };
        const d = document.createElement('div'); document.body.appendChild(d);
        const cleanup = window.widget.render({ model: window.mockModel, el: d });
        cleanup();
        window.addEventListener = oa; window.removeEventListener = orm; ResizeObserver.prototype.disconnect = od;
        return [added.length, removed.length, added[0] === removed[0], disconnected];
    }"""
    )
    assert out == [1, 1, True, 1]


# ------------------------------------------------- stage 2: channel controls, keys, wheel, paint cost
def _push_traits(page, w, names):
    """Copy Python traits into the mock model (what the host would sync), one ``set`` per trait."""
    for name in names:
        page.evaluate(f"window.mockModel.set({json.dumps(name)}, {json.dumps(getattr(w, name))})")


def test_channel_rows_follow_python_changes_in_data_units(page, serve):
    """Channel controls refresh in place on Python-side changes and work in data units (R4-20, R4-07).

    Strategy: a 2-channel 12-bit image; read the min/max sliders; change
    ``vmin``/``vmax``/``gamma``/``channel_colors``/``channel_visible`` in
    Python and push them to the page; then drag the first max slider with
    the keyboard (focus + ArrowLeft).
    Expected outcome: the sliders span the data (0..4095, step 1) and start
    at the default range; after the push every control shows the new value
    without the rows being rebuilt (the same DOM nodes; before, only the
    image re-composited and the controls stayed stale); ArrowLeft lowers
    ``vmax`` by one data unit (keyboard operable).
    """
    img = np.zeros((2, H, W), np.uint16)
    img[0] = np.arange(W) * 100
    img[1, ::2] = 4095
    w = LabelAnnotator(img, axes="CYX")
    _open(page, serve(w))
    rows = page.locator(".lbl-chan:not(.lbl-chan-labels)")  # image channels (the labels row is last)
    assert rows.count() == 2
    hi0 = page.locator("input.lbl-vmax").first
    assert hi0.get_attribute("max") == "3900" and hi0.get_attribute("step") == "1"
    assert float(hi0.input_value()) == w.vmax[0]
    page.evaluate("window.firstRow = document.querySelector('.lbl-chan')")
    w.vmin, w.vmax, w.gamma = [100.0, 0.0], [2000.0, 4095.0], [0.5, 1.0]
    w.channel_colors = ["#ff0000", w.channel_colors[1]]
    w.channel_visible = [True, False]
    _push_traits(page, w, ["vmin", "vmax", "gamma", "channel_colors", "channel_visible", "data_range"])
    assert page.evaluate("window.firstRow === document.querySelector('.lbl-chan')"), "rows are refreshed, not rebuilt"
    assert page.locator("input.lbl-vmin").first.input_value() == "100"
    assert hi0.input_value() == "2000"
    assert page.locator("input.lbl-gamma").first.input_value() == "50"
    assert page.locator(".lbl-chan input[type=color]").first.input_value() == "#ff0000"
    assert page.locator(".lbl-chan input[type=checkbox]").nth(1).is_checked() is False
    hi0.focus()
    page.keyboard.press("ArrowLeft")
    assert _get(page, "vmax")[0] == 1999


def test_dragging_a_range_slider_coalesces_model_updates(page, serve):
    """A slider drag sends a few vmin/vmax updates, not one per ``input`` event (R4-07, review fix).

    Strategy: a 12-bit image; fire 50 ``input`` events on the first max
    slider in one task (a fast drag; each update makes Python re-quantise
    and re-send the slice), then the closing ``change``; then a second drag
    on the min slider that ends without ``change``.
    Expected outcome: (+) the drag sends at most one update while it runs
    (it sent 50), the readout follows every step, and ``change`` sends the
    final value; (−) without ``change`` the final value still arrives after
    the throttle interval, and the min slider stays one step below max.
    """
    img = np.zeros((1, H, W), np.uint16)
    img[0] = np.arange(W) * 100
    w = LabelAnnotator(img, axes="CYX")
    _open(page, serve(w))
    res = page.evaluate(
        """() => {
            const hi = document.querySelector('input.lbl-vmax');
            const n0 = window.sent.length;
            for (let v = 3000; v > 2950; v--) { hi.value = String(v); hi.dispatchEvent(new Event('input')); }
            const during = window.sent.length - n0;
            const text = hi.parentElement.querySelector('.lbl-val').textContent;
            hi.dispatchEvent(new Event('change'));
            return [during, text, window.sent.length - n0, window.mockModel.get('vmax')[0]];
        }"""
    )
    assert res[0] <= 1 and res[1] == "2951"
    assert res[2] <= 2 and res[3] == 2951
    res = page.evaluate(
        """() => {
            const lo = document.querySelector('input.lbl-vmin');
            const n0 = window.sent.length;
            for (let v = 10; v < 3000; v += 10) { lo.value = String(v); lo.dispatchEvent(new Event('input')); }
            return window.sent.length - n0;
        }"""
    )
    assert res <= 1
    page.wait_for_function("window.mockModel.get('vmin')[0] === 2950")


def test_controls_have_accessible_names(page, serve):
    """Every input and select of the widget has an accessible name (R3-13).

    Strategy: render a 2-channel 3D widget with two stacks and list each
    input/select without an ``aria-label`` and outside a ``<label>``.
    Expected outcome: none (the channel sliders and toolbar boxes used to be
    announced without names).
    """
    img = np.zeros((2, 3, H, W), np.float32)
    w = LabelAnnotator([img, img], axes="CZYX")
    _open(page, serve(w))
    unnamed = page.evaluate(
        """() => [...document.querySelectorAll('#c input, #c select')]
            .filter((e) => !e.getAttribute('aria-label') && !e.closest('label'))
            .map((e) => e.className || e.type)"""
    )
    assert unnamed == []


def test_handled_keys_do_not_reach_the_host(page, serve):
    """Keys the widget handles stop at the viewport; others reach the host (D17, R4-06).

    Strategy: a document-level keydown listener (where JupyterLab's command
    mode listens) records keys while the focused viewport receives the
    annotator's single-letter keys, digits, brackets, arrows, PageDown and
    ctrl+z; then keys the widget does not handle (``q``, ctrl+s).
    Expected outcome (+): none of the handled keys reaches the document (they
    used to bubble: b, x, m, 0, ... are JupyterLab cell commands) and the
    viewport carries ``data-lm-suppress-shortcuts`` (Lumino skips shortcut
    matching inside it); the tools still switch. (−) unhandled keys and
    modified letters still reach the host.
    """
    w, _ = _widget3d()
    _open(page, serve(w))
    assert page.get_attribute(".lbl-viewport", "data-lm-suppress-shortcuts") is not None
    page.evaluate("window.hostKeys = []; document.addEventListener('keydown', (e) => window.hostKeys.push(e.key))")
    page.locator(".lbl-viewport").focus()
    for key in ("b", "x", "m", "s", "f", "e", "p", "o", "n", "0", "[", "]", "ArrowUp", "ArrowDown",
                "Alt+ArrowRight", "PageDown", "Control+z", "o", "v", "v"):
        page.keyboard.press(key)
    assert [k for k in page.evaluate("window.hostKeys") if k not in ("Control", "Alt", "Shift", "Meta")] == []
    assert _get(page, "tool") == "picker"
    page.evaluate("window.hostKeys = []")
    page.keyboard.press("q")
    page.keyboard.press("Control+s")
    assert page.evaluate("window.hostKeys") == ["q", "Control", "s"]


def _zoom(page):
    return page.evaluate("document.querySelector('.lbl-stage').style.transform")


def test_plain_wheel_zooms_only_after_the_viewport_is_focused(page, serve):
    """A plain wheel over an unfocused widget scrolls the page; zoom needs a click/focus or ctrl (D17, R4-16).

    Strategy: make the page taller than the window, put the pointer over the
    viewport while focus is elsewhere and turn the wheel; then the same with
    ctrl held; then focus the viewport and turn the plain wheel.
    Expected outcome: (−) unfocused plain wheel leaves the zoom alone and the
    page scrolls (the wheel used to always zoom: a scroll trap); (+) ctrl
    (trackpad pinch) zooms without focus; after focusing, the plain wheel
    zooms and does not scroll the page.
    """
    w = _widget()
    _open(page, serve(w))
    page.evaluate("document.body.appendChild(Object.assign(document.createElement('div'), {style: 'height: 3000px'}))")
    page.evaluate("document.activeElement && document.activeElement.blur()")
    page.mouse.move(*_client_xy(page, 20, 20))
    z0 = _zoom(page)
    page.mouse.wheel(0, 200)
    page.wait_for_timeout(200)
    assert _zoom(page) == z0, "unfocused plain wheel must not zoom"
    assert page.evaluate("window.scrollY") > 0, "the page scrolls"
    page.evaluate("window.scrollTo(0, 0)")
    page.mouse.move(*_client_xy(page, 20, 20))
    page.keyboard.down("Control")
    page.mouse.wheel(0, -200)
    page.keyboard.up("Control")
    z1 = _zoom(page)
    assert z1 != z0, "ctrl+wheel (pinch) zooms without focus"
    page.locator(".lbl-viewport").focus()
    y = page.evaluate("window.scrollY")
    page.mouse.move(*_client_xy(page, 20, 20))
    page.mouse.wheel(0, -200)
    page.wait_for_timeout(200)
    assert _zoom(page) != z1 and page.evaluate("window.scrollY") == y


_BIG = 2048


def _paint_latency(page, display):
    """Median ms per pointermove over 5 strokes of 30 moves on the big slice (handler time only)."""
    page.evaluate(f"window.mockModel.set('display', {json.dumps(display)})")
    page.evaluate(
        """() => {
        window.moveMs = [];
        let t0 = 0;
        window.addEventListener('pointermove', () => { t0 = performance.now(); }, true);
        window.addEventListener('pointermove', () => { window.moveMs.push(performance.now() - t0); });
    }"""
    )
    box = page.evaluate("(() => { const b = document.querySelector('canvas.lbl-img').getBoundingClientRect(); return [b.left, b.top, b.width, b.height]; })()")

    def at(x, y):
        return box[0] + (x + 0.5) * box[2] / _BIG, box[1] + (y + 0.5) * box[3] / _BIG

    runs = []
    for k in range(5):
        page.evaluate("window.moveMs = []")
        y = 300 + 300 * k
        page.mouse.move(*at(200, y))
        page.mouse.down()
        for i in range(1, 31):
            page.mouse.move(*at(200 + 20 * i, y + (i % 3)))
        page.mouse.up()
        ms = page.evaluate("window.moveMs")
        runs.append(float(np.median(ms)))
    return float(np.median(runs)), runs


def test_paint_latency_on_a_2048_slice_is_bounded(page, serve):
    """Painting redraws only the dirty rectangle, so a stroke on a 2048² slice stays interactive (R4-17).

    Strategy: a 2048 x 2048 two-channel slice with 400 masks, brush radius
    5; five strokes of 30 pointer moves each, timing the widget's
    pointermove handling in the page, in the filled and the outlined
    display. Then undo the last stroke and check the undo buffer size.
    Expected outcome: the median per-move time (median over the 5 runs,
    printed) is below a generous 10 ms in both displays (every move used to
    rebuild the whole 4-megapixel label image: 29 ms filled and 49 ms
    outlined per move here); the undo entry of a stroke holds only its bounding
    box (a few kB instead of a full 8 MB slice copy) and still restores it.
    """
    rng = np.random.default_rng(0)
    img = rng.random((2, _BIG, _BIG), dtype=np.float32)
    lab = np.zeros((_BIG, _BIG), np.uint32)
    for k in range(400):
        y, x = rng.integers(0, _BIG - 40, 2)
        lab[y:y + 30, x:x + 30] = k + 1
    w = LabelAnnotator(img, axes="CYX", labels=lab, brush_radius=5)
    w.auto_fill = False
    _open_big = serve(w)
    page.set_viewport_size({"width": 900, "height": 900})
    page.goto(_open_big)
    page.wait_for_function("window.ready === true")
    page.wait_for_function(f"document.querySelector('canvas.lbl-img').width === {_BIG}")
    page.wait_for_function("document.querySelector('.lbl-stage').style.transform.includes('scale(')")
    filled, runs_f = _paint_latency(page, "filled")
    outlined, runs_o = _paint_latency(page, "outlined")
    print(f"\npaint latency per move on a 2048^2 slice: filled {filled:.2f} ms {runs_f}, "
          f"outlined {outlined:.2f} ms {runs_o}")
    assert filled < 10 and outlined < 10
    nbytes = page.evaluate("document.getElementById('c').__lblDebug.undoBytes()")
    assert 0 < nbytes < 2 * _BIG * _BIG // 10, f"undo holds {nbytes} bytes for 10 strokes"
    before = _last_labels(page)[1]
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("Control+z")
    after = _last_labels(page)[1]
    changed = np.argwhere(before != after)
    assert changed.size
    assert changed[:, 0].min() >= 1490, "only the last stroke (y ~ 1500) was undone"


@pytest.mark.parametrize("display", ["filled", "outlined"])
def test_partial_redraw_matches_a_full_redraw(page, serve, display):
    """The dirty-rectangle redraw paints exactly what a full redraw would (R4-17).

    Strategy: masks next to each other, ``outline_px=3`` and a 2-px border
    (the widest stamp reach); paint and erase strokes that touch, split and
    cross them, then erase again and undo that; read the label canvas, then
    force a full redraw (re-set ``opacity``) and read it again.
    Expected outcome: identical RGBA everywhere (no stale outline or fill
    pixels left at the edge of the redrawn rectangles).
    """
    lab = np.zeros((H, W), np.uint32)
    lab[5:15, 5:15] = 1
    lab[5:15, 15:25] = 2
    lab[20:30, 8:30] = 3
    w = _widget(labels=lab)
    w.auto_fill = False
    w.display = display
    w.outline_px = 3
    w.outline_border_px = 2
    w.brush_radius = 1
    _open(page, serve(w))
    _stroke(page, [(2, 10), (35, 10)])
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("e")
    _stroke(page, [(20, 2), (20, 35)])
    _stroke(page, [(2, 25), (35, 25)])
    page.keyboard.press("Control+z")
    read = """() => { const c = document.querySelector('canvas.lbl-lab');
        return Array.from(c.getContext('2d').getImageData(0, 0, c.width, c.height).data); }"""
    partial = np.asarray(page.evaluate(read))
    page.evaluate("window.mockModel.set('opacity', window.mockModel.get('opacity'))")
    full = np.asarray(page.evaluate(read))
    assert (full.reshape(H, W, 4)[..., 3] > 0).any()
    np.testing.assert_array_equal(partial, full)


# ------------------------------------------------- samples mode (2026-12)
_Z_MOVE = ["z", "image_to_js", "labels_to_js", "labels_prev_to_js", "labels_next_to_js", "sample_name", "active_label"]


def _samples_widget(**kw):
    """Two samples on a 40x40 grid: 'big' (40x40, no padding) and 'small' (20x10 at y 10-29, x 15-24)."""
    rng = np.random.default_rng(10)
    big, small = rng.random((H, W)).astype(np.float32), rng.random((20, 10)).astype(np.float32)
    w = LabelAnnotator(samples=[big, small], sample_names=["big", "small"], brush_radius=0, **kw)
    assert w.sample_regions[1] == [10, 30, 15, 25]
    return w


def test_samples_padding_is_drawn_and_never_painted(page, serve):
    """In samples mode the padding is striped, clicks there are refused and strokes / fills are clipped.

    Strategy: show the 20x10 sample 'small' in its 40x40 slice. Read image
    canvas pixels in the padding and inside; put a brush dot and a fill
    click in the padding; draw a row across the whole slice (starting in
    the padding); then flood-fill the empty sample (fill of 0,
    which would flood the padding if it were not a wall).
    Expected outcome: padding pixels have the stripe colours, sample pixels
    do not; the brush dot labels nothing and the fill click is refused with
    a status naming the padding; the stroke's message labels only the 10 row
    pixels inside the sample; the fill labels the sample's rows above the
    stroke and nothing in the padding; Python stores both unchanged; the
    readout says "1 / 1: small" and the z±1 box is hidden.
    """
    w = _samples_widget(z=1)
    w.auto_fill = False
    _open(page, serve(w))
    px = page.evaluate("""([pts]) => { const c = document.querySelector('canvas.lbl-img').getContext('2d');
        return pts.map(([x, y]) => [...c.getImageData(x, y, 1, 1).data.slice(0, 3)]); }""", [[[2, 2], [5, 33], [20, 20]]])
    stripes = ([52, 40, 64], [24, 18, 32])
    assert px[0] in stripes and px[1] in stripes, "padding is drawn as stripes"
    assert px[2] not in stripes, "the sample itself shows the image"
    assert page.locator(".lbl-zrow .lbl-zlabel").inner_text() == "1 / 1: small"
    assert page.locator("input.lbl-show_adjacent").locator("xpath=..").is_hidden()

    _stroke(page, [(2, 2), (2, 2)])
    _, lab = _last_labels(page)
    assert not lab.any(), "a brush dot in the padding paints nothing"
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("f")
    page.mouse.click(*_client_xy(page, 2, 2))
    assert "fill refused: padding" in page.locator(".lbl-status").inner_text()
    page.keyboard.press("b")
    _stroke(page, [(0, 20), (39, 20)])  # starts in the padding: clipped, not refused
    z, lab = _last_labels(page)
    assert z == 1 and (lab != 0).sum() == 10 and lab[20, 15:25].all(), "the stroke is clipped to the sample"
    _apply_last(page, w)
    assert w.status == "" or "dropped" not in w.status
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("f")
    page.mouse.click(*_client_xy(page, 20, 12))
    z, lab = _last_labels(page)
    region = np.zeros((H, W), bool)
    region[10:30, 15:25] = True
    assert (lab[~region] == 0).all(), "the fill did not leak into the padding"
    # the stroke on row 20 walls off the lower half: rows 10-19 filled, 21-29 empty
    assert (lab[10:21, 15:25] != 0).all() and not lab[21:30].any()
    _apply_last(page, w)
    out = w.sample_labels[1]
    assert out.shape == (20, 10) and (out[:11] != 0).all() and not out[11:].any()
    assert not w.sample_labels[0].any()


def test_samples_slider_and_arrows_move_between_samples(page, serve):
    """ArrowUp / ArrowDown and the slider step through the samples; labels stay with their sample.

    Strategy: start on 'big' (z 0); ArrowUp, Python follows, paint a row on
    'small'; ArrowDown, Python follows, paint a row on 'big'; move the
    slider to 1 and back to 0.
    Expected outcome: ``z`` and the readout ("0 / 1: big", "1 / 1: small")
    follow each move, the label caption reads "sample", and each sample's
    ``sample_labels`` holds only its own stroke, with distinct ids.
    """
    w = _samples_widget()
    w.auto_fill = False
    _open(page, serve(w))
    zl = page.locator(".lbl-zrow .lbl-zlabel")
    assert _get(page, "z") == 0 and zl.inner_text() == "0 / 1: big"
    assert page.locator(".lbl-zrow .lbl-group").nth(1).inner_text().startswith("sample")
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("ArrowUp")
    assert _get(page, "z") == 1
    w.z = 1
    _push(page, w, _Z_MOVE)
    assert zl.inner_text() == "1 / 1: small" and w.sample_name == "small"
    _stroke(page, [(15, 15), (24, 15)])
    _apply_last(page, w)
    page.keyboard.press("ArrowDown")
    assert _get(page, "z") == 0
    w.z = 0
    _push(page, w, _Z_MOVE)
    _stroke(page, [(0, 2), (39, 2)])
    _apply_last(page, w)
    big, small = w.sample_labels
    assert (big != 0).sum() == 40 and big[2].all()
    assert (small != 0).sum() == 10 and small[5].all()
    assert set(np.unique(big)) & set(np.unique(small)) == {0}, "ids are unique across samples"
    page.locator("input.lbl-z").fill("1")
    assert _get(page, "z") == 1
    page.locator("input.lbl-z").fill("0")
    assert _get(page, "z") == 0


# ------------------------------------------- picker -> edit the picked id (2026-12-02)
def _pick_then_edit(page, w, x0, y0):
    """Pick the mask at pixel (x0, y0) with ``p``, mirror the pick into Python and switch to the brush; returns the picked id."""
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("p")
    page.mouse.click(*_client_xy(page, x0, y0))
    picked = _get(page, "active_label")
    w.active_label = picked  # the host mirrors the pick into Python
    page.keyboard.press("b")
    return picked


def _apply_and_mirror(page, w):
    """Apply the page's last edit in Python and mirror Python's ``active_label`` back, as a host would."""
    _apply_last(page, w)
    _push(page, w, ["active_label"])


@pytest.mark.parametrize("layout", ["stack", "stacks", "samples"])
def test_picked_id_is_edited_by_brush_fill_and_eraser(page, serve, layout):
    """After picking id N, brush, fill and eraser strokes edit N and the active id stays N.

    Strategy: a 40x40 slice with two touching masks, A (rows 10-19, x 10-19)
    and B (rows 10-19, x 20-29), plus a lone mask C, with the default toolbar
    (fill stroke on, overwrite off, keep label off). Layouts: one 2D stack;
    a list of two 2D stacks (shown: the second); samples mode with two
    samples whose ids are offset (sample 1's ids are past sample 0's, as the
    caller makes them unique), shown: sample 1. Pick A, then (1) brush a
    closed loop that starts inside A and bulges into empty pixels below it;
    (2) brush across A into B; (3) fill an empty region enclosed by A's
    extension; (4) erase a row of A. Python applies each edit and its
    active id is mirrored into the page. Then press ``n``.
    Expected outcome: the picked id is A's; (1) the bulge (stroke and its
    enclosed pixels) becomes A, A's own pixels stay A; (2) B's pixels stay B
    (overwrite off), the empty pixels on the stroke become A; (3) the fill
    is A; (4) the erased pixels are 0. After every step the active id is
    still A (no jump to a new id). ``n`` then gives a new id above every id
    in use, and ids stay unique across samples.
    """
    rng = np.random.default_rng(7)
    img = rng.random((H, W)).astype(np.float32)
    base = 0 if layout != "samples" else 50  # sample 1's ids follow sample 0's (offset by the caller)
    A, B, C = base + 1, base + 2, base + 3
    lab = np.zeros((H, W), np.uint32)
    lab[10:20, 10:20] = A
    lab[10:20, 20:30] = B
    lab[33:36, 33:36] = C
    if layout == "stack":
        w = LabelAnnotator(img, labels=lab, brush_radius=0)
    elif layout == "stacks":
        w = LabelAnnotator([img, img.copy()], labels=[np.zeros_like(lab), lab], stack=1, brush_radius=0)
    else:
        other = np.zeros((H, W), np.uint32)
        other[2:6, 2:6] = np.arange(1, 17).reshape(4, 4) + 33  # sample 0: ids 34..49
        w = LabelAnnotator(samples=[img.copy(), img], labels=[other, lab], z=1, brush_radius=0)
    assert w.auto_fill and not w.overwrite and w.auto_increment
    _open(page, serve(w))
    shown = {"stack": lambda: w.labels, "stacks": lambda: w.stack_labels[1], "samples": lambda: w.sample_labels[1]}[layout]
    picked = _pick_then_edit(page, w, 15, 15)
    assert picked == A, "the picker picks A"

    # (1) closed loop from inside A down into empty pixels and back
    _stroke(page, [(12, 17), (12, 24), (17, 24), (17, 17)])
    _apply_and_mirror(page, w)
    assert w.active_label == A and _get(page, "active_label") == A, "the active id stays the picked one"
    out = shown()
    assert (out[20:25, 12:18] == A).all(), "the bulge below A (stroke + enclosed pixels) becomes A"
    assert (out[10:20, 10:20] == A).all() and (out[10:20, 20:30] == B).all()

    # (2) a stroke across A into B: B is protected (overwrite off), empty pixels become A
    _stroke(page, [(15, 27), (25, 27), (25, 28)])
    _apply_and_mirror(page, w)
    out = shown()
    assert (out[10:20, 20:30] == B).all(), "overwrite off: B is not painted over"
    assert (out[27, 15:26] == A).all()
    assert w.active_label == A

    # (3) flood fill of the empty pocket between the bulge and the row-27 stroke
    page.keyboard.press("f")
    page.mouse.click(*_client_xy(page, 15, 26))
    _apply_and_mirror(page, w)
    out = shown()
    assert out[26, 15] == A and out[25, 18] == A
    assert w.active_label == A

    # (4) eraser across A's top row
    page.keyboard.press("e")
    _stroke(page, [(10, 10), (19, 10)])
    _apply_and_mirror(page, w)
    out = shown()
    assert not out[10, 10:20].any() and (out[11, 10:20] == A).all()
    assert w.active_label == A

    # n: a new id, above every id in use (unique across samples)
    page.keyboard.press("n")
    w.new_label_trigger = _get(page, "new_label_trigger")
    used = np.unique(np.concatenate([np.ravel(x) for x in (w.sample_labels if layout == "samples" else w.stack_labels)]))
    assert w.active_label == int(used.max()) + 1
    if layout == "samples":
        s0, s1 = (set(np.unique(x).tolist()) - {0} for x in w.sample_labels)
        assert not s0 & s1, "ids stay unique across samples"


def test_new_object_still_advances_the_active_id(page, serve):
    """A stroke that creates a new object still advances the active id (keep label off).

    Strategy: draw a closed square with the fresh active id, apply it in
    Python; then draw a stroke entirely over that new mask (nothing changes).
    Expected outcome: the square gets the fresh id and the active id advances
    to the next free one; the no-op stroke does not advance it again.
    """
    w = _widget()
    _open(page, serve(w))
    fresh = w.active_label
    _stroke(page, [(10, 10), (30, 10), (30, 30), (10, 30), (10, 10)])
    _apply_and_mirror(page, w)
    assert w.labels[20, 20] == fresh and w.active_label == fresh + 1
    _stroke(page, [(15, 15), (25, 15)])  # over the mask: overwrite off, nothing painted
    _apply_and_mirror(page, w)
    assert w.active_label == fresh + 1, "a stroke that changed nothing does not jump to another id"


@pytest.mark.parametrize("layout", ["stacks", "samples"])
def test_solo_circle_shows_one_channel_and_keeps_the_boxes(page, serve, layout):
    """A channel's solo circle shows that channel alone; the visibility boxes keep their state.

    Strategy: three uniform channels coloured red / green / blue with
    ``channel_visible=[True, False, True]``, as two stacks or as two 2D
    samples. Read the composited colour of an image pixel and the rows'
    classes after: clicking circle 0; clicking circle 1 (a channel whose
    box is unticked); unticking box 0 while solo is on; clicking circle 1
    again; setting ``solo_channel`` from Python; and (stacks) switching stack.
    Expected outcome: the pixel is magenta (red + blue) without solo, red
    with solo 0, green with solo 1 (solo shows a channel whatever its box),
    still green after unticking box 0 (which only edits ``channel_visible``),
    blue after the solo ends (box 0 now unticked) and blue again with solo 2
    from Python, across the stack switch too; ``channel_visible`` is changed
    only by the box; the solo row and only its circle are marked filled
    (``aria-pressed``), rows not drawn are dimmed; every circle stays clickable.
    """
    img = np.ones((3, H, W), np.float32)
    kw = dict(channel_names=["r", "g", "b"], channel_colors=["#ff0000", "#00ff00", "#0000ff"],
              channel_visible=[True, False, True])
    if layout == "stacks":
        w = LabelAnnotator([img, img.copy()], axes="CYX", **kw)
    else:
        w = LabelAnnotator([img, img[:, :20, :10].copy()], axes="SCYX", **kw)
        assert w.sample_regions
    _open(page, serve(w))
    circles = page.locator(".lbl-chan .lbl-solo")
    assert circles.count() == 3, "one circle per image channel (none on the labels row)"

    def view():
        px = page.evaluate("[...document.querySelector('canvas.lbl-img').getContext('2d').getImageData(20, 20, 1, 1).data.slice(0, 3)]")
        rows = page.evaluate("""[...document.querySelectorAll('.lbl-chan:not(.lbl-chan-labels)')].map((r) => [
            r.classList.contains('lbl-chan-solo'), r.classList.contains('lbl-chan-off'),
            r.querySelector('.lbl-solo').getAttribute('aria-pressed')])""")
        return px, _get(page, "solo_channel"), _get(page, "channel_visible"), rows

    off, solo, dim = [False, False, "false"], [True, False, "true"], [False, True, "false"]
    px, s, vis, rows = view()
    assert (px, s, vis) == ([255, 0, 255], None, [True, False, True])
    assert rows == [off, dim, off]
    circles.nth(0).click()
    px, s, vis, rows = view()
    assert (px, s, vis) == ([255, 0, 0], 0, [True, False, True])
    assert rows == [solo, dim, dim]
    circles.nth(1).click()
    px, s, vis, rows = view()
    assert (px, s, vis) == ([0, 255, 0], 1, [True, False, True]), "solo shows a channel whose box is unticked"
    assert rows == [dim, solo, dim]
    page.locator(".lbl-chan input[type=checkbox]").nth(0).uncheck()
    px, s, vis, rows = view()
    assert (px, s, vis) == ([0, 255, 0], 1, [False, False, True]), "a box edits channel_visible only"
    assert rows[0] == dim
    circles.nth(1).click()
    px, s, vis, rows = view()
    assert (px, s, vis) == ([0, 0, 255], None, [False, False, True]), "ending the solo restores the boxes"
    w.solo_channel = "b"
    _push(page, w, ["solo_channel"])
    px, s, _, rows = view()
    assert (px, s) == ([0, 0, 255], 2) and rows[2] == solo
    if layout == "stacks":
        w.stack = 1
        _push(page, w, _STACK_SWITCH)
        page.wait_for_function("document.querySelector('canvas.lbl-img').width === %d" % W)
        px, s, _, rows = view()
        assert (px, s) == ([0, 0, 255], 2) and rows[2] == solo, "the solo survives a stack switch"


# ------------------------------------------------------------- ortho mode (2026-12)
def _open_ortho(page, url):
    page.goto(url)
    page.wait_for_function("window.ready === true")
    page.wait_for_function(
        """() => {
            const cs = document.querySelectorAll('.lbl-panel canvas.lbl-img');
            const st = document.querySelector('.lbl-stage');
            return cs.length === 3 && [...cs].every((c) => c.getBoundingClientRect().width > 0)
                && st.style.transform.includes('scale(');
        }"""
    )


def _panel_rect(page, k):
    return page.evaluate(
        f"(() => {{ const r = document.querySelector('.lbl-panel[data-panel=\"{k}\"] canvas.lbl-img')"
        ".getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()")


def _panel_xy(page, k, x, y):
    """Client coordinates of the centre of voxel (column x, row y) of ortho panel k."""
    info = page.evaluate("document.querySelector('#c').__lblDebug.panels()")[k]
    r = _panel_rect(page, k)
    return r[0] + (x + 0.5) * r[2] / info["w"], r[1] + (y + 0.5) * r[3] / info["h"]


def _label_alpha(page, k, pts):
    """Alpha of panel k's label canvas at the given (x, y) voxels."""
    return page.evaluate(
        f"""(pts) => {{ const c = document.querySelector('.lbl-panel[data-panel="{k}"] canvas.lbl-lab');
            const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
            return pts.map(([x, y]) => d[4 * (y * c.width + x) + 3]); }}""", pts)


def _ortho_volume(ortho="ZYX", **kw):
    img = np.random.default_rng(0).random((6, 20, 40)).astype(np.float32)
    kw.setdefault("pixel_sizes", (1.0, 0.25, 0.25))  # z four times coarser than y / x
    return LabelAnnotator(img, axes="ZYX", ortho=ortho, **kw)


def test_ortho_panels_show_physical_aspect_and_paint_voxels(page, serve):
    """Anisotropic panels are displayed at the physical aspect while strokes edit the voxel grid.

    Strategy: a (6, 20, 40) volume, z 1 µm, y / x 0.25 µm, ortho "ZYX",
    brush radius 2, no auto fill. Measure the three panels' screen rects;
    click once in the XZ panel at (x=20, z=3), the cursor's z; decode the
    message and apply it in Python; read the label canvases of the XY and
    ZY panels where they cross the edited plane; then ctrl+z.
    Expected outcome: XY / ZY / XZ have screen aspect 2.0 / 1.2 / 1.67 (the
    physical extents), XY and ZY share their height and XY and XZ their
    width, with ZY to the right and XZ below; the XZ canvas is the 40 x 6
    voxel grid. The click paints exactly voxels z=3, y=10 (the cursor),
    x=18..22: the brush is a circle in µm, 2.5 x 0.25 µm = 0.625 µm, which
    spans 5 x voxels but less than one z voxel. The message is tagged panel
    2 at index y=10 with a (6, 40) plane. The XY panel shows the edit on its
    row y=10 (x 18..22, not 17 or 23) and the ZY panel at (z=3, y=10),
    without a message from Python; ctrl+z sends the cleared plane and clears
    both crossings.
    """
    from eigenp_utils.label_annotator import _decode_label_message

    w = _ortho_volume(brush_radius=2, auto_fill=False)
    _open_ortho(page, serve(w))
    r0, r1, r2 = (_panel_rect(page, k) for k in range(3))
    assert r0[2] / r0[3] == pytest.approx(2.0, rel=0.02)
    assert r1[2] / r1[3] == pytest.approx(1.2, rel=0.02)
    assert r2[2] / r2[3] == pytest.approx(40 * 0.25 / 6, rel=0.02)
    assert r1[3] == pytest.approx(r0[3], abs=0.5) and r2[2] == pytest.approx(r0[2], abs=0.5)
    assert r1[0] > r0[0] + r0[2] and r2[1] > r0[1] + r0[3]
    assert page.evaluate("[...document.querySelectorAll('.lbl-panel[data-panel=\"2\"] canvas.lbl-img')].map((c) => [c.width, c.height])[0]") == [40, 6]
    page.mouse.move(*_panel_xy(page, 2, 20, 3))
    page.mouse.down()
    page.mouse.up()
    index, tag, plane = _decode_label_message(base64.b64decode(page.evaluate("window.lastLabelsB64()")))
    assert tag == (0, 0, 2) and index == 10 and plane.shape == (6, 40)
    want = np.zeros((6, 40), np.uint16)
    want[3, 18:23] = w.active_label
    np.testing.assert_array_equal(plane, want)
    w.labels_from_js = base64.b64decode(page.evaluate("window.lastLabelsB64()"))
    assert w.labels.sum() == 5 and (w.labels[3, 10, 18:23] == 1).all()
    assert _label_alpha(page, 0, [(x, 10) for x in range(17, 24)]) == [0, 115, 115, 115, 115, 115, 0]
    assert _label_alpha(page, 1, [(3, 10), (2, 10), (4, 10), (3, 9)]) == [115, 0, 0, 0]
    page.locator(".lbl-viewport").focus()
    page.keyboard.press("Control+z")
    index, tag, plane = _decode_label_message(base64.b64decode(page.evaluate("window.lastLabelsB64()")))
    assert tag == (0, 0, 2) and not plane.any()
    assert _label_alpha(page, 0, [(x, 10) for x in range(18, 23)]) == [0] * 5
    assert _label_alpha(page, 1, [(3, 10)]) == [0]


def test_ortho_cursor_gestures_do_not_paint(page, serve):
    """Alt+click, the c key and the arrows move the cursor; a plain click paints and leaves it.

    Strategy: ortho "ZYX" on a (6, 20, 40) volume (cursor [3, 10, 20]);
    Alt+click the XZ panel at (x=5, z=1); hover the ZY panel at (z=4, y=7)
    and press c; press ArrowUp there (its normal is X); then a plain brush
    click in the XY panel.
    Expected outcome: ``ortho_position`` (z, y, x) becomes (1, 10, 5) (the
    XZ panel's two axes; y kept), then (4, 7, 5), then x + 1 = (4, 7, 6); no label
    message is sent by the cursor gestures; the plain click sends one and
    does not move the cursor.
    """
    w = _ortho_volume()
    _open_ortho(page, serve(w))
    pos = lambda: [page.evaluate("window.mockModel.get('ortho_position')")[a] for a in "ZYX"]  # noqa: E731
    assert pos() == [3, 10, 20]
    page.keyboard.down("Alt")
    page.mouse.click(*_panel_xy(page, 2, 5, 1))
    page.keyboard.up("Alt")
    assert pos() == [1, 10, 5]
    page.mouse.move(*_panel_xy(page, 1, 4, 7))
    page.keyboard.press("c")
    assert pos() == [4, 7, 5]
    page.keyboard.press("ArrowUp")
    assert pos() == [4, 7, 6]
    assert page.evaluate("window.lastLabelsB64()") is None
    page.mouse.click(*_panel_xy(page, 0, 30, 15))
    assert page.evaluate("window.lastLabelsB64()") is not None and pos() == [4, 7, 6]


def test_ortho_layout_of_another_letter_order(page, serve):
    """``ortho="YZX"`` lays out XZ (top left), YZ (right, same rows) and XY (below, same columns).

    Strategy: read the panels' axes from the debug hook and their screen
    rects on the anisotropic volume.
    Expected outcome: panel names XZ / YZ / XY with normals Y / X / Z; each
    panel's screen aspect equals its physical extents (XZ 10 x 6 µm, YZ
    5 x 6 µm, XY 10 x 5 µm); YZ is right of XZ with the same height and XY
    below it with the same width.
    """
    w = _ortho_volume("YZX")
    _open_ortho(page, serve(w))
    info = page.evaluate("document.querySelector('#c').__lblDebug.panels()")
    assert [(p["name"], p["normal"]) for p in info] == [("XZ", "Y"), ("YZ", "X"), ("XY", "Z")]
    r0, r1, r2 = (_panel_rect(page, k) for k in range(3))
    assert r0[2] / r0[3] == pytest.approx(10 / 6, rel=0.02)
    assert r1[2] / r1[3] == pytest.approx(5 / 6, rel=0.02)
    assert r2[2] / r2[3] == pytest.approx(10 / 5, rel=0.02)
    assert r1[3] == pytest.approx(r0[3], abs=0.5) and r1[0] > r0[0] + r0[2]
    assert r2[2] == pytest.approx(r0[2], abs=0.5) and r2[1] > r0[1] + r0[3]


def test_ortho_edits_wait_for_a_requested_stack_in_every_panel(page, serve):
    """After a stack switch is requested, strokes in any panel are refused until the new planes arrive (R4-01).

    Strategy: two ortho stacks; set the model's ``stack`` to 1 in the browser
    (Python has not answered: the panels still carry stack 0's tag) and
    click in each of the three panels with the brush.
    Expected outcome: no label message is sent and the status says the
    stack is loading.
    """
    img = np.random.default_rng(0).random((6, 20, 40)).astype(np.float32)
    w = LabelAnnotator([img, img.copy()], axes="ZYX", ortho="ZYX")
    _open_ortho(page, serve(w))
    page.evaluate("window.mockModel.set('stack', 1)")
    for k, (x, y) in enumerate([(5, 5), (2, 5), (5, 2)]):
        page.mouse.click(*_panel_xy(page, k, x, y))
        assert page.evaluate("window.lastLabelsB64()") is None, k
    assert "loading" in page.locator(".lbl-status").text_content()


def test_ortho_channel_panel_paints_every_channel_line(page, serve):
    """With C as an ortho letter a stroke in a C panel paints all C lines (labels have no C axis) and crosses.

    Strategy: a 3-channel (C, Z, Y, X) = (3, 4, 20, 30) image, ``ortho="CYX"``
    (panels XY at the cursor's channel, CY normal to X, XC normal to Y),
    brush radius 0, no auto fill. Click the CY panel at (channel 1, y=5);
    decode the message and apply it in Python; read the CY and XY label
    canvases; read the layout glyph and the axis sliders.
    Expected outcome: the message carries panel 1 at the cursor's x with row
    5 set in all three channel columns (the browser spread the stroke along
    C); Python stores one voxel (z, 5, x); the CY canvas shows row 5 in every
    column and the XY panel shows (x, 5) without an echo from Python; the
    glyph canvas is drawn and the sliders cover C, Y, X and Z (the cursor's
    axes), coloured per axis.
    """
    from eigenp_utils.label_annotator import _decode_label_message

    img = np.random.default_rng(0).random((3, 4, 20, 30)).astype(np.float32)
    w = LabelAnnotator(img, axes="CZYX", ortho="CYX", brush_radius=0, auto_fill=False)
    _open_ortho(page, serve(w))
    info = page.evaluate("document.querySelector('#c').__lblDebug.panels()")
    assert [(p["name"], p["normal"], p["w"], p["h"]) for p in info] == [
        ("XY", "C", 30, 20), ("CY", "X", 3, 20), ("XC", "Y", 30, 3)]
    pos = w.ortho_position
    page.mouse.move(*_panel_xy(page, 1, 1, 5))
    page.mouse.down()
    page.mouse.up()
    msg = base64.b64decode(page.evaluate("window.lastLabelsB64()"))
    index, tag, plane = _decode_label_message(msg)
    assert tag[2] == 1 and index == pos["X"]
    want = np.zeros((20, 3), np.uint16)
    want[5, :] = w.active_label
    np.testing.assert_array_equal(plane, want)
    w.labels_from_js = msg
    assert w.labels.sum() == 1 and w.labels[pos["Z"], 5, pos["X"]] == 1
    assert _label_alpha(page, 1, [(0, 5), (1, 5), (2, 5), (1, 4)]) == [115, 115, 115, 0]
    assert _label_alpha(page, 0, [(pos["X"], 5), (pos["X"], 4)]) == [115, 0]
    assert page.evaluate("document.querySelector('.lbl-orthomap').width") > 0
    axes = page.evaluate("[...document.querySelectorAll('.lbl-axis')].map((g) => [g.dataset.axis, "
                         "getComputedStyle(g.querySelector('.lbl-axisname')).color])")
    assert [a for a, _ in axes] == ["C", "Y", "X", "Z"] and len({c for _, c in axes}) == 4


def test_ortho_time_panel_edit_reaches_python_for_every_frame(page, serve):
    """With T as an ortho letter, a YT panel stroke spans frames; Python writes each frame's labels.

    Strategy: a T x Y x X movie (5, 16, 24) with ``ortho="TYX"`` (panels XY
    at the cursor's t, TY normal to X, XT normal to Y), brush radius 0, no
    auto fill. Drag along the TY panel's row y=4 from t=0 to t=4; apply the
    message in Python; then Alt+click the XT panel at (x=3, t=2).
    Expected outcome: the message is panel 1 with row 4 set in all five t
    columns; every frame's labels hold voxel (0, 4, x_cursor); the XY panel
    (t=0) shows it; the Alt+click asks for the cursor t=2, x=3 (Python then
    shows stack 2).
    """
    mov = np.random.default_rng(0).random((5, 16, 24)).astype(np.float32)
    w = LabelAnnotator(mov, axes="TYX", ortho="TYX", brush_radius=0, auto_fill=False)
    _open_ortho(page, serve(w))
    info = page.evaluate("document.querySelector('#c').__lblDebug.panels()")
    assert [(p["name"], p["normal"], p["w"], p["h"]) for p in info] == [
        ("XY", "T", 24, 16), ("TY", "X", 5, 16), ("XT", "Y", 24, 5)]
    x0 = w.ortho_position["X"]
    page.mouse.move(*_panel_xy(page, 1, 0, 4))
    page.mouse.down()
    for t in range(1, 5):
        page.mouse.move(*_panel_xy(page, 1, t, 4))
    page.mouse.up()
    msg = base64.b64decode(page.evaluate("window.lastLabelsB64()"))
    w.labels_from_js = msg
    assert [int(lab[4, x0]) for lab in w.stack_labels] == [1] * 5  # (Y, X): the movie has no Z
    assert all(int(lab.sum()) == 1 for lab in w.stack_labels)
    assert _label_alpha(page, 0, [(x0, 4)]) == [115]
    page.keyboard.down("Alt")
    page.mouse.click(*_panel_xy(page, 2, 3, 2))
    page.keyboard.up("Alt")
    p = page.evaluate("window.mockModel.get('ortho_position')")
    assert p["T"] == 2 and p["X"] == 3
    w.ortho_position = p
    assert w.stack == 2
