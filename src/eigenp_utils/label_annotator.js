// eigenp_utils LabelAnnotator front end (anywidget ESM).
// Wire format (little-endian):
//   image : uint32[4] (z, C, Y, X) + C*Y*X uint8
//   labels: uint32[3] (z, Y, X) [+ uint32[2] (stack, labels version) tag] + Y*X uint16
//           (also labels_prev/next_to_js: slices z-1 / z+1, untagged)
// Ortho mode (model "ortho" = three letters, e.g. "ZYX"): three panels, each
// one plane through the cursor (ortho_position). Panel k's image / labels come
// in image_to_js / labels_to_js (k = 0) or panel<k>_image_to_js / ..._labels_to_js;
// the header's z is the plane's index along the panel's normal axis, Y / X its
// rows / columns, and the labels tag is uint32[3] (stack, labels version, panel).
// Panels are drawn at the physical aspect (ortho_spacing) but painted on the
// voxel grid; an edit is sent as the panel's whole plane and copied here into
// the other panels where they cross it (Python does not echo strokes).
// Samples mode (sample_regions non-empty): each z is an unrelated 2D sample
// centred in the common (Y, X); the padding is drawn striped and edits there
// are refused (clicks) or clipped (brush, fill); Python zeroes it too.
// The shown slice (labels_to_js) is tagged; every edit echoes the tag of the
// slice it was painted on (labels_from_js, track_request stack / epoch), and
// Python ignores edits whose tag is not the shown stack's (R4-01). Edits are
// also refused here from a stack request until the new stack's slice arrives.
// All compositing, painting and per-slice undo happen here; edited slice labels
// are sent back to Python after every stroke. Whole-track operations (merge /
// split an id across z, delete a whole mask) run in Python on the full volume (track_request); the
// undo stack holds markers for them (mirroring track_undo_ids) so undo routes
// to Python when the last operation was a track operation.

const UNDO_MAX = 30;
const MAX_LABEL = 65535; // labels travel as uint16: larger ids would wrap (65536 -> 0)
// reserved annotated-background id when the model's `background` is on (Python BACKGROUND_ID)
const BG_ID = 65535;
// ortho: one colour per axis letter (the usual x red / y green / z blue), for each
// panel's frame (its normal), its crosshair lines and axis arrows, and the sliders
const AXIS_RGB = { X: "#ff6464", Y: "#5ee05e", Z: "#5aa8ff", C: "#ffb020", T: "#d77dff", S: "#2fd4d4" };
// the same hues darkened for text and the orientation glyph on the white GUI
const AXIS_INK = { X: "#c62828", Y: "#2e7d32", Z: "#1565c0", C: "#b26a00", T: "#8e24aa", S: "#00838f" };
const BG_RGB_A = [112, 112, 112], BG_RGB_B = [48, 48, 48]; // hatched neutral greys, not in the cell palette
const PAD_RGB_A = [52, 40, 64], PAD_RGB_B = [24, 18, 32]; // samples mode: padding stripes (dark violet)
const KEY_HELP = "keys (click the image first; they then stay in the widget): " +
  "b/e/f/p brush/eraser/fill/picker, g background brush (if enabled), " +
  "x delete mask (shift+click: all z), m/s merge/split track, n new id, [ ] radius, o filled/outlined, v show/hide labels, " +
  "ArrowUp/Down or Alt+ArrowRight/Left z+1/z-1, PageUp/PageDown previous/next stack, 0 fit, ctrl+z undo, " +
  "space/right/middle drag pan, wheel zoom (after a click; ctrl+wheel or pinch always), 1-9 class (semantic)";

function asBytes(v) {
  if (!v) return null;
  if (v instanceof DataView) return new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
  if (v instanceof ArrayBuffer) return new Uint8Array(v);
  if (ArrayBuffer.isView(v)) return new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
  return null;
}

function decodeImage(v) {
  const b = asBytes(v);
  if (!b || b.byteLength < 16) return null;
  const copy = b.slice(); // own, aligned buffer
  const h = new Uint32Array(copy.buffer, 0, 4);
  const [z, c, y, x] = h;
  return { z, c, y, x, data: new Uint8Array(copy.buffer, 16, c * y * x) };
}

function decodeLabels(v) {
  const b = asBytes(v);
  if (!b || b.byteLength < 12) return null;
  const copy = b.slice();
  const [z, y, x] = new Uint32Array(copy.buffer, 0, 3);
  // tagged when 8 bytes longer than (z, Y, X) + body, a panel's plane (ortho)
  // when 12 bytes longer; headers are 12, 20 or 24 bytes, all fine for the
  // uint16 body's 2-byte alignment
  const tags = (copy.byteLength - 12 - 2 * y * x) / 4;
  const nt = tags === 2 || tags === 3 ? tags : 0;
  const t = nt ? new Uint32Array(copy.buffer, 12, nt) : [null, null, null];
  return { z, y, x, stack: t[0], epoch: t[1], panel: nt === 3 ? t[2] : null,
    data: new Uint16Array(copy.buffer, 12 + 4 * nt, y * x) };
}

// lb: {z, y, x, stack, epoch, panel, data}; the tag is written when the slice had one
function encodeLabels(lb) {
  const { z, y, x, data } = lb;
  const tagged = lb.stack !== null && lb.stack !== undefined;
  const panel = tagged && lb.panel !== null && lb.panel !== undefined;
  const off = panel ? 24 : tagged ? 20 : 12;
  const buf = new ArrayBuffer(off + 2 * y * x);
  new Uint32Array(buf, 0, 3).set([z, y, x]);
  if (panel) new Uint32Array(buf, 12, 3).set([lb.stack, lb.epoch, lb.panel]);
  else if (tagged) new Uint32Array(buf, 12, 2).set([lb.stack, lb.epoch]);
  new Uint16Array(buf, off, y * x).set(data);
  return new DataView(buf);
}

function hexToRgb(hex) {
  const h = (hex || "#ffffff").replace("#", "");
  const n = parseInt(h.length === 3 ? h.split("").map((c) => c + c).join("") : h, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function instanceColor(id) {
  // golden-ratio hue walk, fixed S/V; deterministic per id
  const hue = ((id * 0.618033988749895) % 1 + 1) % 1;
  const s = 0.8, v = 1.0;
  const i = Math.floor(hue * 6), f = hue * 6 - i;
  const p = v * (1 - s), q = v * (1 - f * s), t = v * (1 - (1 - f) * s);
  const rgb = [[v, t, p], [q, v, p], [p, v, t], [p, q, v], [t, p, v], [v, p, q]][i % 6];
  return rgb.map((u) => Math.round(u * 255));
}

function el(tag, attrs = {}, children = []) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const c of children) e.appendChild(c);
  return e;
}

function render({ model, el: root }) {
  // ortho mode: three panels (normal axis, row axis, column axis) as show_zyx
  // lays them out; otherwise one panel, the z slice. Fixed at construction.
  const ortho = String(model.get("ortho") || "").toUpperCase();
  const isOrtho = ortho.length === 3;
  const LAYOUT = isOrtho
    ? [[ortho[0], ortho[1], ortho[2]], [ortho[2], ortho[1], ortho[0]], [ortho[1], ortho[0], ortho[2]]]
    : [["Z", "Y", "X"]];
  const panels = LAYOUT.map(([normal, rows, cols], k) => ({
    k, normal, rows, cols, name: cols + rows, // "XY", "ZY", "XZ", ...
    imgKey: k ? `panel${k}_image_to_js` : "image_to_js",
    labKey: k ? `panel${k}_labels_to_js` : "labels_to_js",
    img: null, // {z,c,y,x,data}: z is the plane's index along `normal`
    lab: null, // {z,y,x,stack,epoch,panel,data}
    div: null,
    imgCanvas: el("canvas", { class: "lbl-img" }),
    labCanvas: el("canvas", { class: "lbl-lab" }),
    adjCanvas: el("canvas", { class: "lbl-adj" }),
    curCanvas: el("canvas", { class: "lbl-cur" }),
  }));
  const P0 = panels[0];
  // the panel showing a z slice as rows Y, columns X: z±1 outlines, "clear slice"
  // (none in an order such as "ZXY", whose z panel is transposed)
  const zPanel = panels.find((P) => P.rows === "Y" && P.cols === "X");
  // the cursor's letters: the ortho letters, then Z / Y / X not among them
  const cursorLetters = isOrtho ? ortho + "ZYX".replace(new RegExp(`[${ortho}]`, "g"), "") : "";
  // C, S, T have no physical size (display-only spacing); labels have no C axis
  const physical = (a) => "ZYX".includes(a);
  const hasC = (P) => P.rows === "C" || P.cols === "C";
  // the track tools' plane delete needs a plane of one stack's Z / Y / X axes
  const spatialPanel = (P) => physical(P.normal) && physical(P.rows) && physical(P.cols);
  const canvasesOf = (P) => [P.imgCanvas, P.labCanvas, P.adjCanvas, P.curCanvas];

  const state = {
    prev: null, next: null, // labels of slices z-1 / z+1 (onion skin) or null
    undo: [],
    trackLive: new Set(), // track-op serials already mirrored into undo (Python's last track_undo_ids)
    epoch: model.get("undo_epoch") ?? 0, // Python's undo_epoch the slice snapshots belong to
    lastSent: null, // this view's last labels_from_js value (other views' messages are adopted)
    zoom: 1, panX: 0, panY: 0,
    painting: false, panning: false, spaceDown: false,
    last: null, stroke: null, strokeStart: null, strokeUndo: null,
    cursor: null, userView: false,
    sp: null, // the panel of the stroke in progress
    hover: null, // {P, x, y}: the voxel under the pointer
    scrub: null, // ortho: the panel of an Alt+drag that moves the cursor
    hit: null, // the panel of the last click
  };
  // the labels of the panel being edited: the stroke's, else the last clicked one, else panel 0
  Object.defineProperty(state, "lab", { get: () => (state.sp || state.hit || P0).lab });

  // ---------------------------------------------------------------- layout
  root.classList.add("lbl-annot");
  if (isOrtho) root.classList.add("lbl-ortho");
  root.style.position = "relative";
  const keyHelp = KEY_HELP + (isOrtho ? "; ortho: Alt+click / Alt+drag or c (pointer over a panel) move the cursor, " +
    "ArrowUp/Down step the plane of the panel under the pointer, h crosshairs" : "");
  const toolbar = el("div", { class: "lbl-toolbar" });
  const chanPanel = el("div", { class: "lbl-channels" });
  const viewport = el("div", { class: "lbl-viewport", tabindex: "0", "data-lm-suppress-shortcuts": "true", role: "application", "aria-label": "label annotator: image and labels; " + keyHelp });
  const stage = el("div", { class: "lbl-stage" });
  if (isOrtho) {
    for (const P of panels) {
      P.div = el("div", { class: "lbl-panel", "data-panel": String(P.k), "data-plane": P.name });
      P.div.append(...canvasesOf(P));
      Object.assign(P.div.style, { position: "absolute", left: "0", top: "0" });
      stage.appendChild(P.div);
    }
  } else {
    stage.append(...canvasesOf(P0));
  }
  viewport.appendChild(stage);
  // ortho: crosshairs, panel names and the brush ring, drawn at screen resolution over the stage
  const ovCanvas = el("canvas", { class: "lbl-overlay" });
  if (isOrtho) {
    Object.assign(ovCanvas.style, { position: "absolute", left: "0", top: "0", pointerEvents: "none" });
    viewport.appendChild(ovCanvas);
  }
  // Geometry-critical styles inline, so painting coordinates stay correct even
  // if the host does not inject the stylesheet.
  Object.assign(viewport.style, { position: "relative", overflow: "hidden", touchAction: "none" });
  Object.assign(stage.style, { position: "absolute", left: "0", top: "0", transformOrigin: "0 0" });
  for (const P of panels) {
    for (const c of canvasesOf(P)) {
      Object.assign(c.style, { position: "absolute", left: "0", top: "0", imageRendering: "pixelated" });
    }
  }
  const zRow = el("div", { class: "lbl-zrow" });
  const statusBar = el("div", { class: "lbl-status" });
  const countsBar = el("div", { class: "lbl-counts", title: "annotation counts (current slice | whole volume)" });
  const main = el("div", { class: "lbl-main" }, [viewport, chanPanel]); // channel controls: column on the right
  root.append(toolbar, zRow, main, statusBar, countsBar);

  // toolbar controls
  const tools = ["brush", "eraser", "fill", "picker", "background", "delete", "merge", "split"];
  const toolTitles = {
    picker: "picker (p): click a mask to edit it: its id becomes the active id and stays active for brush / fill / eraser strokes until n (new)",
    background: "background brush (g): paint annotated background (open scribbles, not filled)",
    delete: isOrtho ? "delete mask (x): click a mask to remove it in that panel's plane; shift+click: in ALL slices"
      : "delete mask (x): click a mask to remove it on this slice; shift+click: in ALL slices",
    merge: "merge track (m): click a mask; its id becomes the active id in ALL slices",
    split: isOrtho ? "split track (s): click a mask; its voxels at the clicked voxel's z and later get a new id"
      : "split track here (s): click a mask; its voxels on this and later slices get a new id",
  };
  const bgOn = () => !!model.get("background") && model.get("mode") !== "semantic";
  const maxCellId = () => (bgOn() ? BG_ID - 1 : MAX_LABEL);
  const toolBtns = {};
  for (const t of tools) {
    toolBtns[t] = el("button", { class: "lbl-btn", "data-tool": t, text: t, title: toolTitles[t] || `${t} (${t[0]})`, onclick: () => { model.set("tool", t); model.save_changes(); } });
    toolbar.appendChild(toolBtns[t]);
  }
  const labelInput = el("input", { type: "number", min: "0", max: String(MAX_LABEL), class: "lbl-label", title: "active label", "aria-label": "active label id" });
  labelInput.addEventListener("change", () => {
    const v = Math.min(maxCellId(), Math.max(0, parseInt(labelInput.value || "0") || 0));
    labelInput.value = String(v);
    model.set("active_label", v); model.save_changes();
  });
  const classSelect = el("select", { class: "lbl-class", "aria-label": "active class" });
  classSelect.addEventListener("change", () => { model.set("active_label", parseInt(classSelect.value)); model.save_changes(); });
  const newBtn = el("button", { class: "lbl-btn", text: "new", title: "new label id (n)", onclick: () => { model.set("new_label_trigger", (model.get("new_label_trigger") || 0) + 1); model.save_changes(); } });
  const radius = el("input", { type: "range", min: "0", max: "50", class: "lbl-radius", title: isOrtho ? "brush radius ([ / ]), in voxels of the finest axis: a circle in physical units" : "brush radius ([ / ])", "aria-label": "brush radius" });
  radius.addEventListener("input", () => { model.set("brush_radius", parseInt(radius.value)); model.save_changes(); });
  const opacity = el("input", { type: "range", min: "0", max: "100", class: "lbl-opacity", title: "label opacity", "aria-label": "label opacity" });
  opacity.addEventListener("input", () => { model.set("opacity", parseInt(opacity.value) / 100); model.save_changes(); });
  const mkToggle = (name, label, title) => {
    const cb = el("input", { type: "checkbox", class: `lbl-${name}` });
    cb.addEventListener("change", () => { model.set(name, cb.checked); model.save_changes(); });
    return [cb, el("label", { class: "lbl-toggle", title }, [cb, document.createTextNode(label)])];
  };
  const [fillCb, fillLbl] = mkToggle("auto_fill", "fill stroke", "close and fill each stroke");
  const [owCb, owLbl] = mkToggle("overwrite", "overwrite", "paint over other labels");
  // display toggle: filled <-> outlined (thick coloured boundary over a black border band); key o
  const olCb = el("input", { type: "checkbox", class: "lbl-display" });
  olCb.addEventListener("change", () => { model.set("display", olCb.checked ? "outlined" : "filled"); model.save_changes(); });
  const olLbl = el("label", { class: "lbl-toggle", title: "outlined labels: coloured boundary with a black border, no fill (o)" }, [olCb, document.createTextNode("outlined")]);
  // labels layer visibility (key v): hides the labels, background hatching and
  // z±1 outlines (opacity 0 does not hide background or outline borders)
  const [showCb, showLbl] = mkToggle("show_labels", "labels", "show the labels (v); while hidden, edits on the image are refused");
  const [adjCb, adjLbl] = mkToggle("show_adjacent", "z±1", isOrtho
    ? "outlines of slice z-1 (dotted) and z+1 (faint), in each id's colour (on the panel showing a z slice)"
    : "outlines of slice z-1 (dotted) and z+1 (faint), in each id's colour");
  const [xhCb, xhLbl] = mkToggle("show_crosshair", "crosshair", "crosshair lines through the cursor (h)");
  // keep label = auto_increment off: the active id is not advanced after strokes / fills
  const keepCb = el("input", { type: "checkbox", class: "lbl-keep_label" });
  keepCb.addEventListener("change", () => { model.set("auto_increment", !keepCb.checked); model.save_changes(); });
  const keepLbl = el("label", { class: "lbl-toggle", title: "keep the active id after each stroke (paint one object across z)" }, [keepCb, document.createTextNode("keep label")]);
  const extentSpan = el("span", { class: "lbl-extent", title: "z extent of the active id" });
  const undoBtn = el("button", { class: "lbl-btn", text: "undo", title: "undo (ctrl+z)", onclick: () => undo() });
  const clearBtn = el("button", { class: "lbl-btn", text: "clear slice", title: isOrtho ? "clear the z slice at the cursor" : "", onclick: () => clearSlice() });
  if (!isOrtho) clearBtn.removeAttribute("title");
  const fitBtn = el("button", { class: "lbl-btn", text: "fit", title: "reset zoom (0)", onclick: () => fit() });
  const chanBtn = el("button", { class: "lbl-btn lbl-active", text: "channels", title: "show / hide the channel controls", onclick: () => {
    const hide = chanPanel.style.display !== "none";
    chanPanel.style.display = hide ? "none" : "";
    chanBtn.classList.toggle("lbl-active", !hide);
    refit();
  } });
  toolbar.append(
    el("span", { class: "lbl-sep" }), labelInput, classSelect, newBtn, keepLbl, extentSpan,
    el("span", { class: "lbl-sep" }), el("span", { text: "r" }), radius, showLbl, el("span", { text: "α" }), opacity,
    fillLbl, owLbl, olLbl, adjLbl, ...(isOrtho ? [xhLbl] : []), undoBtn, clearBtn, fitBtn, chanBtn,
    el("span", { class: "lbl-help", text: "?", title: keyHelp }),
  );

  const zSlider = el("input", { type: "range", min: "0", max: "0", class: "lbl-z", "aria-label": "z slice" });
  const zLabel = el("span", { class: "lbl-zlabel" });
  zSlider.addEventListener("input", () => { model.set("z", parseInt(zSlider.value)); model.save_changes(); });
  const zPrev = el("button", { class: "lbl-btn lbl-step", text: "‹", title: "previous slice (ArrowDown)", onclick: () => stepZ(-1) });
  const zNext = el("button", { class: "lbl-btn lbl-step", text: "›", title: "next slice (ArrowUp)", onclick: () => stepZ(1) });
  const zName = el("span", { text: "z" }); // "sample" in samples mode
  const zGroup = el("span", { class: "lbl-group" }, [zName, zPrev, zSlider, zNext, zLabel]);
  // stack selector (several 3D stacks, e.g. one per cage / field of view)
  const stackSel = el("select", { class: "lbl-stack", title: "stack (PageUp / PageDown)", "aria-label": "stack" });
  stackSel.addEventListener("change", () => { model.set("stack", parseInt(stackSel.value)); model.save_changes(); });
  const sPrev = el("button", { class: "lbl-btn lbl-step", text: "‹", title: "previous stack (PageUp)", onclick: () => stepStack(-1) });
  const sNext = el("button", { class: "lbl-btn lbl-step", text: "›", title: "next stack (PageDown)", onclick: () => stepStack(1) });
  const stackGroup = el("span", { class: "lbl-group" }, [el("span", { text: "stack" }), sPrev, stackSel, sNext]);
  zRow.append(stackGroup, zGroup);
  // ortho: one cursor slider per cursor axis (z is the cursor's Z, so the z group is hidden)
  const axisRows = {};
  // the layout glyph: the three panels as show_zyx places them, framed in their normal's colour
  const glyph = el("canvas", { class: "lbl-orthomap", title: isOrtho
    ? `panels: ${panels.map((P) => `${P.name} (normal ${P.normal.toLowerCase()})`).join(", ")}; each panel is framed in ` +
      "the colour of its normal axis, its crosshair lines in the colours of the panels they show" : "" });
  if (isOrtho) {
    zRow.appendChild(glyph);
    for (const a of cursorLetters) {
      const lc = a.toLowerCase();
      const sl = el("input", { type: "range", min: "0", max: "0", class: `lbl-pos lbl-pos-${lc}`, "aria-label": `cursor ${lc}` });
      sl.addEventListener("input", () => { const pos = cursorPos(); pos[a] = parseInt(sl.value); setCursor(pos); });
      const prev = el("button", { class: "lbl-btn lbl-step", text: "‹", title: `cursor ${lc} - 1`, onclick: () => stepAxis(a, -1) });
      const next = el("button", { class: "lbl-btn lbl-step", text: "›", title: `cursor ${lc} + 1`, onclick: () => stepAxis(a, 1) });
      const txt = el("span", { class: "lbl-poslabel" });
      const name = el("span", { class: "lbl-axisname", text: lc });
      name.style.color = AXIS_INK[a] || "";
      const g = el("span", { class: "lbl-group lbl-axis", "data-axis": a }, [name, prev, sl, next, txt]);
      axisRows[a] = { g, sl, txt };
      zRow.appendChild(g);
    }
  }

  // ------------------------------------------------------------ ortho geometry
  // display voxel size of each ortho letter (C / S / T: display-only, from Python)
  const spacing = () => {
    const s = model.get("ortho_spacing") || {}, o = {};
    for (const a of ortho) o[a] = s[a] || 1;
    return o;
  };
  // the stage unit and the brush's voxel: the finest Z / Y / X size (all three letters without one)
  const finest = () => {
    const s = spacing(), ph = [...ortho].filter(physical);
    return Math.min(...(ph.length ? ph : [...ortho]).map((a) => s[a]));
  };
  const dims = () => {
    const s = model.get("ortho_shape") || {}, o = {};
    for (const a of cursorLetters) o[a] = s[a] ?? 1;
    return o;
  };
  // the cursor as {letter: index} (the ortho letters and Z / Y / X)
  function cursorPos() {
    const p = model.get("ortho_position") || {}, o = {};
    for (const a of cursorLetters) o[a] = p[a] ?? 0;
    return o;
  }
  function setCursor(pos) {
    const cur = cursorPos();
    if ([...cursorLetters].every((a) => pos[a] === cur[a])) return;
    const v = {};
    for (const a of cursorLetters) v[a] = pos[a];
    model.set("ortho_position", v); model.save_changes();
  }
  // move the cursor to voxel (x, y) of panel P (along P's two axes); not mid-stroke,
  // whose plane must stay where it is
  function moveCursorTo(P, x, y) {
    if (state.painting) return;
    const n = dims(), pos = cursorPos();
    pos[P.cols] = Math.min(Math.max(x, 0), n[P.cols] - 1);
    pos[P.rows] = Math.min(Math.max(y, 0), n[P.rows] - 1);
    setCursor(pos);
  }
  function stepAxis(a, d) {
    if (state.painting) return;
    const pos = cursorPos();
    pos[a] = Math.min(Math.max(pos[a] + d, 0), dims()[a] - 1);
    setCursor(pos);
  }
  // Panels in stage units (one unit = the finest voxel size): physical aspect,
  // panel 1 right of panel 0 (shared rows), panel 2 below it (shared columns).
  function layout() {
    const n = dims(), s = spacing(), m = finest();
    for (const a of ortho) n[a] = Math.max(1, n[a]);
    const size = (P) => [n[P.cols] * s[P.cols] / m, n[P.rows] * s[P.rows] / m];
    const [w0, h0] = size(panels[0]), [w1] = size(panels[1]), [, h2] = size(panels[2]);
    const gap = Math.max(1, 0.02 * Math.max(w0 + w1, h0 + h2));
    return { rects: [[0, 0, w0, h0], [w0 + gap, 0, w1, h0], [0, h0 + gap, w0, h2]], W: w0 + gap + w1, H: h0 + gap + h2 };
  }
  function applyLayout() {
    const L = layout();
    panels.forEach((P, k) => {
      const [l, t, w, h] = L.rects[k];
      Object.assign(P.div.style, { left: `${l}px`, top: `${t}px`, width: `${w}px`, height: `${h}px` });
      for (const c of canvasesOf(P)) Object.assign(c.style, { width: `${w}px`, height: `${h}px` });
    });
    return L;
  }
  // the cursor's coordinates at voxel (x, y) of panel P
  const coordsOf = (P, x, y) => ({ ...cursorPos(), [P.normal]: P.lab.z, [P.rows]: y, [P.cols]: x });

  // the layout glyph (zRow): panel rectangles at their display aspect, the hovered one filled
  function drawGlyph() {
    if (!isOrtho) return;
    const L = layout(), S = 44, dpr = window.devicePixelRatio || 1;
    const f = S / Math.max(L.W, L.H), w = Math.max(8, Math.round(L.W * f)), h = Math.max(8, Math.round(L.H * f));
    if (glyph.width !== w * dpr || glyph.height !== h * dpr) {
      glyph.width = w * dpr; glyph.height = h * dpr;
      Object.assign(glyph.style, { width: `${w}px`, height: `${h}px` });
    }
    const ctx = glyph.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const hov = state.hover?.P;
    panels.forEach((P, k) => {
      const [l, t, pw, ph] = L.rects[k].map((v) => v * f);
      const col = AXIS_INK[P.normal] || "#888";
      ctx.globalAlpha = P === hov ? 0.55 : 0.22;
      ctx.fillStyle = col; ctx.fillRect(l, t, pw, ph);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = col; ctx.lineWidth = 1.5;
      ctx.strokeRect(l + 0.75, t + 0.75, Math.max(0, pw - 1.5), Math.max(0, ph - 1.5));
      if (pw >= 14 && ph >= 9) {
        ctx.fillStyle = "rgba(0, 0, 0, 0.85)";
        ctx.font = "8px system-ui, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(P.name, l + pw / 2, t + ph / 2);
      }
    });
  }

  // ------------------------------------------------------------ channels UI
  // One row per channel. vmin / vmax are in DATA units (data_range gives each
  // slider's extent, step and automatic values); Python re-quantises the slice
  // when they change, the browser applies gamma and colour. Rows are built on
  // change:channel_names only and refreshed in place on every other change, so
  // Python-side edits of vmin / vmax / gamma / colours / visibility show up.
  const rows = [];
  const fmtVal = (v) => {
    const a = Math.abs(v);
    return a !== 0 && (a >= 1e5 || a < 1e-2) ? v.toExponential(2) : String(Math.round(v * 100) / 100);
  };
  // vmin / vmax edits not yet sent: {name: {channel: value}}; sent at most every RANGE_MS
  const RANGE_MS = 100;
  const pendingRange = {};
  let rangeTimer = null, rangeLast = -Infinity;
  const curRange = (name, i) => pendingRange[name]?.[i] ?? (model.get(name) || [])[i];
  function flushRange() {
    if (rangeTimer !== null) { clearTimeout(rangeTimer); rangeTimer = null; }
    const names = Object.keys(pendingRange);
    if (!names.length) return;
    for (const name of names) {
      const arr = [...(model.get(name) || [])];
      for (const [i, v] of Object.entries(pendingRange[name])) arr[+i] = v;
      delete pendingRange[name];
      model.set(name, arr);
    }
    rangeLast = performance.now();
    model.save_changes();
  }
  function queueRange(name, i, v) {
    (pendingRange[name] = pendingRange[name] || {})[i] = v;
    const wait = RANGE_MS - (performance.now() - rangeLast);
    if (wait <= 0) flushRange();
    else if (rangeTimer === null) rangeTimer = setTimeout(flushRange, wait);
  }
  function buildChannels() {
    chanPanel.innerHTML = "";
    rows.length = 0;
    const names = model.get("channel_names") || [];
    names.forEach((name, i) => {
      const vis = el("input", { type: "checkbox", "aria-label": `show channel ${name}` });
      vis.addEventListener("change", () => setListItem("channel_visible", i, vis.checked));
      // solo: show this channel alone; the filled circle again ends it (channel_visible is untouched)
      const solo = el("button", { type: "button", class: "lbl-solo", "aria-label": `show only channel ${name}` });
      solo.addEventListener("click", () => {
        model.set("solo_channel", model.get("solo_channel") === i ? null : i);
        model.save_changes();
      });
      const col = el("input", { type: "color", "aria-label": `colour of channel ${name}` });
      col.addEventListener("input", () => setListItem("channel_colors", i, col.value));
      const lo = el("input", { type: "range", class: "lbl-vmin", title: "min (data units; double-click: automatic)", "aria-label": `minimum of channel ${name}, data units` });
      const hi = el("input", { type: "range", class: "lbl-vmax", title: "max (data units; double-click: automatic)", "aria-label": `maximum of channel ${name}, data units` });
      const ga = el("input", { type: "range", class: "lbl-gamma", min: "10", max: "300", step: "1", title: "gamma", "aria-label": `gamma of channel ${name}` });
      const step = () => ((model.get("data_range") || [])[i] || [0, 255, 1])[2] || 1;
      // the two limits never cross (min stays one step below max)
      // a drag fires many input events and each update makes Python re-quantise
      // and re-send the slice: the readout follows every step, the model gets a
      // throttled stream and the final value on change
      lo.addEventListener("input", () => {
        const v = Math.min(parseFloat(lo.value), (curRange("vmax", i) ?? Infinity) - step());
        loTxt.textContent = fmtVal(v);
        queueRange("vmin", i, v);
      });
      hi.addEventListener("input", () => {
        const v = Math.max(parseFloat(hi.value), (curRange("vmin", i) ?? -Infinity) + step());
        hiTxt.textContent = fmtVal(v);
        queueRange("vmax", i, v);
      });
      lo.addEventListener("change", flushRange);
      hi.addEventListener("change", flushRange);
      ga.addEventListener("input", () => setListItem("gamma", i, parseInt(ga.value) / 100));
      // double-click restores the automatic (default display range) value
      lo.addEventListener("dblclick", () => { const r = (model.get("data_range") || [])[i]; if (r) { queueRange("vmin", i, r[3]); flushRange(); } });
      hi.addEventListener("dblclick", () => { const r = (model.get("data_range") || [])[i]; if (r) { queueRange("vmax", i, r[4]); flushRange(); } });
      const loTxt = el("span", { class: "lbl-val" }), hiTxt = el("span", { class: "lbl-val" }), gaTxt = el("span", { class: "lbl-val" });
      const slider = (txt, input, val) => el("label", { class: "lbl-sl" }, [el("span", { text: txt }), input, val]);
      const row = el("div", { class: "lbl-chan" }, [
        el("div", { class: "lbl-chan-head" }, [vis, solo, col, el("span", { class: "lbl-cname", text: name, title: name })]),
        slider("min", lo, loTxt), slider("max", hi, hiTxt), slider("γ", ga, gaTxt),
      ]);
      chanPanel.appendChild(row);
      rows.push({ row, vis, solo, col, lo, hi, ga, loTxt, hiTxt, gaTxt });
    });
    buildLabelsRow();
    refreshChannels();
  }
  // The labels layer as the last row of the channel panel: its box is
  // show_labels and its α slider is opacity, the same traits as the toolbar's
  // "labels" box / α slider and the v key, so all of them always agree.
  const labRow = {};
  function buildLabelsRow() {
    labRow.vis = el("input", { type: "checkbox", class: "lbl-labels-vis", "aria-label": "show the labels layer" });
    labRow.vis.addEventListener("change", () => { model.set("show_labels", labRow.vis.checked); model.save_changes(); });
    labRow.op = el("input", { type: "range", min: "0", max: "100", class: "lbl-labels-opacity", title: "label opacity (same as the toolbar α)", "aria-label": "label opacity" });
    labRow.op.addEventListener("input", () => { model.set("opacity", parseInt(labRow.op.value) / 100); model.save_changes(); });
    labRow.opTxt = el("span", { class: "lbl-val" });
    labRow.row = el("div", { class: "lbl-chan lbl-chan-labels", title: "labels layer (v); while hidden, edits on the image are refused" }, [
      el("div", { class: "lbl-chan-head" }, [labRow.vis, el("span", { class: "lbl-swatch-labels" }), el("span", { class: "lbl-cname", text: "labels" })]),
      el("label", { class: "lbl-sl" }, [el("span", { text: "α" }), labRow.op, labRow.opTxt]),
    ]);
    chanPanel.appendChild(labRow.row);
    refreshLabelsRow();
  }
  function refreshLabelsRow() {
    if (!labRow.row) return;
    const on = model.get("show_labels") !== false, a = model.get("opacity") ?? 0.45;
    labRow.vis.checked = on;
    labRow.row.classList.toggle("lbl-off", !on);
    labRow.op.value = String(Math.round(100 * a));
    labRow.opTxt.textContent = a.toFixed(2);
  }
  function refreshChannels() {
    const vis = model.get("channel_visible") || [], cols = model.get("channel_colors") || [];
    const gam = model.get("gamma") || [];
    const dr = model.get("data_range") || [];
    const solo = soloChannel();
    rows.forEach((r, i) => {
      r.vis.checked = vis[i] !== false;
      r.col.value = cols[i] || "#ffffff";
      // solo circle: filled = the solo channel; the row dims when the channel is not displayed
      const on = solo === i;
      r.solo.classList.toggle("lbl-solo-on", on);
      r.solo.setAttribute("aria-pressed", String(on));
      r.solo.title = on ? "solo: only this channel is shown (click: show the ticked channels again)"
        : "solo: show only this channel";
      r.solo.style.setProperty("--lbl-solo-col", cols[i] || "#ffffff");
      r.row.classList.toggle("lbl-chan-solo", on);
      r.row.classList.toggle("lbl-chan-off", !channelShown(i, vis, solo));
      r.vis.title = solo === null ? "show / hide this channel"
        : "show / hide this channel once the solo ends (solo is on)";
      const [lo, hi, st] = dr[i] || [0, 255, 1];
      for (const s of [r.lo, r.hi]) { s.min = String(lo); s.max = String(hi); s.step = String(st || "any"); }
      // a value still being dragged (not yet sent) wins over the model's
      const a = curRange("vmin", i) ?? lo, b = curRange("vmax", i) ?? hi, g = gam[i] ?? 1;
      r.lo.value = String(a); r.hi.value = String(b); r.ga.value = String(Math.round(g * 100));
      r.lo.setAttribute("aria-valuetext", fmtVal(a)); r.hi.setAttribute("aria-valuetext", fmtVal(b));
      r.loTxt.textContent = fmtVal(a); r.hiTxt.textContent = fmtVal(b); r.gaTxt.textContent = g.toFixed(2);
    });
  }
  // the solo channel index, or null (none, or out of range for the shown channels)
  function soloChannel() {
    const s = model.get("solo_channel");
    return Number.isInteger(s) && s >= 0 && s < (model.get("channel_names") || []).length ? s : null;
  }
  // channel c is drawn: the solo channel alone while solo is on, else the ticked channels
  function channelShown(c, vis, solo) {
    return solo === null ? vis[c] !== false : c === solo;
  }
  function setListItem(name, i, v) {
    const arr = [...(model.get(name) || [])];
    arr[i] = v;
    model.set(name, arr);
    model.save_changes();
  }

  // -------------------------------------------------------------- drawing
  function compose(P) {
    const im = P.img;
    if (!im) return;
    if (P.imgCanvas.width !== im.x || P.imgCanvas.height !== im.y) {
      for (const c of canvasesOf(P)) { c.width = im.x; c.height = im.y; }
      fit();
      // resizing cleared the label layers: redraw them when the labels match the new size
      if (P.lab && P.lab.x === im.x && P.lab.y === im.y) { drawLabels(P); drawAdjacent(P); }
    }
    const vis = model.get("channel_visible") || [];
    const cols = model.get("channel_colors") || [];
    const gam = model.get("gamma") || [];
    const n = im.x * im.y;
    const acc = new Float32Array(n * 3);
    const solo = soloChannel();
    for (let c = 0; c < im.c; c++) {
      if (!channelShown(c, vis, solo)) continue;
      const [r, g, b] = hexToRgb(cols[c]);
      // the 8-bit slice already spans vmin..vmax (quantised in Python): only gamma here
      const gm = gam[c] ?? 1;
      const lut = new Float32Array(256);
      for (let k = 0; k < 256; k++) lut[k] = Math.pow(k / 255, gm);
      const off = c * n;
      for (let p = 0; p < n; p++) {
        const v = lut[im.data[off + p]];
        if (v === 0) continue;
        acc[3 * p] += v * r; acc[3 * p + 1] += v * g; acc[3 * p + 2] += v * b;
      }
    }
    const ctx = P.imgCanvas.getContext("2d");
    const out = ctx.createImageData(im.x, im.y);
    for (let p = 0; p < n; p++) {
      out.data[4 * p] = Math.min(255, acc[3 * p]);
      out.data[4 * p + 1] = Math.min(255, acc[3 * p + 1]);
      out.data[4 * p + 2] = Math.min(255, acc[3 * p + 2]);
      out.data[4 * p + 3] = 255;
    }
    // samples mode: the padding around the sample is drawn as diagonal stripes
    const reg = isOrtho ? null : regionOf(im.z);
    if (reg) {
      for (let y = 0; y < im.y; y++) for (let x = 0; x < im.x; x++) {
        if (y >= reg[0] && y < reg[1] && x >= reg[2] && x < reg[3]) continue;
        const o = 4 * (y * im.x + x), c = ((x + y) >> 2) & 1 ? PAD_RGB_A : PAD_RGB_B;
        out.data[o] = c[0]; out.data[o + 1] = c[1]; out.data[o + 2] = c[2];
      }
    }
    ctx.putImageData(out, 0, 0);
  }

  function labelRgb(id) {
    if (id === BG_ID && bgOn()) return BG_RGB_A;
    if (model.get("mode") === "semantic") {
      const cc = model.get("class_colors") || [];
      return hexToRgb(cc[id - 1] || "#ffffff");
    }
    const pal = model.get("instance_palette") || [];
    return pal.length ? hexToRgb(pal[(id - 1) % pal.length]) : instanceColor(id);
  }

  function isEdge(d, p, W, H, id) {
    const x = p % W, y = (p - x) / W;
    return x === 0 || y === 0 || x === W - 1 || y === H - 1 ||
      d[p - 1] !== id || d[p + 1] !== id || d[p - W] !== id || d[p + W] !== id;
  }

  function drawAdjacent(P = zPanel) {
    // Onion skin: outlines of slice z-1 (dotted) and z+1 (faint), in each id's colour.
    // Ortho mode: on the panel showing a z slice (rows Y, columns X) only.
    if (!P || P !== zPanel) return;
    const ctx = P.adjCanvas.getContext("2d");
    ctx.clearRect(0, 0, P.adjCanvas.width, P.adjCanvas.height);
    if (!model.get("show_adjacent") || !P.lab) return;
    const W = P.lab.x, H = P.lab.y;
    const out = ctx.createImageData(W, H);
    const cache = new Map();
    const bg = bgOn(); // background scribbles are not objects: no onion-skin outline
    for (const [lb, dotted] of [[state.next, false], [state.prev, true]]) {
      if (!lb || lb.x !== W || lb.y !== H) continue;
      const d = lb.data;
      for (let p = 0; p < d.length; p++) {
        const id = d[p];
        if (id === 0 || (id === BG_ID && bg) || !isEdge(d, p, W, H, id)) continue;
        if (dotted && ((p % W) + ((p / W) | 0)) % 2) continue;
        let rgb = cache.get(id);
        if (!rgb) { rgb = labelRgb(id); cache.set(id, rgb); }
        out.data[4 * p] = rgb[0]; out.data[4 * p + 1] = rgb[1]; out.data[4 * p + 2] = rgb[2];
        out.data[4 * p + 3] = dotted ? 255 : 110;
      }
    }
    ctx.putImageData(out, 0, 0);
  }

  // Pixels around a changed pixel whose rendering can change: its 4-neighbours'
  // edge status (1) plus the reach of the outline stamps (outlined display).
  function redrawMargin() {
    const px = Math.max(1, Math.round(model.get("outline_px") ?? 2));
    const rb = Math.max(0, Math.round(model.get("outline_border_px") ?? 1));
    return 2 + (px >> 1) + rb;
  }

  // Redraw panel P's label layer, or only rect = [x0, y0, x1, y1] (inclusive,
  // image pixels): painting redraws just the dirty rectangle of each stamp, so
  // a pointer move costs the brush area, not the whole slice (R4-17).
  function drawLabels(P, rect) {
    const lb = P.lab;
    if (!lb) return;
    const d = lb.data, W = lb.x, H = lb.y;
    let x0 = 0, y0 = 0, x1 = W - 1, y1 = H - 1;
    if (rect) {
      x0 = Math.max(0, rect[0]); y0 = Math.max(0, rect[1]);
      x1 = Math.min(W - 1, rect[2]); y1 = Math.min(H - 1, rect[3]);
      if (x1 < x0 || y1 < y0) return;
    }
    const rw = x1 - x0 + 1, rh = y1 - y0 + 1;
    const ctx = P.labCanvas.getContext("2d");
    const out = ctx.createImageData(rw, rh);
    const o4 = (x, y) => 4 * ((y - y0) * rw + (x - x0));
    const a = Math.round(255 * (model.get("opacity") ?? 0.45));
    const outlined = model.get("display") === "outlined";
    const thin = !!model.get("outline_only");
    const cache = new Map();
    const bg = bgOn();
    const bgA = Math.max(a, 140);
    const color = (id) => { let rgb = cache.get(id); if (!rgb) { rgb = labelRgb(id); cache.set(id, rgb); } return rgb; };
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        const p = y * W + x;
        const id = d[p];
        if (id === 0) continue;
        const o = o4(x, y);
        if (id === BG_ID && bg) {
          // annotated background: hatched neutral grey, in every display mode
          const rgb = ((x + y) & 3) < 2 ? BG_RGB_A : BG_RGB_B;
          out.data[o] = rgb[0]; out.data[o + 1] = rgb[1]; out.data[o + 2] = rgb[2];
          out.data[o + 3] = bgA;
          continue;
        }
        if (outlined) {
          // interior: very faint fill (opacity slider / 4); the outline is added below
          const rgb = color(id);
          out.data[o] = rgb[0]; out.data[o + 1] = rgb[1]; out.data[o + 2] = rgb[2];
          out.data[o + 3] = a >> 2;
          continue;
        }
        if (thin && !isEdge(d, p, W, H, id)) continue;
        const rgb = color(id);
        out.data[o] = rgb[0]; out.data[o + 1] = rgb[1]; out.data[o + 2] = rgb[2];
        out.data[o + 3] = thin ? 255 : a;
      }
    }
    if (outlined) {
      // Each non-background label's boundary pixels are stamped with a square of
      // half-width rc (coloured) over one of rc + rb (opaque black border band),
      // clipped to the redrawn rectangle; boundary pixels up to that reach
      // outside it are included, so a partial redraw matches a full one.
      const px = Math.max(1, Math.round(model.get("outline_px") ?? 2));
      const rc = (px - 1) >> 1, rc2 = px >> 1; // asymmetric for even widths
      const rb = Math.max(0, Math.round(model.get("outline_border_px") ?? 1));
      const oa = Math.min(255, Math.round(255 * Math.min(1, (a / 255) / 0.45)));
      const reach = Math.max(rc, rc2) + rb;
      const ex0 = Math.max(0, x0 - reach), ey0 = Math.max(0, y0 - reach);
      const ex1 = Math.min(W - 1, x1 + reach), ey1 = Math.min(H - 1, y1 + reach);
      const edge = [];
      for (let y = ey0; y <= ey1; y++) for (let x = ex0; x <= ex1; x++) {
        const p = y * W + x, id = d[p];
        if (id === 0 || (id === BG_ID && bg) || !isEdge(d, p, W, H, id)) continue;
        edge.push(p);
      }
      const stampEdges = (r0, r1, fn) => {
        for (const p of edge) {
          const x = p % W, y = (p - x) / W;
          const ya = Math.max(y0, y - r0), yb = Math.min(y1, y + r1);
          const xa = Math.max(x0, x - r0), xb = Math.min(x1, x + r1);
          for (let yy = ya; yy <= yb; yy++) for (let xx = xa; xx <= xb; xx++) fn(o4(xx, yy), p);
        }
      };
      stampEdges(rc + rb, rc2 + rb, (o) => { out.data[o] = out.data[o + 1] = out.data[o + 2] = 0; out.data[o + 3] = oa; });
      stampEdges(rc, rc2, (o, p) => {
        const rgb = color(d[p]);
        out.data[o] = rgb[0]; out.data[o + 1] = rgb[1]; out.data[o + 2] = rgb[2]; out.data[o + 3] = oa;
      });
    }
    ctx.putImageData(out, x0, y0);
  }

  // show_labels toggles the layers' visibility only: they stay drawn (and up
  // to date) while hidden, so showing them again needs no redraw
  const labelsShown = () => model.get("show_labels") !== false;
  // samples mode: [y0, y1, x0, x1] of slice z's sample (null otherwise); edits
  // outside it (the padding) are refused or clipped, and Python drops them too
  const samplesMode = () => (model.get("sample_regions") || []).length > 0;
  const regionOf = (z) => (isOrtho ? null : (model.get("sample_regions") || [])[z] || null);
  const inRegion = (r, x, y) => !r || (y >= r[0] && y < r[1] && x >= r[2] && x < r[3]);
  const sampleName = (z) => (model.get("sample_names") || [])[z] ?? `sample ${z}`;
  function applyLabelVisibility() {
    const v = labelsShown() ? "" : "hidden";
    for (const P of panels) {
      P.labCanvas.style.visibility = v;
      P.adjCanvas.style.visibility = v;
    }
  }
  const brushTool = () => { const t = model.get("tool"); return t === "brush" || t === "eraser" || t === "background"; };
  const ringColour = () => { const t = model.get("tool"); return t === "eraser" ? "#ff4040" : t === "background" ? "#a0a0a0" : "#ffffff"; };

  function drawCursor() {
    if (isOrtho) { drawOverlay(); return; }
    const ctx = P0.curCanvas.getContext("2d");
    ctx.clearRect(0, 0, P0.curCanvas.width, P0.curCanvas.height);
    if (!state.cursor) return;
    if (!brushTool()) return;
    const r = model.get("brush_radius") ?? 2;
    const lw = Math.max(1 / state.zoom, 0.5);
    ctx.beginPath();
    ctx.arc(state.cursor[0] + 0.5, state.cursor[1] + 0.5, r + 0.5, 0, 2 * Math.PI);
    // dark halo under the ring: visible on the light surround and on bright images
    ctx.strokeStyle = "rgba(0, 0, 0, 0.6)"; ctx.lineWidth = 3 * lw; ctx.stroke();
    ctx.strokeStyle = ringColour(); ctx.lineWidth = lw; ctx.stroke();
  }

  // Ortho overlay (screen pixels): each panel's name, the crosshair through the
  // cursor (voxel centres) and the brush ring, a circle in physical units.
  function drawOverlay() {
    if (!isOrtho) return;
    const vw = viewport.clientWidth, vh = viewport.clientHeight, dpr = window.devicePixelRatio || 1;
    const cw = Math.max(1, Math.round(vw * dpr)), ch = Math.max(1, Math.round(vh * dpr));
    if (ovCanvas.width !== cw || ovCanvas.height !== ch) {
      ovCanvas.width = cw; ovCanvas.height = ch;
      ovCanvas.style.width = `${vw}px`; ovCanvas.style.height = `${vh}px`;
    }
    const ctx = ovCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, vw, vh);
    const vr = viewport.getBoundingClientRect(), pos = cursorPos(), s = spacing();
    const cross = model.get("show_crosshair") !== false;
    const ring = state.hover && brushTool() ? state.hover : null;
    for (const P of panels) {
      if (!P.lab) continue;
      const r = P.imgCanvas.getBoundingClientRect();
      const L = r.left - vr.left, T = r.top - vr.top, fx = r.width / P.lab.x, fy = r.height / P.lab.y;
      ctx.save();
      ctx.beginPath(); ctx.rect(L, T, r.width, r.height); ctx.clip();
      if (cross) {
        // the vertical line is the plane normal to the columns' axis (that panel's colour), the horizontal one
        // the plane normal to the rows' axis
        const cx = Math.round(L + (pos[P.cols] + 0.5) * fx) + 0.5, cy = Math.round(T + (pos[P.rows] + 0.5) * fy) + 0.5;
        ctx.globalAlpha = 0.75; ctx.lineWidth = 1;
        ctx.strokeStyle = AXIS_RGB[P.cols]; ctx.beginPath(); ctx.moveTo(cx, T); ctx.lineTo(cx, T + r.height); ctx.stroke();
        ctx.strokeStyle = AXIS_RGB[P.rows]; ctx.beginPath(); ctx.moveTo(L, cy); ctx.lineTo(L + r.width, cy); ctx.stroke();
        ctx.globalAlpha = 1;
      }
      // the frame in the colour of the panel's normal axis
      ctx.strokeStyle = AXIS_RGB[P.normal]; ctx.lineWidth = 2;
      ctx.strokeRect(L + 1, T + 1, Math.max(0, r.width - 2), Math.max(0, r.height - 2));
      // panel name and plane index on a dark tag (legible on bright images), a swatch of the normal's colour
      const tag = `${P.name} ${P.normal.toLowerCase()}=${P.lab.z}`;
      ctx.font = "11px system-ui, sans-serif";
      ctx.fillStyle = "rgba(0, 0, 0, 0.55)";
      ctx.fillRect(L, T, ctx.measureText(tag).width + 18, 16);
      ctx.fillStyle = AXIS_RGB[P.normal]; ctx.fillRect(L + 4, T + 4, 8, 8);
      ctx.fillStyle = "rgba(255, 255, 255, 0.9)";
      ctx.fillText(tag, L + 15, T + 12);
      // axis arrows from the panel's origin (index 0 of rows and columns): columns right, rows down
      if (r.width >= 60 && r.height >= 60) {
        const ox = L + 7, oy = T + 23, len = 18;
        const arrow = (dx, dy, a) => {
          ctx.strokeStyle = ctx.fillStyle = AXIS_RGB[a]; ctx.lineWidth = 1.5;
          ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(ox + dx * len, oy + dy * len); ctx.stroke();
          const hx = ox + dx * len, hy = oy + dy * len;
          ctx.beginPath(); ctx.moveTo(hx + dx * 3, hy + dy * 3);
          ctx.lineTo(hx - dy * 3 - dx * 2, hy - dx * 3 - dy * 2); ctx.lineTo(hx + dy * 3 - dx * 2, hy + dx * 3 - dy * 2);
          ctx.fill();
          ctx.font = "10px system-ui, sans-serif";
          ctx.fillText(a.toLowerCase(), hx + dx * 5 + dy * 3 - 2, hy + dy * 9 + dx * 3);
        };
        arrow(1, 0, P.cols); arrow(0, 1, P.rows);
      }
      if (ring && ring.P === P) {
        // radius (r + 0.5) finest voxels in physical units, as the brush stamps it
        const R = ((model.get("brush_radius") ?? 2) + 0.5) * finest();
        ctx.beginPath();
        ctx.ellipse(L + (ring.x + 0.5) * fx, T + (ring.y + 0.5) * fy, R / s[P.cols] * fx, R / s[P.rows] * fy, 0, 0, 2 * Math.PI);
        ctx.strokeStyle = "rgba(0, 0, 0, 0.6)"; ctx.lineWidth = 3; ctx.stroke();  // halo
        ctx.strokeStyle = ringColour(); ctx.lineWidth = 1; ctx.stroke();
      }
      ctx.restore();
    }
    drawGlyph();
  }

  function applyTransform() {
    stage.style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
    drawCursor();
  }

  function fit() {
    let W, H;
    if (isOrtho) {
      if (!panels.some((P) => P.img || P.lab)) return;
      ({ W, H } = applyLayout());
    } else {
      if (!P0.img) return;
      W = P0.img.x; H = P0.img.y;
    }
    const w = viewport.clientWidth || 512;
    // available height: the window minus what sits above the viewport (toolbar,
    // channels, z row; offsetTop is scroll independent) and the status lines below
    const maxH = Math.max(320, Math.min(window.innerHeight * 0.96 - viewport.offsetTop - 44, 4000));
    state.zoom = Math.max(Math.min(w / W, maxH / H), 0.05);
    viewport.style.height = `${Math.round(H * state.zoom)}px`;
    state.panX = (w - W * state.zoom) / 2; state.panY = 0;
    state.userView = false;
    applyTransform();
  }
  const refit = () => { if (!state.userView) fit(); else drawCursor(); };
  window.addEventListener("resize", refit);
  const ro = typeof ResizeObserver === "function" ? new ResizeObserver(refit) : null;
  ro?.observe(root);
  ro?.observe(viewport);

  // ------------------------------------------------------------- painting
  // voxel (x, y) of panel P under the pointer (may be outside the panel)
  function toPixel(P, ev) {
    const r = P.imgCanvas.getBoundingClientRect();
    const W = isOrtho ? P.lab.x : P.imgCanvas.width, H = isOrtho ? P.lab.y : P.imgCanvas.height;
    const x = Math.floor(((ev.clientX - r.left) / r.width) * W);
    const y = Math.floor(((ev.clientY - r.top) / r.height) * H);
    return [x, y];
  }
  // the panel under the pointer and the voxel there: {P, x, y, inside}; ortho:
  // null between and outside the panels
  function locate(ev) {
    if (!isOrtho) {
      if (!P0.lab) return null;
      const [x, y] = toPixel(P0, ev);
      return { P: P0, x, y, inside: x >= 0 && y >= 0 && x < P0.lab.x && y < P0.lab.y };
    }
    for (const P of panels) {
      if (!P.lab) continue;
      const [x, y] = toPixel(P, ev);
      if (x >= 0 && y >= 0 && x < P.lab.x && y < P.lab.y) return { P, x, y, inside: true };
    }
    return null;
  }

  // [x0, y0, x1, y1] grown to hold another box (null: empty)
  function grow(box, x0, y0, x1, y1) {
    if (!box) return [x0, y0, x1, y1];
    return [Math.min(box[0], x0), Math.min(box[1], y0), Math.max(box[2], x1), Math.max(box[3], y1)];
  }
  const pad = (box, m) => (box ? [box[0] - m, box[1] - m, box[2] + m, box[3] + m] : null);

  // The brush: voxels (dx, dy) with (dx b)^2 + (dy a)^2 <= (r + 0.5)^2, where a, b
  // are the panel's row / column voxel sizes over the finest size (ortho; 1
  // otherwise): a circle in physical units, painted on the voxel grid.
  function stamp(P, cx, cy) {
    const lb = P.lab;
    const reg = regionOf(lb.z);
    const r = model.get("brush_radius") ?? 2;
    let a = 1, b = 1;
    if (isOrtho) { const s = spacing(), m = finest(); a = s[P.rows] / m; b = s[P.cols] / m; }
    const ry = isOrtho ? Math.floor((r + 0.5) / a) : r, rx = isOrtho ? Math.floor((r + 0.5) / b) : r;
    state.dirty = grow(state.dirty, cx - rx, cy - ry, cx + rx, cy + ry);
    const tool = model.get("tool");
    const eraser = tool === "eraser";
    const active = tool === "background" ? BG_ID : (model.get("active_label") ?? 1);
    const ow = !!model.get("overwrite");
    const r2 = (r + 0.5) * (r + 0.5);
    for (let dy = -ry; dy <= ry; dy++) {
      const y = cy + dy;
      if (y < 0 || y >= lb.y) continue;
      for (let dx = -rx; dx <= rx; dx++) {
        const x = cx + dx;
        if (x < 0 || x >= lb.x || (dx * b) * (dx * b) + (dy * a) * (dy * a) > r2 || !inRegion(reg, x, y)) continue;
        const p = y * lb.x + x;
        state.stroke[p] = 1;
        if (eraser) {
          lb.data[p] = 0;
        } else if (ow || lb.data[p] === 0) {
          lb.data[p] = active;
        }
      }
    }
  }

  function line(P, x0, y0, x1, y1) {
    const dx = Math.abs(x1 - x0), dy = -Math.abs(y1 - y0);
    const sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
    let err = dx + dy;
    for (;;) {
      stamp(P, x0, y0);
      if (x0 === x1 && y0 === y1) break;
      const e2 = 2 * err;
      if (e2 >= dy) { err += dy; x0 += sx; }
      if (e2 <= dx) { err += dx; y0 += sy; }
    }
  }

  function fillEnclosed(P) {
    // Fill pixels enclosed by this stroke: flood the stroke's padded bounding
    // box from its border through non-stroke pixels; unreached pixels are inside.
    // Pixels of the active id are walls too, so a stroke that leaves a mask of
    // the active id and comes back into it (extending a picked mask) closes
    // against that mask: the bulge between the stroke and the mask is filled.
    // A new id has no pixels yet beyond this stroke's, so nothing changes for it.
    const lb = P.lab, s = state.stroke, W = lb.x, H = lb.y;
    const active = model.get("active_label") ?? 1;
    let x0 = W, y0 = H, x1 = -1, y1 = -1;
    // only the stroke's bounding box (state.strokeBox) can hold stroke pixels
    const sb = state.strokeBox || [0, 0, W - 1, H - 1];
    for (let y = Math.max(0, sb[1]); y <= Math.min(H - 1, sb[3]); y++) {
      for (let x = Math.max(0, sb[0]); x <= Math.min(W - 1, sb[2]); x++) {
        if (!s[y * W + x]) continue;
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      }
    }
    if (x1 < 0) return;
    x0 = Math.max(0, x0 - 1); y0 = Math.max(0, y0 - 1); x1 = Math.min(W - 1, x1 + 1); y1 = Math.min(H - 1, y1 + 1);
    const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
    const seen = new Uint8Array(bw * bh);
    const stack = [];
    const push = (x, y) => {
      const q = (y - y0) * bw + (x - x0);
      const p = y * W + x;
      if (seen[q] || s[p] || (active !== 0 && lb.data[p] === active)) return;
      seen[q] = 1; stack.push(x, y);
    };
    for (let x = x0; x <= x1; x++) { push(x, y0); push(x, y1); }
    for (let y = y0; y <= y1; y++) { push(x0, y); push(x1, y); }
    while (stack.length) {
      const y = stack.pop(), x = stack.pop();
      if (x > x0) push(x - 1, y); if (x < x1) push(x + 1, y);
      if (y > y0) push(x, y - 1); if (y < y1) push(x, y + 1);
    }
    const ow = !!model.get("overwrite");
    const reg = regionOf(lb.z);
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const q = (y - y0) * bw + (x - x0), p = y * W + x;
      if (!seen[q] && !s[p] && (ow || lb.data[p] === 0) && inRegion(reg, x, y)) lb.data[p] = active;
    }
  }

  function floodFill(P, x, y) {
    const lb = P.lab, W = lb.x, H = lb.y;
    const target = lb.data[y * W + x], active = model.get("active_label") ?? 1;
    if (target === active) return false;
    const reg = regionOf(lb.z); // the padding is a wall: a fill of 0 must not leak into it
    const stack = [x, y];
    lb.data[y * W + x] = active;
    while (stack.length) {
      const cy = stack.pop(), cx = stack.pop();
      for (const [nx, ny] of [[cx - 1, cy], [cx + 1, cy], [cx, cy - 1], [cx, cy + 1]]) {
        if (nx < 0 || ny < 0 || nx >= W || ny >= H || !inRegion(reg, nx, ny)) continue;
        const p = ny * W + nx;
        if (lb.data[p] !== target) continue;
        lb.data[p] = active;
        stack.push(nx, ny);
      }
    }
    return true;
  }

  // Slice undo entries {panel, z, x0, y0, w, h, data}: a full snapshot while the
  // edit runs, then compacted to the bounding box of the pixels it changed
  // (R4-17), so 30 entries cost a few strokes' area instead of 30 full slices.
  // z is the plane's index along the panel's normal (the z slice outside ortho mode).
  function pushUndo(P) {
    const lb = P.lab;
    const entry = { panel: P.k, z: lb.z, x0: 0, y0: 0, w: lb.x, h: lb.y, data: lb.data.slice() };
    state.undo.push(entry);
    if (state.undo.length > UNDO_MAX) state.undo.shift();
    return entry;
  }

  // Shrink a full snapshot to the changed box; drop it when nothing changed.
  // Returns the changed box [x0, y0, x1, y1] or null.
  function compactUndo(P, entry) {
    const lb = P.lab;
    if (!entry || !lb || entry.w !== lb.x || entry.h !== lb.y) return null;
    const W = lb.x, H = lb.y, old = entry.data, d = lb.data;
    let x0 = W, y0 = H, x1 = -1, y1 = -1;
    for (let y = 0; y < H; y++) {
      const row = y * W;
      for (let x = 0; x < W; x++) {
        if (old[row + x] === d[row + x]) continue;
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      }
    }
    if (x1 < 0) {
      const i = state.undo.indexOf(entry);
      if (i >= 0) state.undo.splice(i, 1);
      return null;
    }
    const w = x1 - x0 + 1, h = y1 - y0 + 1, box = new Uint16Array(w * h);
    for (let r = 0; r < h; r++) box.set(old.subarray((y0 + r) * W + x0, (y0 + r) * W + x0 + w), r * w);
    Object.assign(entry, { x0, y0, w, h, data: box });
    return [x0, y0, x1, y1];
  }

  // A stack was requested (toolbar, PageUp / PageDown, selector, or Python)
  // but its slice has not arrived: the shown slice belongs to another stack,
  // so edits on it are refused (R4-01). Untagged slices cannot tell.
  const loading = () => !!P0.lab && P0.lab.stack !== null && P0.lab.stack !== (model.get("stack") ?? 0);
  function loadingMsg() {
    const k = model.get("stack") ?? 0;
    const name = (model.get("stack_names") || [])[k] ?? `stack ${k}`;
    return `loading ${name}: edits paused until its slice arrives`;
  }
  function syncLoading() {
    const on = loading();
    if (on === root.classList.contains("lbl-loading")) return;
    root.classList.toggle("lbl-loading", on);
    setStatus(on ? loadingMsg() : `${(model.get("stack_names") || [])[model.get("stack") ?? 0] ?? "stack"} loaded`);
  }

  // Labels have no C axis: in a panel with C as rows or columns every C line
  // holds the same labels. Spread the pixels changed since P.base (the panel as
  // Python has it) along C, the last changed line winning (as Python reads it).
  function bcastC(P) {
    if (!hasC(P) || !P.base || !P.lab || P.base.length !== P.lab.data.length) return false;
    const lb = P.lab, W = lb.x, d = lb.data, byRows = P.rows === "C";
    const nC = byRows ? lb.y : W, nO = byRows ? W : lb.y;
    const at = (c, o) => (byRows ? c * W + o : o * W + c);
    let any = false;
    for (let o = 0; o < nO; o++) {
      let v = -1;
      for (let c = 0; c < nC; c++) { const q = at(c, o); if (d[q] !== P.base[q]) v = d[q]; }
      if (v < 0) continue;
      for (let c = 0; c < nC; c++) d[at(c, o)] = v;
      any = true;
    }
    return any;
  }
  const rebase = (P) => { if (hasC(P) && P.lab) P.base = P.lab.data.slice(); };

  function send(P) {
    const lb = P.lab;
    if (bcastC(P)) drawLabels(P);
    rebase(P);
    state.lastSent = encodeLabels(lb);
    model.set("labels_from_js", state.lastSent);
    model.save_changes();
    propagate(P);
  }

  // Ortho: copy panel P's plane into the other panels where they cross it (a
  // line along the third axis), and redraw what changed there. Python stores
  // the whole plane, so the panels and the volume agree without an echo.
  function propagate(P) {
    if (!isOrtho || !P.lab) return;
    const ext = (Q, a) => (Q.rows === a ? Q.lab.y : Q.cols === a ? Q.lab.x : null);
    for (const Q of panels) {
      if (Q === P || !Q.lab || Q.lab.stack !== P.lab.stack || Q.lab.epoch !== P.lab.epoch) continue;
      const t = ortho.replace(P.normal, "").replace(Q.normal, "");
      const n = ext(P, t);
      // planes of another geometry (a stack switch in flight) do not cross
      if (n !== ext(Q, t) || P.lab.z >= ext(Q, P.normal) || Q.lab.z >= ext(P, Q.normal)) continue;
      const co = { [P.normal]: P.lab.z, [Q.normal]: Q.lab.z };
      let lo = Infinity, hi = -1;
      for (let v = 0; v < n; v++) {
        co[t] = v;
        const src = P.lab.data[co[P.rows] * P.lab.x + co[P.cols]];
        const q = co[Q.rows] * Q.lab.x + co[Q.cols];
        if (Q.lab.data[q] === src) continue;
        Q.lab.data[q] = src;
        if (v < lo) lo = v; if (v > hi) hi = v;
      }
      if (hi < 0) continue;
      if (bcastC(Q)) { rebase(Q); drawLabels(Q); continue; } // the line spread along Q's C axis
      rebase(Q);
      const box = Q.cols === t ? [lo, co[Q.rows], hi, co[Q.rows]] : [co[Q.cols], lo, co[Q.cols], hi];
      drawLabels(Q, pad(box, redrawMargin()));
    }
  }

  function onForeignLabels() {
    // Another view of this model (JupyterLab "new view for output", the widget
    // displayed twice, another browser tab) sent its edited slice. Adopt it, so
    // this view's next stroke does not send back a stale copy that erases it.
    // Pixels of a stroke in progress here keep this view's values.
    const v = model.get("labels_from_js");
    if (!v || v === state.lastSent) return;
    const lb = decodeLabels(v);
    if (!lb) return;
    const P = isOrtho ? panels[lb.panel ?? -1] : P0;
    if (!P || !P.lab) return;
    if (lb.z !== P.lab.z || lb.x !== P.lab.x || lb.y !== P.lab.y) return;
    if (lb.stack !== P.lab.stack || lb.epoch !== P.lab.epoch) return; // another stack / labels version
    const d = P.lab.data, s = state.painting && state.sp === P ? state.stroke : null;
    for (let p = 0; p < d.length; p++) if (!s || !s[p]) d[p] = lb.data[p];
    if (!s) rebase(P);
    drawLabels(P);
    propagate(P);
  }

  function cancelStroke(why) {
    // The slice was replaced during a drag (Python changed z / stack / labels):
    // the stroke so far belongs to the old slice, so it is dropped rather than
    // split between two slices (or sent into another stack).
    if (!state.painting) return;
    state.painting = false;
    state.stroke = null;
    state.sp = null;
    const i = state.undo.indexOf(state.strokeUndo);
    if (i >= 0) state.undo.splice(i, 1);
    state.strokeUndo = null;
    setStatus(`stroke cancelled: ${why}`);
  }

  function trackRequest(req) {
    // n continues from the model's last request so a re-rendered view cannot
    // repeat an identical dict (which the host would not deliver as a change)
    const n = Math.max(state.trackN || 0, (model.get("track_request") || {}).n || 0) + 1;
    state.trackN = n;
    // the tag of the shown slice: Python refuses a request made on another stack
    const lb = P0.lab;
    const tag = lb && lb.stack !== null ? { stack: lb.stack, epoch: lb.epoch } : {};
    model.set("track_request", { ...req, ...tag, n });
    model.save_changes();
  }

  function syncTrackUndo() {
    // mirror Python's track-operation undo stack as markers in state.undo;
    // serials are unique per widget (never reused, across stacks too), so only
    // serials not mirrored yet are appended (in order), and a marker that fell
    // off the bounded undo stack is not re-added on top of later strokes
    // (which would undo that old op before them)
    const ids = model.get("track_undo_ids") || [];
    const live = new Set(ids);
    state.undo = state.undo.filter((u) => u.track === undefined || live.has(u.track));
    for (const s of ids) if (!state.trackLive.has(s)) state.undo.push({ track: s });
    state.trackLive = live;
    while (state.undo.length > UNDO_MAX) state.undo.shift();
  }

  function checkEpoch() {
    // Python bumps undo_epoch on a stack switch or set_labels: the slice
    // snapshots then belong to another stack or to replaced labels (ctrl+z
    // would write them into the shown stack). Drop them and rebuild the
    // track-op markers from the shown stack's track_undo_ids. Called from
    // every handler the update can reach first (hosts order keys freely).
    const ep = model.get("undo_epoch") ?? 0;
    if (ep === state.epoch) return false;
    state.epoch = ep;
    state.undo = [];
    state.trackLive = new Set();
    syncTrackUndo();
    return true;
  }

  function undo() {
    if (!P0.lab) return;
    for (let i = state.undo.length - 1; i >= 0; i--) {
      if (state.undo[i].track !== undefined) {
        // last operation was a whole-track merge/split: Python undoes it and
        // removes the marker via track_undo_ids
        trackRequest({ op: "undo", serial: state.undo[i].track });
        return;
      }
      const u = state.undo[i], P = panels[u.panel || 0], lb = P && P.lab;
      if (lb && u.z === lb.z) {
        // restore the entry's box (row by row) and redraw only around it
        for (let r = 0; r < u.h; r++) lb.data.set(u.data.subarray(r * u.w, (r + 1) * u.w), (u.y0 + r) * lb.x + u.x0);
        state.undo.splice(i, 1);
        drawLabels(P, pad([u.x0, u.y0, u.x0 + u.w - 1, u.y0 + u.h - 1], redrawMargin())); send(P);
        return;
      }
    }
    setStatus(isOrtho ? "nothing to undo on the shown planes" : "nothing to undo on this slice");
  }

  function clearSlice() {
    const P = zPanel;
    if (!P || !P.lab) return;
    if (loading()) { setStatus(loadingMsg()); return; }
    const entry = pushUndo(P);
    P.lab.data.fill(0);
    compactUndo(P, entry);
    drawLabels(P); send(P);
  }

  function setStatus(msg) { statusBar.textContent = msg; }

  // the z of voxel (x, y) of panel P (split starts there)
  const zOf = (P, x, y) => (isOrtho ? coordsOf(P, x, y).Z : P.lab.z);
  // ortho pointer readout: panel, voxel indices and their physical position
  function orthoReadout(P, x, y) {
    const co = coordsOf(P, x, y), s = spacing(), unit = model.get("ortho_unit") || "px";
    // physical positions of the Z / Y / X ortho letters; C by name, S / T by index only
    const ph = [...ortho].filter(physical), n = dims();
    const where = [...cursorLetters].filter((a) => n[a] > 1 || ortho.includes(a)).map((a) => {
      if (a === "C") return `c=${co.C} (${(model.get("channel_names") || [])[co.C] ?? `ch${co.C}`})`;
      return `${a.toLowerCase()}=${co[a]}`;
    }).join(" ");
    const um = ph.length
      ? ` (${ph.map((a) => a.toLowerCase()).join(", ")} = ${ph.map((a) => fmtVal(co[a] * s[a])).join(", ")} ${unit})` : "";
    return `${P.name} ${P.normal.toLowerCase()}=${P.lab.z}: ${where}${um} label=${P.lab.data[y * P.lab.x + x]}`;
  }

  viewport.addEventListener("contextmenu", (e) => e.preventDefault());
  viewport.addEventListener("pointerdown", (ev) => {
    viewport.focus({ preventScroll: true });
    if (!P0.lab) return;
    if (ev.button === 1 || ev.button === 2 || state.spaceDown) {
      state.panning = true; state.last = [ev.clientX, ev.clientY];
      viewport.setPointerCapture?.(ev.pointerId);
      return;
    }
    if (ev.button !== 0) return;
    const h = locate(ev);
    if (!h || !h.inside) return;
    const { P, x, y } = h, lb = P.lab;
    state.hit = P;
    // ortho: Alt+click / Alt+drag moves the cursor (along this panel's two axes)
    if (isOrtho && ev.altKey) {
      state.scrub = P;
      moveCursorTo(P, x, y);
      viewport.setPointerCapture?.(ev.pointerId);
      return;
    }
    // the shown slice is the previous stack's: every tool (the picker too) would act on it
    if (loading()) { setStatus(loadingMsg()); return; }
    const t = model.get("tool");
    // samples mode: a click tool (fill, picker, delete, merge, split) in the
    // padding is refused; a brush / eraser / background stroke may start
    // there and is clipped to the sample (stamp)
    const strokeTool = t === "brush" || t === "eraser" || t === "background";
    if (!strokeTool && !inRegion(regionOf(lb.z), x, y)) {
      setStatus(`${t} refused: padding, outside ${sampleName(lb.z)}`);
      return;
    }
    if (t === "picker") {
      const id = lb.data[y * lb.x + x];
      // the background id is never an active (cell) id: pick the background brush instead
      if (id === BG_ID && bgOn()) model.set("tool", "background");
      else model.set("active_label", id);
      model.save_changes();
      return;
    }
    // edits on hidden labels would be blind: refused (the picker above still works)
    if (!labelsShown()) { setStatus(`${t} refused: labels are hidden (v or the labels box shows them)`); return; }
    if (t === "delete") {
      const id = lb.data[y * lb.x + x];
      if (id === 0) { setStatus("delete: click on a mask"); return; }
      // shift+click: every slice; Python deletes (undoable via the track-op undo);
      // ortho: a click deletes in the clicked panel's plane (a C / S / T panel: as an
      // edit of that plane, with the panel's undo)
      if (isOrtho && !ev.shiftKey && !spatialPanel(P)) {
        const entry = pushUndo(P);
        for (let p = 0; p < lb.data.length; p++) if (lb.data[p] === id) lb.data[p] = 0;
        compactUndo(P, entry);
        drawLabels(P); send(P);
        setStatus(`deleted label ${id} in ${P.name} ${P.normal.toLowerCase()}=${lb.z}`);
        return;
      }
      trackRequest({ op: "delete", id, z: ev.shiftKey ? null : state.lab.z, ...(isOrtho && !ev.shiftKey ? { axis: P.normal } : {}) });
      return;
    }
    if (t === "merge" || t === "split") {
      const id = lb.data[y * lb.x + x];
      const active = model.get("active_label") ?? 0;
      if (id === 0) { setStatus(`${t}: click on a mask`); return; }
      if (id === BG_ID && bgOn()) { setStatus(`${t} refused: id ${BG_ID} is annotated background, not a cell`); return; }
      if (t === "split") { trackRequest({ op: "split", id, z: zOf(P, x, y) }); return; }
      if (active === 0) { setStatus("merge refused: active label is 0"); return; }
      if (active === id) { setStatus(`merge refused: clicked label ${id} is already the active label`); return; }
      trackRequest({ op: "merge", src: id, dst: active });
      return;
    }
    if (t === "fill") {
      const entry = pushUndo(P);
      if (floodFill(P, x, y)) {
        const box = compactUndo(P, entry);
        if (box) { drawLabels(P, pad(box, redrawMargin())); send(P); }
      } else state.undo.splice(state.undo.indexOf(entry), 1);
      return;
    }
    state.sp = P;
    state.strokeUndo = pushUndo(P);
    state.painting = true;
    state.stroke = new Uint8Array(lb.x * lb.y);
    state.last = [x, y];
    state.dirty = null;
    stamp(P, x, y);
    state.strokeBox = state.dirty;
    drawLabels(P, pad(state.dirty, redrawMargin()));
    viewport.setPointerCapture?.(ev.pointerId);
  });
  viewport.addEventListener("pointermove", (ev) => {
    if (state.panning) {
      state.userView = true; state.panX += ev.clientX - state.last[0]; state.panY += ev.clientY - state.last[1];
      state.last = [ev.clientX, ev.clientY];
      applyTransform();
      return;
    }
    if (!P0.lab) return;
    if (state.scrub) {
      const [x, y] = toPixel(state.scrub, ev);
      moveCursorTo(state.scrub, x, y);
      return;
    }
    let P, x, y;
    if (state.painting) {
      P = state.sp;
      [x, y] = toPixel(P, ev);
    } else {
      const h = locate(ev);
      if (!h) { state.hover = null; drawCursor(); return; }
      ({ P, x, y } = h);
    }
    state.cursor = [x, y];
    state.hover = { P, x, y };
    const lb = P.lab;
    if (state.painting) {
      state.dirty = null;
      line(P, state.last[0], state.last[1], x, y);
      state.last = [x, y];
      const b = state.dirty;
      state.strokeBox = grow(state.strokeBox, b[0], b[1], b[2], b[3]);
      drawLabels(P, pad(b, redrawMargin())); // only around this segment
    }
    drawCursor();
    const inside = x >= 0 && y >= 0 && x < lb.x && y < lb.y;
    // the readout replaces any refusal message: it says itself that the labels are hidden
    const hidden = labelsShown() ? "" : " | labels hidden (v): edits refused";
    if (loading()) setStatus(loadingMsg());
    else if (inside && !inRegion(regionOf(lb.z), x, y)) setStatus(`${sampleName(lb.z)}: padding (outside the sample)`);
    else if (inside && isOrtho) setStatus(orthoReadout(P, x, y) + hidden);
    else if (inside) setStatus(`z=${lb.z} y=${y} x=${x} label=${lb.data[y * lb.x + x]}` + hidden);
  });
  const endStroke = () => {
    if (state.panning) { state.panning = false; return; }
    if (state.scrub) { state.scrub = null; return; }
    if (!state.painting) return;
    if (loading()) { cancelStroke("the stack changed"); return; }
    const P = state.sp;
    state.painting = false;
    state.sp = null;
    // only the cell brush closes and fills strokes; background strokes stay open scribbles
    if (model.get("tool") === "brush" && model.get("auto_fill")) fillEnclosed(P);
    state.stroke = null;
    // the fill stays inside the stroke's box + 1; redraw just that
    drawLabels(P, pad(state.strokeBox, redrawMargin() + 1));
    compactUndo(P, state.strokeUndo);
    state.strokeUndo = null;
    state.strokeBox = null;
    send(P);
  };
  viewport.addEventListener("pointerup", endStroke);
  viewport.addEventListener("pointercancel", endStroke);
  viewport.addEventListener("pointerleave", () => { state.cursor = null; state.hover = null; drawCursor(); });
  // Input capture (D17). A plain wheel zooms only while the viewport has focus
  // (after a click on it, or tabbing to it), so a notebook can be scrolled past
  // the widget; ctrl/meta + wheel (a trackpad pinch sets ctrlKey) always zooms.
  viewport.addEventListener("focus", () => { state.focused = true; });
  viewport.addEventListener("blur", () => { state.focused = false; state.spaceDown = false; });
  viewport.addEventListener("wheel", (ev) => {
    if (!P0.img && !(isOrtho && panels.some((P) => P.img))) return;
    if (!(ev.ctrlKey || ev.metaKey) && !state.focused) return; // let the page scroll
    ev.preventDefault();
    const r = viewport.getBoundingClientRect();
    const mx = ev.clientX - r.left, my = ev.clientY - r.top;
    const f = Math.exp(-ev.deltaY * 0.0015);
    const nz = Math.min(Math.max(state.zoom * f, 0.05), 64);
    state.panX = mx - (mx - state.panX) * (nz / state.zoom);
    state.panY = my - (my - state.panY) * (nz / state.zoom);
    state.zoom = nz; state.userView = true;
    applyTransform();
  }, { passive: false });
  // Keys act only on the focused viewport. Every key the widget handles is
  // stopped here (preventDefault + stopPropagation), so it never reaches the
  // host: JupyterLab's command mode maps b, x, m, 0 0, 1-6, z, Up / Down to
  // cell commands. The viewport also carries data-lm-suppress-shortcuts, which
  // Lumino honours in both capture and bubble phase. Keys the widget does not
  // handle (and modified letters such as ctrl+s) go to the host unchanged.
  viewport.addEventListener("keydown", (ev) => {
    if (handleKey(ev)) { ev.preventDefault(); ev.stopPropagation(); }
  });
  // ArrowUp / ArrowDown: z, or in ortho mode the plane of the panel under the pointer (else panel 0)
  const stepPlane = (d) => (isOrtho ? stepAxis((state.hover?.P || P0).normal, d) : stepZ(d));
  function handleKey(ev) {
    const k = ev.key;
    if (k === " " && !ev.ctrlKey && !ev.metaKey && !ev.altKey) { state.spaceDown = true; return true; }
    if ((ev.ctrlKey || ev.metaKey) && !ev.altKey && k.toLowerCase() === "z") { undo(); return true; }
    if (ev.altKey && !ev.ctrlKey && !ev.metaKey && (k === "ArrowLeft" || k === "ArrowRight")) {
      // Alt+Left/Right step z (and must not trigger browser back/forward);
      // z / stack keys do nothing during a stroke, which belongs to one slice
      if (state.painting) return true;
      if (isOrtho) stepPlane(k === "ArrowRight" ? 1 : -1);
      else stepZ(k === "ArrowRight" ? 1 : -1);
      return true;
    }
    // everything else only without modifiers: ctrl+s / ctrl+f / ctrl+p belong to
    // the host (saving the notebook must not silently arm the split tool)
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return false;
    // not mid-stroke: the rest of the stroke would be painted blind
    if (k === "v") { if (!state.painting) { model.set("show_labels", !labelsShown()); model.save_changes(); } return true; }
    if (k === "o") { model.set("display", model.get("display") === "outlined" ? "filled" : "outlined"); model.save_changes(); return true; }
    if (isOrtho && k === "c") {
      // the cursor to the voxel under the pointer (the ortho viewers' key)
      if (state.hover && !state.painting) moveCursorTo(state.hover.P, state.hover.x, state.hover.y);
      return true;
    }
    if (isOrtho && k === "h") { model.set("show_crosshair", model.get("show_crosshair") === false); model.save_changes(); return true; }
    const map = { b: "brush", e: "eraser", f: "fill", p: "picker", x: "delete" };
    if (model.get("mode") !== "semantic") Object.assign(map, { m: "merge", s: "split" });
    if (bgOn()) map.g = "background";
    if (map[k]) { model.set("tool", map[k]); model.save_changes(); return true; }
    if (k === "[" || k === "]") {
      const r = Math.max(0, (model.get("brush_radius") ?? 2) + (k === "]" ? 1 : -1));
      model.set("brush_radius", r); model.save_changes(); return true;
    }
    if (k === "n") { model.set("new_label_trigger", (model.get("new_label_trigger") || 0) + 1); model.save_changes(); return true; }
    if (k === "0") { fit(); return true; }
    if (/^[1-9]$/.test(k) && model.get("mode") === "semantic") {
      const id = parseInt(k);
      const cn = model.get("class_names") || [];
      if (id <= cn.length && (model.get("hidden_classes") || []).includes(cn[id - 1])) setStatus(`class ${id} (${cn[id - 1]}) is hidden`);
      else if (id <= cn.length) { model.set("active_label", id); model.save_changes(); }
      return true;
    }
    if (k === "PageUp" || k === "PageDown") { if (!state.painting) stepStack(k === "PageDown" ? 1 : -1); return true; }
    if (k === "ArrowUp" || k === "ArrowDown") { if (!state.painting) stepPlane(k === "ArrowUp" ? 1 : -1); return true; }
    return false;
  }
  function stepStack(d) {
    const n = (model.get("stack_names") || []).length;
    if (n < 2) return;
    model.set("stack", (((model.get("stack") ?? 0) + d) % n + n) % n); model.save_changes();
  }
  function stepZ(dz) {
    const nz = (model.get("z") ?? 0) + dz;
    model.set("z", Math.min(Math.max(nz, 0), (model.get("shape_zyx") || [1])[0] - 1)); model.save_changes();
  }
  viewport.addEventListener("keyup", (ev) => { if (ev.key === " ") state.spaceDown = false; });

  // ------------------------------------------------------------ model sync
  function syncControls() {
    const t = model.get("tool");
    for (const [name, b] of Object.entries(toolBtns)) b.classList.toggle("lbl-active", name === t);
    const sem = model.get("mode") === "semantic";
    for (const e of [labelInput, newBtn, keepLbl, extentSpan, toolBtns.merge, toolBtns.split]) e.style.display = sem ? "none" : "";
    toolBtns.background.style.display = bgOn() ? "" : "none";
    labelInput.max = String(maxCellId());
    countsBar.textContent = model.get("counts_text") || "";
    classSelect.style.display = sem ? "" : "none";
    const names = model.get("class_names") || [];
    const a = model.get("active_label") ?? 1;
    // hidden classes (hidden_classes) are left out of the menu, ids unchanged; a hidden class
    // that is active (the picker tool picked one) stays listed while it is active
    const hidden = new Set(model.get("hidden_classes") || []);
    const shown = names.map((n, i) => [n, i + 1]).filter(([n, id]) => !hidden.has(n) || id === a);
    const selKey = JSON.stringify(shown);
    if (classSelect.dataset.key !== selKey) {
      classSelect.dataset.key = selKey;
      classSelect.innerHTML = "";
      classSelect.appendChild(el("option", { value: "0", text: "0: unlabelled" }));
      shown.forEach(([n, id]) => classSelect.appendChild(el("option", { value: String(id), text: `${id}: ${n}` + (hidden.has(n) ? " (hidden)" : "") })));
    }
    labelInput.value = String(a);
    classSelect.value = String(a);
    radius.value = String(model.get("brush_radius") ?? 2);
    opacity.value = String(Math.round(100 * (model.get("opacity") ?? 0.45)));
    fillCb.checked = !!model.get("auto_fill");
    owCb.checked = !!model.get("overwrite");
    olCb.checked = model.get("display") === "outlined";
    adjCb.checked = !!model.get("show_adjacent");
    showCb.checked = labelsShown();
    xhCb.checked = model.get("show_crosshair") !== false;
    refreshLabelsRow();
    keepCb.checked = !model.get("auto_increment");
    extentSpan.textContent = model.get("active_label_extent") || "";
    const shp = model.get("shape_zyx") || [1, 1, 1];
    zSlider.max = String(Math.max(0, shp[0] - 1));
    zSlider.value = String(model.get("z") ?? 0);
    const zc = model.get("z") ?? 0, sm = samplesMode();
    zLabel.textContent = `${zc} / ${Math.max(0, shp[0] - 1)}` + (sm ? `: ${sampleName(zc)}` : "");
    zName.textContent = sm ? "sample" : "z";
    zPrev.title = sm ? "previous sample (ArrowDown)" : "previous slice (ArrowDown)";
    zNext.title = sm ? "next sample (ArrowUp)" : "next slice (ArrowUp)";
    zGroup.style.display = shp[0] > 1 && !isOrtho ? "" : "none";
    const sn = model.get("stack_names") || [];
    stackGroup.style.display = sn.length > 1 ? "" : "none";
    zRow.style.display = shp[0] > 1 || sn.length > 1 || isOrtho ? "" : "none";
    if (stackSel.options.length !== sn.length) {
      stackSel.innerHTML = "";
      sn.forEach((n, i) => stackSel.appendChild(el("option", { value: String(i), text: `${i + 1}/${sn.length} ${n}` })));
    }
    stackSel.value = String(model.get("stack") ?? 0);
    adjLbl.style.display = shp[0] > 1 && !sm && zPanel ? "" : "none"; // samples are unrelated: no z±1
    clearBtn.style.display = zPanel ? "" : "none";
    if (isOrtho) {
      const n = dims(), pos = cursorPos(), s = spacing(), unit = model.get("ortho_unit") || "px";
      const names = model.get("channel_names") || [], stacks = model.get("stack_names") || [];
      for (const ax of cursorLetters) {
        const r = axisRows[ax];
        r.g.style.display = n[ax] > 1 ? "" : "none";
        r.sl.max = String(Math.max(0, n[ax] - 1));
        r.sl.value = String(pos[ax]);
        const where = ax === "C" ? names[pos[ax]] ?? `ch${pos[ax]}`
          : ortho.includes(ax) && physical(ax) ? `${fmtVal(pos[ax] * s[ax])} ${unit}`
            : "ST".includes(ax) ? stacks[model.get("stack") ?? 0] ?? "" : "";
        r.txt.textContent = `${pos[ax]} / ${Math.max(0, n[ax] - 1)}` + (where ? ` (${where})` : "");
      }
      drawGlyph();
    }
    const st = model.get("status");
    if (st) setStatus(st);
  }

  function onImage(P) {
    const im = decodeImage(model.get(P.imgKey));
    if (!im) return;
    if (state.sp === P && P.lab && (im.z !== P.lab.z || im.x !== P.lab.x || im.y !== P.lab.y)) cancelStroke("the slice changed");
    P.img = im;
    compose(P);
  }
  function onLabels(P) {
    const lb = decodeLabels(model.get(P.labKey));
    if (!lb) return;
    checkEpoch();
    if (state.sp === P) cancelStroke("the slice was reloaded from Python");
    if (!P.lab || P.lab.z !== lb.z) state.undo = state.undo.filter((u) => u.track !== undefined || (u.panel || 0) !== P.k || u.z === lb.z);
    P.lab = lb;
    rebase(P);
    drawLabels(P);
    drawAdjacent(P);
    syncLoading();
    if (isOrtho) drawOverlay();
  }
  function onAdjacent() {
    state.prev = decodeLabels(model.get("labels_prev_to_js"));
    state.next = decodeLabels(model.get("labels_next_to_js"));
    drawAdjacent();
  }
  const forPanels = (fn) => () => panels.forEach(fn);

  const handlers = [
    ...panels.map((P) => [`change:${P.imgKey}`, () => onImage(P)]),
    ...panels.map((P) => [`change:${P.labKey}`, () => onLabels(P)]),
    ["change:labels_rev", forPanels(onLabels)],
    ["change:channel_visible change:solo_channel change:channel_colors change:gamma", () => { panels.forEach(compose); refreshChannels(); }],
    // a new range arrives as a re-quantised image_to_js; only the controls change here
    ["change:vmin change:vmax change:data_range", refreshChannels],
    ["change:labels_prev_to_js change:labels_next_to_js", onAdjacent],
    ["change:opacity change:outline_only change:display change:outline_px change:outline_border_px change:class_colors change:instance_palette change:mode change:background", () => { panels.forEach((P) => { drawLabels(P); drawAdjacent(P); }); syncControls(); }],
    ["change:show_adjacent", () => { drawAdjacent(); syncControls(); }],
    ["change:show_labels", () => { applyLabelVisibility(); syncControls(); }],
    ["change:track_undo_ids", () => { if (!checkEpoch()) syncTrackUndo(); }],
    ["change:undo_epoch", checkEpoch],
    // a stack switch requested here (PageDown, stack selector) reaches Python
    // later: drop the slice snapshots now, so a ctrl+z before Python's answer
    // cannot send the previous stack's slice into the new one (track markers
    // stay; Python refuses a serial that is not its top)
    ["change:stack", () => {
      state.undo = state.undo.filter((u) => u.track !== undefined);
      // an unsent drag of the old stack's range must not land on the new stack
      for (const k of Object.keys(pendingRange)) delete pendingRange[k];
      if (rangeTimer !== null) { clearTimeout(rangeTimer); rangeTimer = null; }
      refreshChannels();
      // edits wait for the new stack's slice (R4-01); a stroke in progress belonged to the old one
      if (loading()) cancelStroke("the stack changed");
      syncLoading();
    }],
    ["change:labels_from_js", onForeignLabels],
    ["change:tool change:active_label change:brush_radius change:auto_fill change:auto_increment change:overwrite change:z change:stack change:stack_names change:shape_zyx change:class_names change:hidden_classes change:status change:active_label_extent change:counts_text", () => { syncControls(); drawCursor(); }],
    ["change:channel_names", buildChannels],
    ["change:sample_regions change:sample_names", () => { panels.forEach(compose); syncControls(); }],
  ];
  if (isOrtho) {
    handlers.push(
      ["change:ortho_position change:show_crosshair change:ortho_unit", () => { syncControls(); drawOverlay(); }],
      // the panels' physical layout (another stack's shape or voxel sizes)
      ["change:ortho_spacing change:ortho_shape change:shape_zyx", () => { applyLayout(); refit(); syncControls(); }],
    );
  }
  for (const [evt, fn] of handlers) for (const e of evt.split(" ")) model.on(e, fn);

  buildChannels();
  applyLabelVisibility();
  syncControls();
  panels.forEach(onImage);
  panels.forEach(onLabels);
  onAdjacent();
  syncTrackUndo();
  requestAnimationFrame(fit);
  // A view rendered after strokes (page reload, the widget displayed again, a
  // second view) starts from labels_to_js, which Python does not update per
  // stroke: ask Python to re-send the slice if it is stale. Without a kernel
  // (static export) there is no comm to sync with.
  try {
    model.set("labels_resync", (model.get("labels_resync") || 0) + 1);
    model.save_changes();
  } catch (e) { /* no live kernel */ }

  // read-only diagnostics (tests): bytes held by the slice undo entries; ortho panels
  root.__lblDebug = {
    undoBytes: () => state.undo.reduce((s, u) => s + (u.data ? u.data.byteLength : 0), 0),
    panels: () => panels.map((P) => ({ k: P.k, normal: P.normal, rows: P.rows, cols: P.cols, name: P.name,
      z: P.lab ? P.lab.z : null, w: P.lab ? P.lab.x : null, h: P.lab ? P.lab.y : null })),
  };

  return () => {
    delete root.__lblDebug;
    flushRange(); // a drag cut short still reaches Python
    for (const [evt, fn] of handlers) for (const e of evt.split(" ")) model.off?.(e, fn);
    // a discarded view must not stay reachable (image, labels, undo snapshots)
    window.removeEventListener("resize", refit);
    ro?.disconnect();
    state.undo = [];
  };
}

export default { render };
