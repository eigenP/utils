// Front end of TrackSchemeWidget: a canvas lineage view in the spirit of
// Mastodon's TrackScheme (time runs down, one column per leaf cell).
//
// Wire format (``scheme``, little-endian, every field 4 bytes):
//   int32[5] header = (n_spots, n_branches, n_frames, t_min, version)
//   float32[n] col | int32[n] t | int32[n] parent | int32[n] branch_of
//   int32[nb+1] branch_ptr | int32[n] branch_spots | int32[nb] branch_parent
//   int32[nf+1] frame_ptr | int32[n] ids
// ``spot_rgb`` is uint8[3 n]. Spots are rows of the Python Lineage (sorted by t),
// so frame k's rows are frame_ptr[k]..frame_ptr[k+1].
//
// Level of detail: branches (cells) are drawn as vertical lines; spots are drawn
// only when rows and columns are >= SPOT_MIN_PX apart and few enough are visible;
// when columns are < 1.5 px apart the branches are aggregated per pixel column
// (one min..max time line per screen column), so a frame costs O(branches + width).
// Chrome is always white (color-scheme: light); geometry is set inline.

const HELP =
  "drag pan · wheel zoom (after a click) · shift+wheel columns · alt+wheel time · " +
  "click select · shift+click add · ↑/↓ parent/child · ←/→ neighbour in frame · " +
  ", . previous/next frame · f fit · c centre on selection · Esc clear";
const AX = 44;          // left margin for the time axis (CSS px)
const TOP = 12;         // top margin
const SPOT_MIN_PX = 5;  // draw spots when rows and columns are at least this far apart
const MAX_SPOTS_DRAWN = 150000;
const AGG_BELOW_PX = 1.5;

function asBytes(v) {
  if (!v) return null;
  if (v instanceof DataView) return new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
  if (v instanceof ArrayBuffer) return new Uint8Array(v);
  if (ArrayBuffer.isView(v)) return new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
  return null;
}

function decodeScheme(v) {
  const b = asBytes(v);
  if (!b || b.byteLength < 20) return null;
  const buf = b.slice().buffer; // own, 4-byte aligned copy
  const h = new Int32Array(buf, 0, 5);
  const [n, nb, nf, tMin] = h;
  let off = 20;
  const take = (Ctor, len) => {
    const a = new Ctor(buf, off, len);
    off += 4 * len;
    return a;
  };
  return {
    n, nb, nf, tMin,
    col: take(Float32Array, n),
    t: take(Int32Array, n),
    parent: take(Int32Array, n),
    branchOf: take(Int32Array, n),
    branchPtr: take(Int32Array, nb + 1),
    branchSpots: take(Int32Array, n),
    branchParent: take(Int32Array, nb),
    framePtr: take(Int32Array, nf + 1),
    ids: take(Int32Array, n),
  };
}

function niceStep(raw) {
  const p = Math.pow(10, Math.floor(Math.log10(Math.max(raw, 1e-9))));
  for (const m of [1, 2, 5, 10]) if (m * p >= raw) return m * p;
  return 10 * p;
}

export default {
  render({ model, el }) {
    el.classList.add("lineage-scheme");
    el.dataset.lmSuppressShortcuts = "true";
    el.style.display = "flex";
    el.style.flexDirection = "column";
    el.style.gap = "4px";

    // ---------------------------------------------------------------- toolbar
    const bar = document.createElement("div");
    bar.style.display = "flex";
    bar.style.alignItems = "center";
    bar.style.gap = "6px";
    bar.style.flexWrap = "wrap";
    const mkBtn = (label, title) => {
      const b = document.createElement("button");
      b.className = "lineage-btn";
      b.textContent = label;
      b.title = title;
      bar.appendChild(b);
      return b;
    };
    const fitBtn = mkBtn("Fit", "fit the whole lineage (f)");
    const prevBtn = mkBtn("◀", "previous frame (,)");
    const tSlider = document.createElement("input");
    tSlider.type = "range";
    tSlider.step = "1";
    tSlider.style.width = "180px";
    tSlider.setAttribute("aria-label", "current frame");
    bar.appendChild(tSlider);
    const nextBtn = mkBtn("▶", "next frame (.)");
    const tLabel = document.createElement("span");
    tLabel.className = "lineage-tlabel";
    tLabel.style.fontVariantNumeric = "tabular-nums";
    bar.appendChild(tLabel);
    const selLabel = document.createElement("span");
    selLabel.className = "lineage-muted";
    bar.appendChild(selLabel);
    el.appendChild(bar);

    // ---------------------------------------------------------------- canvas
    const wrap = document.createElement("div");
    wrap.style.position = "relative";
    wrap.style.width = "100%";
    wrap.style.overflow = "hidden";
    const canvas = document.createElement("canvas");
    canvas.tabIndex = 0;
    canvas.className = "lineage-canvas";
    canvas.style.display = "block";
    canvas.style.width = "100%";
    canvas.style.touchAction = "none";
    canvas.setAttribute("aria-label", "lineage tree");
    wrap.appendChild(canvas);
    el.appendChild(wrap);

    const status = document.createElement("div");
    status.className = "lineage-status";
    status.style.minHeight = "16px";
    status.textContent = HELP;
    el.appendChild(status);

    const ctx = canvas.getContext("2d");
    let S = decodeScheme(model.get("scheme"));
    let rgb = asBytes(model.get("spot_rgb"));
    const view = { c0: 0, kc: 10, t0: 0, kt: 10 };
    let W = 600;
    let H = model.get("height") || 500;
    let selected = new Set(model.get("selected") || []);
    let hover = -1;

    const sx = (c) => AX + (c - view.c0) * view.kc;
    const sy = (t) => TOP + (t - view.t0) * view.kt;
    const cAt = (x) => view.c0 + (x - AX) / view.kc;
    const tAt = (y) => view.t0 + (y - TOP) / view.kt;

    function nCols() {
      if (!S || S.n === 0) return 1;
      let m = 0;
      for (let b = 0; b < S.nb; b++) m = Math.max(m, S.col[S.branchSpots[S.branchPtr[b]]]);
      return m + 1;
    }
    let colsTotal = nCols();

    function fit() {
      if (!S) return;
      const nf = Math.max(1, S.nf);
      view.kc = Math.max(1e-3, (W - AX - 12) / colsTotal);
      view.kt = Math.max(1e-3, (H - TOP - 12) / nf);
      view.c0 = -0.5;
      view.t0 = S.tMin - 0.5;
    }

    let fitted = false;
    function resize() {
      const w = Math.max(200, Math.floor(wrap.clientWidth || 600));
      H = model.get("height") || 500;
      const dpr = window.devicePixelRatio || 1;
      if (w !== W || canvas.height !== Math.round(H * dpr)) {
        W = w;
        canvas.width = Math.round(W * dpr);
        canvas.height = Math.round(H * dpr);
        canvas.style.height = H + "px";
      }
      if (!fitted) { fit(); fitted = true; }
      draw();
    }

    function colorOf(i) {
      if (!rgb || rgb.length < 3 * (i + 1)) return "rgb(90,90,90)";
      return `rgb(${rgb[3 * i]},${rgb[3 * i + 1]},${rgb[3 * i + 2]})`;
    }

    function frameRows(t) {
      const k = t - S.tMin;
      if (k < 0 || k >= S.nf) return [0, 0];
      return [S.framePtr[k], S.framePtr[k + 1]];
    }

    function draw() {
      const dpr = window.devicePixelRatio || 1;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, W, H);
      if (!S || S.n === 0) {
        ctx.fillStyle = "#666";
        ctx.fillText("empty lineage", AX + 8, TOP + 16);
        return;
      }
      const cA = cAt(AX) - 1, cB = cAt(W) + 1;
      const tA = tAt(0) - 1, tB = tAt(H) + 1;
      const curT = model.get("current_t");

      // current frame band
      ctx.fillStyle = "rgba(45,108,223,0.12)";
      ctx.fillRect(AX, sy(curT - 0.5), W - AX, Math.max(1, view.kt));

      ctx.save();
      ctx.beginPath();
      ctx.rect(AX, 0, W - AX, H);
      ctx.clip();

      const spotsMode = view.kc >= SPOT_MIN_PX && view.kt >= SPOT_MIN_PX;
      if (view.kc >= AGG_BELOW_PX) {
        // one path per colour: branches and division connectors
        const paths = new Map();
        const pathFor = (i) => {
          const key = rgb ? (rgb[3 * i] << 16) | (rgb[3 * i + 1] << 8) | rgb[3 * i + 2] : 0;
          let p = paths.get(key);
          if (!p) { p = { path: new Path2D(), color: colorOf(i) }; paths.set(key, p); }
          return p.path;
        };
        for (let b = 0; b < S.nb; b++) {
          const f = S.branchSpots[S.branchPtr[b]];
          const l = S.branchSpots[S.branchPtr[b + 1] - 1];
          const c = S.col[f];
          const ta = S.t[f], tb = S.t[l];
          const pb = S.branchParent[b];
          let pc = c, pt = ta;
          if (pb >= 0) {
            const pl = S.branchSpots[S.branchPtr[pb + 1] - 1];
            pc = S.col[pl];
            pt = S.t[pl];
          }
          const lo = Math.min(c, pc), hi = Math.max(c, pc);
          if (hi < cA || lo > cB || tb < tA || pt > tB) continue;
          const p = pathFor(f);
          if (pb >= 0) { p.moveTo(sx(pc), sy(pt)); p.lineTo(sx(c), sy(ta)); }
          p.moveTo(sx(c), sy(ta));
          p.lineTo(sx(c), sy(tb) + (ta === tb ? 0.5 : 0));
        }
        ctx.lineWidth = spotsMode ? 1.5 : 1;
        for (const { path, color } of paths.values()) {
          ctx.strokeStyle = color;
          ctx.stroke(path);
        }
      } else {
        // aggregate: one min..max line per screen column
        const nx = Math.ceil(W - AX) + 1;
        const lo = new Float64Array(nx).fill(Infinity);
        const hi = new Float64Array(nx).fill(-Infinity);
        for (let b = 0; b < S.nb; b++) {
          const f = S.branchSpots[S.branchPtr[b]];
          const l = S.branchSpots[S.branchPtr[b + 1] - 1];
          const px = Math.round(sx(S.col[f]) - AX);
          if (px < 0 || px >= nx) continue;
          const pb = S.branchParent[b];
          const start = pb >= 0 ? S.t[S.branchSpots[S.branchPtr[pb + 1] - 1]] : S.t[f];
          if (start < lo[px]) lo[px] = start;
          if (S.t[l] > hi[px]) hi[px] = S.t[l];
        }
        const p = new Path2D();
        for (let k = 0; k < nx; k++) {
          if (hi[k] < lo[k]) continue;
          p.moveTo(AX + k + 0.5, sy(lo[k]));
          p.lineTo(AX + k + 0.5, sy(hi[k]) + 1);
        }
        ctx.strokeStyle = "rgb(80,80,80)";
        ctx.lineWidth = 1;
        ctx.stroke(p);
      }

      // spots
      let drawn = 0;
      if (spotsMode) {
        const r = Math.max(2, Math.min(8, 0.32 * Math.min(view.kc, view.kt)));
        const t0 = Math.max(S.tMin, Math.floor(tA)), t1 = Math.min(S.tMin + S.nf - 1, Math.ceil(tB));
        let budget = MAX_SPOTS_DRAWN;
        for (let t = t0; t <= t1 && budget > 0; t++) {
          const [a, b] = frameRows(t);
          for (let i = a; i < b && budget > 0; i++) {
            const c = S.col[i];
            if (c < cA || c > cB) continue;
            ctx.beginPath();
            ctx.arc(sx(c), sy(t), r, 0, 2 * Math.PI);
            ctx.fillStyle = colorOf(i);
            ctx.fill();
            ctx.lineWidth = 0.8;
            ctx.strokeStyle = "rgba(0,0,0,0.55)";
            ctx.stroke();
            budget--;
            drawn++;
          }
        }
      }

      // selection: whole branch thick, spot ring
      ctx.lineWidth = 3;
      ctx.strokeStyle = "rgba(255,0,255,0.95)";
      for (const i of selected) {
        if (i < 0 || i >= S.n) continue;
        const b = S.branchOf[i];
        const f = S.branchSpots[S.branchPtr[b]];
        const l = S.branchSpots[S.branchPtr[b + 1] - 1];
        ctx.beginPath();
        ctx.moveTo(sx(S.col[f]), sy(S.t[f]));
        ctx.lineTo(sx(S.col[f]), sy(S.t[l]) + 0.5);
        ctx.globalAlpha = 0.35;
        ctx.stroke();
        ctx.globalAlpha = 1;
        ctx.beginPath();
        ctx.arc(sx(S.col[i]), sy(S.t[i]), Math.max(5, Math.min(11, 0.45 * Math.min(view.kc, view.kt))), 0, 2 * Math.PI);
        ctx.stroke();
      }
      if (hover >= 0 && hover < S.n) {
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = "#000";
        ctx.beginPath();
        ctx.arc(sx(S.col[hover]), sy(S.t[hover]), 6, 0, 2 * Math.PI);
        ctx.stroke();
      }
      ctx.restore();

      // time axis
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, AX, H);
      ctx.strokeStyle = "#999";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(AX - 0.5, 0);
      ctx.lineTo(AX - 0.5, H);
      ctx.stroke();
      ctx.fillStyle = "#333";
      ctx.font = "11px system-ui, sans-serif";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const step = niceStep(28 / view.kt);
      for (let t = Math.ceil(tAt(0) / step) * step; t <= tAt(H); t += step) {
        const y = sy(t);
        ctx.fillText(String(t), AX - 6, y);
        ctx.beginPath();
        ctx.moveTo(AX - 3, y);
        ctx.lineTo(AX, y);
        ctx.stroke();
      }
      canvas.dataset.spotsDrawn = String(drawn);
      canvas.dataset.mode = spotsMode ? "spots" : view.kc >= AGG_BELOW_PX ? "branches" : "aggregate";
    }

    // ---------------------------------------------------------------- picking
    function branchSpotAt(b, t) {
      // spot of branch b closest in time to t (branch spots are in time order)
      let lo = S.branchPtr[b], hi = S.branchPtr[b + 1] - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (S.t[S.branchSpots[mid]] < t) lo = mid + 1; else hi = mid;
      }
      const a = S.branchSpots[lo];
      if (lo > S.branchPtr[b]) {
        const p = S.branchSpots[lo - 1];
        if (Math.abs(S.t[p] - t) <= Math.abs(S.t[a] - t)) return p;
      }
      return a;
    }

    function pick(x, y, radiusPx = 10) {
      if (!S || S.n === 0) return -1;
      const t = tAt(y);
      if (view.kc >= SPOT_MIN_PX && view.kt >= SPOT_MIN_PX) {
        let best = -1, bd = radiusPx * radiusPx;
        const tc = Math.round(t);
        for (let tt = tc - 1; tt <= tc + 1; tt++) {
          const [a, b] = frameRows(tt);
          for (let i = a; i < b; i++) {
            const dx = sx(S.col[i]) - x, dy = sy(S.t[i]) - y;
            const d = dx * dx + dy * dy;
            if (d < bd) { bd = d; best = i; }
          }
        }
        return best;
      }
      // branch mode: nearest branch column whose time span covers t
      let best = -1, bd = Math.max(4, radiusPx * 0.6);
      for (let b = 0; b < S.nb; b++) {
        const f = S.branchSpots[S.branchPtr[b]];
        const l = S.branchSpots[S.branchPtr[b + 1] - 1];
        if (t < S.t[f] - 0.5 || t > S.t[l] + 0.5) continue;
        const d = Math.abs(sx(S.col[f]) - x);
        if (d < bd) { bd = d; best = b; }
      }
      return best >= 0 ? branchSpotAt(best, Math.round(t)) : -1;
    }

    function describe(i) {
      if (i < 0) return HELP;
      const b = S.branchOf[i];
      const nb = S.branchPtr[b + 1] - S.branchPtr[b];
      return `spot id ${S.ids[i]} · t ${S.t[i]} · branch ${b} (${nb} spots) · column ${S.col[i]}`;
    }

    // ---------------------------------------------------------------- selection & time
    function pushSelection(rows, t) {
      selected = new Set(rows);
      model.set("selected", Array.from(selected));
      if (t !== undefined && t !== null) model.set("current_t", t);
      model.save_changes();
      updateLabels();
      draw();
    }

    function setT(t) {
      if (!S) return;
      const tt = Math.max(S.tMin, Math.min(S.tMin + S.nf - 1, t));
      if (tt === model.get("current_t")) return;
      model.set("current_t", tt);
      model.save_changes();
      updateLabels();
      draw();
    }

    function updateLabels() {
      if (!S) return;
      tSlider.min = String(S.tMin);
      tSlider.max = String(S.tMin + Math.max(0, S.nf - 1));
      tSlider.value = String(model.get("current_t"));
      tLabel.textContent = `t = ${model.get("current_t")}`;
      selLabel.textContent = selected.size ? `${selected.size} selected` : "";
    }

    function centreOn(i) {
      if (i < 0 || !S) return;
      view.c0 = S.col[i] - (W - AX) / (2 * view.kc);
      view.t0 = S.t[i] - (H - TOP) / (2 * view.kt);
    }

    function lastSelected() {
      let last = -1;
      for (const i of selected) last = i;
      return last;
    }

    // ---------------------------------------------------------------- events
    let drag = null;
    canvas.addEventListener("pointerdown", (e) => {
      canvas.focus();
      drag = { x: e.offsetX, y: e.offsetY, c0: view.c0, t0: view.t0, moved: false, id: e.pointerId };
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (drag) {
        const dx = e.offsetX - drag.x, dy = e.offsetY - drag.y;
        if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
        if (drag.moved) {
          view.c0 = drag.c0 - dx / view.kc;
          view.t0 = drag.t0 - dy / view.kt;
          draw();
        }
        return;
      }
      const h = pick(e.offsetX, e.offsetY);
      if (h !== hover) {
        hover = h;
        status.textContent = describe(h);
        draw();
      }
    });
    canvas.addEventListener("pointerup", (e) => {
      if (!drag) return;
      const wasDrag = drag.moved;
      drag = null;
      if (canvas.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
      if (wasDrag) return;
      const i = pick(e.offsetX, e.offsetY);
      if (i < 0) {
        if (!e.shiftKey) pushSelection([]);
        return;
      }
      if (e.shiftKey) {
        const s = new Set(selected);
        if (s.has(i)) s.delete(i); else s.add(i);
        pushSelection(Array.from(s), S.t[i]);
      } else {
        pushSelection([i], S.t[i]);
      }
    });
    canvas.addEventListener("pointerleave", () => {
      if (hover >= 0) { hover = -1; status.textContent = HELP; draw(); }
    });
    canvas.addEventListener("wheel", (e) => {
      if (document.activeElement !== canvas && !e.ctrlKey) return;  // let the notebook scroll
      e.preventDefault();
      const f = Math.exp(-e.deltaY * 0.0015);
      const c = cAt(e.offsetX), t = tAt(e.offsetY);
      if (!e.altKey) view.kc = Math.min(200, Math.max(1e-3, view.kc * f));
      if (!e.shiftKey) view.kt = Math.min(200, Math.max(1e-3, view.kt * f));
      view.c0 = c - (e.offsetX - AX) / view.kc;
      view.t0 = t - (e.offsetY - TOP) / view.kt;
      draw();
    }, { passive: false });
    canvas.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey) return;
      const i = lastSelected();
      let next = -2;
      switch (e.key) {
        case "f": fit(); draw(); break;
        case "c": centreOn(i); draw(); break;
        case "Escape": pushSelection([]); break;
        case ",": setT(model.get("current_t") - 1); break;
        case ".": setT(model.get("current_t") + 1); break;
        case "ArrowUp": if (i >= 0) next = S.parent[i]; break;
        case "ArrowDown": {
          if (i >= 0) {
            // first child: the earliest-row spot whose parent is i, in the next frames
            const b = S.branchOf[i];
            const lastOfBranch = S.branchSpots[S.branchPtr[b + 1] - 1];
            if (lastOfBranch !== i) {
              for (let k = S.branchPtr[b]; k < S.branchPtr[b + 1]; k++) if (S.branchSpots[k] === i) { next = S.branchSpots[k + 1]; break; }
            } else {
              for (let c = 0; c < S.nb; c++) if (S.branchParent[c] === b) { next = S.branchSpots[S.branchPtr[c]]; break; }
            }
          }
          break;
        }
        case "ArrowLeft":
        case "ArrowRight": {
          if (i >= 0) {
            const [a, b] = frameRows(S.t[i]);
            const dir = e.key === "ArrowRight" ? 1 : -1;
            let bd = Infinity;
            for (let j = a; j < b; j++) {
              const d = (S.col[j] - S.col[i]) * dir;
              if (d > 0 && d < bd) { bd = d; next = j; }
            }
          }
          break;
        }
        default: return;
      }
      e.preventDefault();
      e.stopPropagation();
      if (next >= 0) {
        pushSelection([next], S.t[next]);
        const x = sx(S.col[next]), y = sy(S.t[next]);
        if (x < AX || x > W || y < 0 || y > H) { centreOn(next); draw(); }
      }
    });

    fitBtn.addEventListener("click", () => { fit(); draw(); });
    prevBtn.addEventListener("click", () => setT(model.get("current_t") - 1));
    nextBtn.addEventListener("click", () => setT(model.get("current_t") + 1));
    tSlider.addEventListener("input", () => setT(parseInt(tSlider.value, 10)));

    const onScheme = () => {
      S = decodeScheme(model.get("scheme"));
      colsTotal = nCols();
      fit();
      updateLabels();
      draw();
    };
    const onRgb = () => { rgb = asBytes(model.get("spot_rgb")); draw(); };
    const onSelected = () => {
      selected = new Set(model.get("selected") || []);
      updateLabels();
      draw();
    };
    const onT = () => { updateLabels(); draw(); };
    const onCentre = () => { centreOn(lastSelected()); draw(); };
    const onHeight = () => resize();
    model.on("change:scheme", onScheme);
    model.on("change:spot_rgb", onRgb);
    model.on("change:selected", onSelected);
    model.on("change:current_t", onT);
    model.on("change:centre_request", onCentre);
    model.on("change:height", onHeight);

    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => resize()) : null;
    if (ro) ro.observe(wrap);
    W = 0;  // force the first resize to size the canvas
    resize();
    updateLabels();
    // expose for tests
    el.__lineage = { view, pick, draw, fit, sx, sy };

    return () => {
      if (ro) ro.disconnect();
      model.off("change:scheme", onScheme);
      model.off("change:spot_rgb", onRgb);
      model.off("change:selected", onSelected);
      model.off("change:current_t", onT);
      model.off("change:centre_request", onCentre);
      model.off("change:height", onHeight);
    };
  },
};
