# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "anywidget",
#     "traitlets",
#     "numpy",
#     "matplotlib",  # colour names -> hex
#     "tifffile",  # only for LabelAnnotator.save
# ]
# ///
"""Lightweight in-notebook label annotator (anywidget; Jupyter and marimo).

Paint instance masks (e.g. Cellpose training masks) or semantic class
scribbles (e.g. pixel-classifier training labels) on 2D slices of a
multichannel image, without napari.

Design
------
- The browser does all compositing and painting. Python sends the current
  z-slice once as 8-bit channels (display only) plus its uint16 labels; the
  browser sends the edited slice labels back after every stroke. Python keeps
  the authoritative label volume (stored as ``uint16``, returned as ``uint32``).
- Wire format (little-endian):
  image : ``uint32[4] = (z, C, Y, X)`` header, then ``C*Y*X`` ``uint8``
  labels: ``uint32[3] = (z, Y, X)`` header, optionally followed by the tag
  ``uint32[2] = (stack, labels version)``, then ``Y*X`` ``uint16``
  Labels > 65535 cannot be edited in the widget (checked on input).
  Ortho mode (``ortho="ZYX"``, ``"TYX"``, ...): three panels, each one plane
  through the cursor. Panel 0 travels in ``image_to_js`` / ``labels_to_js``,
  panels 1 and 2 in ``panel1_*`` / ``panel2_*``; the header's first field is
  the plane's index along the panel's normal axis, Y / X are the panel's
  rows / columns, and the tag is ``uint32[3] = (stack, labels version,
  panel)``. Edits come back as whole planes with that tag (one message per
  stroke). A panel with C as rows / columns carries all C channels, each
  nonzero on its own line only; its labels repeat along C.
- Stale edits (R4-01): Python tags the shown slice (``labels_to_js``) with
  the stack index and that stack's labels version (bumped by ``set_labels``);
  the browser echoes the tag of the slice it painted on in every edit
  (``labels_from_js``, and ``stack`` / ``epoch`` in ``track_request``), and
  Python ignores an edit whose tag is not the shown stack's current one
  (status message) instead of writing it into the shown stack. The browser
  also refuses edits from a stack request until the new slice has arrived.
  Untagged messages (Python API, tests) are applied as before.
- Display scaling (8-bit conversion) is for viewing only; exported images are
  the original, unscaled array. The 8-bit slice spans each channel's
  ``vmin``..``vmax`` in data units (default: the package's default display
  range, as in the ortho viewers); a range change re-quantises the slice in
  Python, the browser applies gamma and colour.
- Labels are always (Z)YX, whatever the spatial order of ``axes``.
- Ortho mode: Python sends only the panels whose plane changed (a cursor move
  along one axis re-sends one panel); the browser copies each edit into the
  other panels where their planes intersect, so Python never echoes strokes.
- The browser redraws only the dirty rectangle of each brush stamp and keeps
  its per-slice undo as bounding-box diffs. Keys act only while the image
  viewport has focus and do not reach the notebook; a plain wheel zooms only
  after the viewport was clicked.
- z-linking (instance mode): one id across z = one 3D object. Python also
  sends the labels of slices z-1 / z+1 (``labels_prev_to_js`` /
  ``labels_next_to_js``, same encoding, empty when out of range or when
  ``show_adjacent`` is off) for the onion-skin outlines. Whole-track edits
  (``merge_ids``, ``split_id``) run in Python on the full volume, requested by
  the browser through ``track_request``; they keep their own undo stack
  (``track_undo_ids`` mirrors it so the browser's undo can route to it).
  Deleting a whole mask (``delete_id``) is a track operation too.
- Samples mode (``samples=``): unrelated 2D samples of different sizes on one
  z slider. They are centred in one common (Y, X) and stacked along Z; each
  slice's valid region is ``sample_regions[z] = [y0, y1, x0, x1]``. Padding
  is drawn hatched, the browser clips edits to the region, and Python zeroes
  any label value outside it (``sample_labels`` cuts each sample back out).
- Annotated background (``background=True``, instance mode): the reserved id
  ``BACKGROUND_ID`` (65535, the largest wire id) marks pixels annotated as
  "not a cell", so a label volume has three states: 0 unannotated, 65535
  background, 1..65534 cells. ``labels_signed`` / ``save(signed=True)`` give
  the signed convention (-1 background) used for sparse Cellpose training.

- Chrome & inline geometry: UI chrome is always white/light
  (``label_annotator.css``, ``color-scheme: light``, ``#f0f0f0`` viewport
  surround, ``AXIS_INK`` text/glyphs on white, ``AXIS_RGB`` overlays on image,
  dark brush halo). JS sets geometry-critical styles inline (viewport
  ``position:relative; overflow:hidden``, stage ``transform-origin: 0 0``,
  absolute canvases) so hosts that skip ``_css`` still map paint coordinates
  accurately.
- Sync & state invariants: ``labels_from_js`` is ``traitlets.Any`` (buffers
  arrive as ``memoryview``) and resets to ``None`` after each message;
  ``labels_rev`` forces browser reload after Python volume edits; ``undo_epoch``
  clears browser slice snapshots on stack switch / ``set_labels`` (not track
  ops); track-op serials are widget-wide and never reused across stacks;
  ``_slice_hist`` caches per-slice ``(ids, counts)`` for ``_next_label``,
  ``counts()``, and z-extent; ``active_label`` <= 65535 and refuses
  ``BACKGROUND_ID``; letter hotkeys ignore ctrl/meta/alt; ``mode`` and
  ``background`` are read-only after construction; unknown or computed-trait
  kwargs raise ``TypeError``.
- Unified ``axes`` & samples: ``axes`` accepts any subset/order of ``STCZYX``
  (Y, X required; ``_check_axes``). ``T`` is split like ``S`` (warns only when
  ``T > 1``, entries named ``s<i> t<j>``). Entries with ``Z == 1`` everywhere
  enter samples mode (does not compose with stacks); instance ids stay unique
  across samples (``_shift_colliding_ids`` warns on input collisions,
  ``merge_ids`` refuses cross-sample ids, ``counts`` excludes padding).
- Visibility (``show_labels``): ``show_labels`` (``v`` key / *labels* row
  sharing ``opacity``) toggles CSS ``visibility`` on label and z+-1 canvases
  only (the only way to hide labels since background hatching and outlined
  borders remain visible at low opacity). Pointer edits except picker are
  refused while hidden.
- Ortho extras: ``ortho="ABC"`` accepts any three ``STCZYX`` letters; displays
  at physical aspect (``ortho_spacing``) with circular physical-µm brush and
  ``ortho_position`` cursor dict; ``S``/``T`` ortho requires equal entry shapes
  and sums all stacks' versions in the tag; ``C`` panels broadcast changed
  pixels along ``C`` (``bcastC``).
- Persistence & tests: ``save()`` writes tifffile axes (``YX``/``CYX``), µm
  X/Y resolution, and ``photometric='minisblack'`` (``save(stacks='all')``
  never mutates ``self.stack``). ``tests/test_label_annotator.py`` pins JS
  literals (``state.lab.z``, ``stepZ(k === "ArrowRight" ? 1 : -1)``), so keep
  the ``state.lab`` getter intact.

Requires numpy, anywidget, traitlets and matplotlib (colour names; all core
dependencies; also works in marimo WASM). ``tifffile`` is imported lazily by
``save``; DataArray input is unpacked by ``tnia_plotting_anywidgets``
(imported only then).
"""

from __future__ import annotations

import colorsys
import itertools
import re
import struct
import warnings
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import anywidget
import numpy as np
import traitlets

from ._conventions import (
    PALETTE,
    UM,
    _is_single_colour,
    _sample_and_extremes,
    channel_color_hex,
    default_colors,
    default_display_range,
    per_channel,
    resolve_pixel_sizes,
    robust_range,
)
from .labels_cmap_data import LABELS_CMAP_COLORS

_ASSETS = Path(__file__).parent
_IMG_HDR = struct.Struct("<4I")
_LBL_HDR = struct.Struct("<3I")
_LBL_TAG = struct.Struct("<2I")  # optional (stack, labels version) after _LBL_HDR (R4-01)
_LBL_TAG_PANEL = struct.Struct("<3I")  # ortho mode: (stack, labels version, panel) after _LBL_HDR
_MAX_WIRE_LABEL = np.iinfo(np.uint16).max
BACKGROUND_ID = _MAX_WIRE_LABEL  # reserved id for annotated background (background=True)
_TRACK_UNDO_MAX = 20  # whole-volume operations kept for undo
# ... and at most this many bytes of them (the newest one is always kept)
_TRACK_UNDO_MAX_BYTES = 512 * 2**20
# internal label storage: ids are at most 65535 (the uint16 wire), so uint16
# halves the memory of uint32; the public getters still return uint32 (R4-19)
_STORE = np.uint16

# The package palette (white, lime, magenta, ...), shared with the ortho viewers
# and cycled for more channels (D03). It used to start with magenta and fail
# above 8 channels.
_DEFAULT_CHANNEL_COLORS = PALETTE


def _check_hidden_classes(hidden, classes: list[str], mode: str) -> list[str]:
    """Validated ``hidden_classes``: names of ``classes`` (semantic mode), no duplicates, at least
    one class left shown. Returns the names in class order."""
    if isinstance(hidden, (str, bytes)):
        raise ValueError(f"hidden_classes must be a list of class names, got {hidden!r}")
    hidden = [str(h) for h in hidden]
    if not hidden:
        return []
    if mode != "semantic":
        raise ValueError("hidden_classes is for semantic mode (classes)")
    unknown = [h for h in hidden if h not in classes]
    if unknown:
        raise ValueError(f"hidden_classes {unknown} are not classes {classes}")
    if set(classes) <= set(hidden):
        raise ValueError("hidden_classes would hide every class")
    return [c for c in classes if c in set(hidden)]


def _class_palette(n: int) -> list[str]:
    """Distinct colours for semantic classes (golden-ratio hue steps)."""
    out = []
    for i in range(n):
        r, g, b = colorsys.hsv_to_rgb((0.11 + i * 0.618034) % 1.0, 0.75, 1.0)
        out.append("#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255)))
    return out


def _color_hex(c) -> str:
    """Hex colour for the browser from a colour or colormap name ('gray' -> its end colour, white).

    The package's one resolver (``_conventions.channel_color_hex``): colormap
    names win over CSS names, RGB(A) tuples and registered Colormap instances
    work, an unregistered instance raises TypeError, other values ValueError.
    """
    return channel_color_hex(c)


def _channel_colors(given, c: int) -> list[str]:
    """``c`` hex colours: ``given`` (None, or up to ``c`` entries) padded with unused palette colours, cycled."""
    if given is None:
        given = []
    elif _is_single_colour(given):
        given = [given]
    else:
        given = list(given)
    if len(given) > c:
        raise ValueError(f"need {c} channel names/colors, got {len(given)} colors")
    # the viewers' rule (_conventions.default_colors): unused palette colours, compared by resolved colour
    return [channel_color_hex(s) for s in default_colors(given, c)]


def _is_dataarray(x) -> bool:
    return hasattr(x, "dims") and hasattr(x, "isel") and hasattr(x, "coords")


_AXES = "STCZYX"  # the package's axis letters (image_io's STCZYX)


def _check_axes(axes: str) -> str:
    """Upper-cased ``axes``; letters from STCZYX, none repeated, Y and X present."""
    a = str(axes).upper()
    bad = set(a) - set(_AXES)
    if bad or len(set(a)) != len(a) or not {"Y", "X"} <= set(a):
        raise ValueError(f"axes={axes!r}: use each of the letters {_AXES} at most once, including Y and X")
    return a


def _where(path, what="image") -> str:
    return what + "".join(f"[{i}]" for i in path)


def _nest_depth(obj, path=(), what="image") -> int:
    """Number of list / tuple levels above the arrays; every branch must nest equally deep."""
    if not isinstance(obj, (list, tuple)):
        return 0
    if len(obj) == 0:
        raise ValueError(f"{_where(path, what)}: empty list")
    ds = [_nest_depth(o, path + (i,), what) for i, o in enumerate(obj)]
    if len(set(ds)) != 1:
        raise ValueError(f"{_where(path, what)}: items nest to different depths {ds}")
    return 1 + ds[0]


def _leaf(x, letters: str, path, what="image"):
    """One array of a (nested) input, checked against ``letters``: an ndarray, or a DataArray in that dim order.

    A DataArray must have every letter as a dim; its other dims must have
    size 1 (they are dropped).
    """
    if _is_dataarray(x):
        dims = [str(d) for d in x.dims]
        missing = [a for a in letters if a not in dims]
        if missing:
            raise ValueError(f"{_where(path, what)}: DataArray dims {tuple(dims)} lack {''.join(missing)} "
                             f"(expected {letters!r})")
        extra = [d for d in dims if d not in letters]
        for d in extra:
            if x.sizes[d] != 1:
                raise ValueError(f"{_where(path, what)}: DataArray dim {d!r} has size {x.sizes[d]} but is not in "
                                 f"the expected letters {letters!r}")
        return x.isel({d: 0 for d in extra}).transpose(*letters)
    a = np.asarray(x)
    if a.ndim != len(letters):
        raise ValueError(f"{_where(path, what)}: shape {a.shape} has {a.ndim} dims, expected {len(letters)} ({letters!r})")
    return a


def _assemble(obj, letters: str, path=(), what="image"):
    """A (nested) list consuming the leading ``letters`` stacked into one array with dims ``letters``.

    Items of one list must have equal shapes (only S entries may differ, and
    they are split before this). A lone array or DataArray is returned as is
    (a DataArray keeps its coordinates); stacked DataArrays become ndarrays.
    """
    if not isinstance(obj, (list, tuple)):
        return _leaf(obj, letters, path, what)
    items = [_assemble(o, letters[1:], path + (i,), what) for i, o in enumerate(obj)]
    vals = [np.asarray(i.values) if _is_dataarray(i) else i for i in items]
    shapes = {v.shape for v in vals}
    if len(shapes) != 1:
        raise ValueError(f"{_where(path, what)}: the {letters[0]} items have different shapes "
                         f"{[v.shape for v in vals]} (only S entries, i.e. samples or stacks, may differ in size)")
    return np.stack(vals)


def _take(obj, k: int, s: int, path=(), what="image"):
    """``obj`` with index ``s`` taken at list level ``k`` (the S level)."""
    if k == 0:
        return obj[s]
    return [_take(o, k - 1, s, path + (i,), what) for i, o in enumerate(obj)]


def _level_len(obj, k: int, path=(), what="image") -> int:
    """Length of every list at level ``k`` (they must agree)."""
    if k == 0:
        return len(obj)
    ns = {_level_len(o, k - 1, path + (i,), what) for i, o in enumerate(obj)}
    if len(ns) != 1:
        raise ValueError(f"{_where(path, what)}: the S lists have different lengths {sorted(ns)}")
    return ns.pop()


def _size(a, letters: str, letter: str) -> int:
    if letter not in letters:
        return 1
    return int(a.sizes[letter]) if _is_dataarray(a) else int(a.shape[letters.index(letter)])


def _split_on(obj, letters: str, depth: int, letter: str):
    """Split ``obj`` (lists consume ``letters[:depth]``) along ``letter``: ``(parts, rest letters, rest depth)``."""
    i, rest = letters.index(letter), letters.replace(letter, "")
    if i < depth:  # a list level: take each index there
        n = _level_len(obj, i)
        return [_take(obj, i, k) for k in range(n)], rest, depth - 1
    whole = _assemble(obj, letters)  # inside the arrays: one array, split by index
    n, ax = _size(whole, letters, letter), letters.index(letter)
    parts = [whole.isel({letter: k}) if _is_dataarray(whole) else np.take(whole, k, axis=ax) for k in range(n)]
    return parts, rest, 0


def _split_input(image, axes, t_is_axis: bool = False):
    """The unified input rule (STCZYX ``axes`` for the full logical data, however it is passed).

    ``axes`` lists the letters of the whole input. A list / tuple consumes the
    leading letter, each nesting level the next one; the arrays at the bottom
    must have the remaining letters (ndarrays: ``ndim``; DataArrays: those
    dims, other dims of size 1). A DataArray's dims are its axes (``axes`` may
    be omitted; if given, it must name the same dims).

    S and T are entry axes: T is treated as another S (maintainer, 2026-12;
    a ``UserWarning`` says so whenever T has size > 1; a size-1 T, as in every
    ``image_io`` STCZYX DataArray, is dropped silently). The entries are the
    S x T combinations in the order of the letters in ``axes`` (the outer,
    i.e. earlier, letter varies slowest: S-major for STCZYX).

    Returns ``(entries, letters, has_entries, default_names, grid)``: one
    array (or DataArray) per entry with dims ``letters`` (S and T removed), or
    a single entry without S / T > 1; ``default_names`` is ``["s0 t0", ...]``
    (``"t0"`` without S) when T > 1, else None; ``grid`` is ``[(letter,
    size), ...]`` of the S / T letters in entry order (entry index = their
    C-order ravel), which ortho mode uses for an S / T panel axis
    (``t_is_axis``: T is an ortho axis, so no "T is treated as S" warning).
    """
    if _is_dataarray(image) and not isinstance(image, (list, tuple)):
        dims = [str(d) for d in image.dims]
        own = "".join(d for d in dims if d in _AXES)  # size-1 C / Z stay (channel names, samples)
        if axes is not None:
            a = _check_axes(axes)
            extra = [d for d in dims if d not in a and image.sizes[d] != 1]
            if set(a) - set(dims) or extra:
                raise ValueError(f"axes={axes!r} does not match the DataArray's dims {tuple(dims)} "
                                 "(dims not in axes must have size 1)")
            own = a
        letters = "".join(d for d in dims if d in own)  # the DataArray's own order
        image = _leaf(image, letters, (), "image")
    else:
        if axes is None:
            raise ValueError("pass axes= (letters from STCZYX, e.g. 'SCYX') for this input")
        letters = _check_axes(axes)
    depth = _nest_depth(image)
    if depth > len(letters) - 2:
        raise ValueError(f"image nests {depth} lists deep but axes={letters!r} leaves fewer than Y, X for the arrays")
    # entries: (object, letters, depth, index per entry letter), split outer letter first
    entries = [(image, letters, depth, ())]
    order = [a for a in letters if a in "ST"]
    t_size = 1
    grid = []
    for letter in order:
        nxt = []
        for obj, lt, d, idx in entries:
            parts, rest, d2 = _split_on(obj, lt, d, letter)
            if letter == "T":
                t_size = len(parts)
            nxt += [(p, rest, d2, idx + ((letter, k),)) for k, p in enumerate(parts)]
        grid.append((letter, len(nxt) // max(1, len(entries))))
        entries = nxt
    if t_size > 1 and not t_is_axis:
        warnings.warn(
            f"image has T of size {t_size}: LabelAnnotator treats T as another sample / stack axis (like S), "
            "for display and annotation, not as time; entries follow the order of the letters in axes "
            "(outer first) and are named 's<i> t<j>'", UserWarning, stacklevel=3)
    has_entries = "S" in letters or t_size > 1
    out, rest = [], letters.replace("S", "").replace("T", "")
    for obj, lt, d, idx in entries:
        out.append(_assemble(obj, lt, tuple(k for _, k in idx)))
    names = None
    if t_size > 1:
        names = [" ".join(f"{letter.lower()}{k}" for letter, k in idx) for *_, idx in entries]
    return out, rest, has_entries, names, grid


def _entry_labels(labels, n: int):
    """Labels for ``n`` S / T entries: a (nested) list with one entry per item (None allowed), flattened in
    entry order, or an array whose leading axes are the entry axes (reshaped to ``n`` entries)."""
    if labels is None:
        return None
    if isinstance(labels, (list, tuple)):
        flat = []

        def walk(x):
            if isinstance(x, (list, tuple)):
                for y in x:
                    walk(y)
            else:
                flat.append(x)

        walk(labels)
        if len(flat) != n:
            raise ValueError(f"labels: {len(flat)} entries for {n} samples / stacks")
        return flat
    arr = np.asarray(labels)
    prod = 1
    for k, m in enumerate(arr.shape):
        prod *= m
        if prod == n:
            return list(arr.reshape((n,) + arr.shape[k + 1:]))
    raise ValueError(f"labels of shape {arr.shape} do not split into {n} samples / stacks along leading axes")


def _uses_unified_axes(image, axes) -> bool:
    """True when the input needs the unified STCZYX rule rather than the older forms.

    Older forms (unchanged): one array with CZYX ``axes``; one DataArray with
    S and T of size 1; a list of stacks where ``axes`` describes each item
    (or each DataArray item carries its dims).
    """
    if axes is not None and set(str(axes).upper()) & set("ST"):
        return True
    if isinstance(image, (list, tuple)):
        if axes is None:
            return False  # older list of stacks (2D arrays or DataArrays)
        depth = _nest_depth(image)
        leaf = image
        for _ in range(depth):
            leaf = leaf[0]
        if _is_dataarray(leaf):
            return depth > 1 or not set(str(axes).upper()) <= {str(d) for d in leaf.dims}
        return not (depth == 1 and np.ndim(leaf) == len(axes))
    if _is_dataarray(image):
        return any(str(d) in "ST" and image.sizes[d] > 1 for d in image.dims)
    return False


def _unpack(image, axes, colors, names, pixel_sizes):
    """One stack as ``(CZYX view, input axes, colors, names, pixel_sizes)``.

    A DataArray goes through the ortho viewers' ``_viewer_input_from_xarray``
    (one rule for both: other dims must have size 1; names, colours and pixel
    sizes come from the coordinates unless given; a missing colour entry
    takes a palette colour without dropping the others).
    """
    if _is_dataarray(image):
        # imported lazily: only DataArray input needs it (xarray is then installed)
        from .tnia_plotting_anywidgets import _viewer_input_from_xarray

        out, colors, names, pixel_sizes = _viewer_input_from_xarray(image, colors, names, pixel_sizes)
        spatial = "".join(d for d in "ZYX" if d in image.dims)
        if isinstance(out, list):
            image, axes = np.stack(out), "C" + spatial
        else:
            image, axes = out, spatial
    czyx, input_axes = _to_czyx(image, axes)
    return czyx, input_axes, colors, names, pixel_sizes


def _parse_pixel_sizes(ps, has_z: bool = True) -> dict:
    """``{'Z', 'Y', 'X', 'unit'}`` in µm (None where unknown), by the package's pixel-size parser.

    An image without a Z axis also takes a ``(Y, X)`` pair (or a ZYX triple,
    whose Z is ignored); an image with Z needs ``(Z, Y, X)``.
    """
    if ps is None:
        return {"Z": None, "Y": None, "X": None, "unit": UM}
    values, _, unit = resolve_pixel_sizes(ps, 3 if has_z else 2, fill_z=False, warn=False, stacklevel=4)
    if not has_z:
        values = (None, *values)
    return {"Z": values[0], "Y": values[1], "X": values[2], "unit": unit}


def _channel_ranges(czyx: np.ndarray, percentiles, vmin, vmax, values=None):
    """Per channel: the automatic range, the start range and the slider range.

    Returns ``(auto, vmin, vmax, data_range)``: ``auto`` the default display
    limits (data units), ``vmin``/``vmax`` the given values (None entries take
    ``auto``), and ``data_range`` ``[lo, hi, step, auto_lo, auto_hi]`` for the
    browser's sliders (the finite data extent, widened to hold the range).
    ``values`` (one array per channel) replaces ``czyx[i]`` for the statistics,
    e.g. the samples' own pixels without the padding.
    """
    c = czyx.shape[0]
    src = czyx if values is None else values
    auto = [_display_limits(src[i], percentiles) for i in range(c)]
    lo_in, hi_in = per_channel(vmin, c, "vmin"), per_channel(vmax, c, "vmax")
    vmin_out, vmax_out, ranges = [], [], []
    integer = czyx.dtype.kind in "iub"
    for i in range(c):
        a_lo, a_hi = auto[i]
        lo = a_lo if lo_in[i] is None else _finite(lo_in[i], "vmin")
        hi = a_hi if hi_in[i] is None else _finite(hi_in[i], "vmax")
        if hi <= lo:
            raise ValueError(f"channel {i}: vmax ({hi}) must exceed vmin ({lo})")
        _, mn, mx = _sample_and_extremes(src[i], n=1)
        vmin_out.append(lo)
        vmax_out.append(hi)
        ranges.append(_slider_range(mn, mx, lo, hi, a_lo, a_hi, integer))
    return auto, vmin_out, vmax_out, ranges


def _slider_range(mn, mx, lo, hi, a_lo, a_hi, integer):
    s_lo = min(v for v in (mn, lo, a_lo) if v is not None)
    s_hi = max(v for v in (mx, hi, a_hi) if v is not None)
    span = s_hi - s_lo
    step = 1.0 if integer and span <= 100_000 else (span / 1000.0 if span > 0 else 1.0)
    return [float(s_lo), float(s_hi), float(step), float(a_lo), float(a_hi)]


def _finite(v, name: str) -> float:
    if isinstance(v, (bool, np.bool_)):
        raise ValueError(f"{name} must be a number, not a bool ({v!r})")
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {v!r}") from None
    if not np.isfinite(f):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return f


def _colour_list(v, name: str) -> list[str]:
    """A list of plain colours (``class_colors``, ``instance_palette``); a lone string is refused."""
    if isinstance(v, (str, bytes)) or not isinstance(v, (Sequence, np.ndarray)):
        raise ValueError(f"{name} must be a list of colours, got {v!r}")
    return [_plain_color_hex(c) for c in v]


def _plain_color_hex(c) -> str:
    """Hex of a plain matplotlib colour (class and instance colours: no colormaps); ValueError otherwise."""
    from matplotlib.colors import to_hex

    try:
        return to_hex(c)
    except (TypeError, ValueError):
        raise ValueError(f"{c!r} is not a colour") from None


def _rgb_hex(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(int(round(255 * float(v))) for v in rgb[:3]))


def _to_czyx(image, axes: str | None) -> tuple[np.ndarray, str]:
    """Return (view with axes C, Z, Y, X; the input's axes string). DataArrays go through :func:`_unpack`."""
    arr = np.asarray(image)
    if axes is None:
        if arr.ndim == 2:
            axes = "YX"
        else:
            raise ValueError("pass axes= (e.g. 'CYX', 'ZYX', 'CZYX') for arrays with ndim > 2")
    axes = axes.upper()
    if len(axes) != arr.ndim or set(axes) - set("CZYX") or len(set(axes)) != len(axes):
        raise ValueError(f"axes={axes!r} does not match an array of shape {arr.shape}")
    if not {"Y", "X"} <= set(axes):
        raise ValueError("axes must contain Y and X")
    full, padded = arr, axes
    for a in "CZ":
        if a not in padded:
            full = full[np.newaxis]
            padded = a + padded
    order = [padded.index(a) for a in "CZYX"]
    return np.transpose(full, order), axes


def _restore_axes(labels_zyx: np.ndarray, spatial_axes: str) -> np.ndarray:
    """Squeeze a (Z, Y, X) label volume to YX when the input has no Z (labels are always (Z)YX)."""
    return labels_zyx[0] if "Z" not in spatial_axes else labels_zyx


def _check_ortho(ortho) -> str:
    """``""`` for None, else ``ortho`` upper-cased: three different letters from STCZYX.

    Letters outside STCZYX, repeated letters and a length other than 3 raise
    ``ValueError``. Any three letters are allowed (maintainer, 2026-12):
    spatial ones, and C, S or T, which have no physical scale (they get a
    display spacing that keeps the panels as isotropic as possible, see
    :func:`_ortho_spacing`). Whether the input has the letters is checked
    once the input is unpacked.
    """
    if ortho is None:
        return ""
    if not isinstance(ortho, str):
        raise ValueError(f"ortho must be None or a string of three axis letters such as 'ZYX', got {ortho!r}")
    o = ortho.upper()
    if len(o) != 3 or len(set(o)) != 3 or set(o) - set(_AXES):
        raise ValueError(f"ortho={ortho!r}: give three different axis letters from {_AXES}, e.g. 'ZYX'")
    return o


def _ortho_panels(ortho: str) -> tuple:
    """``(normal, rows, cols)`` axis letters of the three panels for ortho letters ``"ABC"``.

    The layout of ``show_zyx`` (``"ZYX"``: XY, ZY, XZ): panel 0 (top left)
    has rows B and columns C, at the cursor along A; panel 1 (right of it)
    shares its rows B and has columns A, at the cursor along C; panel 2
    (below panel 0) shares its columns C and has rows A, at the cursor along B.
    """
    a, b, c = ortho
    return ((a, b, c), (c, b, a), (b, a, c))


def _plane(vol: np.ndarray, normal: str, index: int, rows: str, cols: str, lead: int = 0) -> np.ndarray:
    """View of the plane of ``vol`` (``lead`` leading axes, then Z, Y, X) at ``index`` along ``normal``.

    The view has the leading axes, then ``rows``, then ``cols`` (basic
    indexing and an axis swap only, so writing into it writes ``vol``).
    """
    idx = [slice(None)] * vol.ndim
    idx[lead + "ZYX".index(normal)] = int(index)
    v = vol[tuple(idx)]
    rest = [a for a in "ZYX" if a != normal]
    return np.swapaxes(v, -1, -2) if rest != [rows, cols] else v


def _arrange(sub, letters: list, inner: tuple, nc: int = 1):
    """``sub`` (axes ``letters``) as an array over ``inner`` (the panel's row / column letters in one stack).

    A letter of ``inner`` missing from ``letters`` is C on labels (which have
    no C axis): the values repeat along it (``nc`` channels, read-only view).
    Basic indexing and transposes only, so a full plane stays a view.
    """
    letters = list(letters)
    sub = np.asarray(sub) if np.ndim(sub) == 0 else sub
    if "C" in inner and "C" not in letters:
        sub = np.broadcast_to(sub[np.newaxis], (nc,) + np.shape(sub))
        letters = ["C"] + letters
    if letters != list(inner):
        sub = np.transpose(sub, [letters.index(a) for a in inner])
    return sub


def _ortho_spacing(ps: dict, ortho: str, sizes: dict) -> tuple[dict, str]:
    """``({letter: size}, unit)`` of the three ortho letters, for the panels' display aspect.

    Z / Y / X take :attr:`pixel_sizes`; an unknown one takes the finest known
    one, with a ``UserWarning`` (the viewers' rule for a missing Z); nothing
    known gives ``1`` each in ``"px"``. C, S and T have no physical size:
    each gets a display-only size that gives it the geometric mean of the
    physical extents (``n * size``) of the ortho letters that have one, so
    the panels stay as close to square as the data allow (all three
    non-physical: each spans the largest of their lengths). A letter of
    length 1 takes the finest size.
    """
    phys = [a for a in ortho if a in "ZYX"]
    vals = {a: ps.get(a) for a in phys}
    known = [v for v in vals.values() if v is not None]
    unit = ps.get("unit") or UM
    if phys and not known:
        out, unit = {a: 1.0 for a in phys}, "px"
    else:
        if phys and len(known) < len(phys):
            missing = "".join(a for a in phys if vals[a] is None)
            warnings.warn(f"ortho: the pixel size of {', '.join(missing)} is unknown; the panels use the finest "
                          f"known size ({min(known):g} {unit}) for it", UserWarning, stacklevel=3)
        out = {a: float(min(known) if vals[a] is None else vals[a]) for a in phys}
    dummy = [a for a in ortho if a not in "ZYX"]
    if dummy:
        if out:
            ext = float(np.exp(np.mean([np.log(sizes[a] * out[a]) for a in out])))
            fine = min(out.values())
        else:  # no physical letter: every axis spans the longest one
            ext, fine, unit = float(max(sizes[a] for a in dummy)), 1.0, "px"
        for a in dummy:
            out[a] = ext / sizes[a] if sizes[a] > 1 else fine
    return {a: out[a] for a in ortho}, unit


def _robust_limits(arr: np.ndarray, lo: float, hi: float, max_samples: int = 2_000_000, seed: int = 0):
    """Display limits from explicit ``(lo, hi)`` percentiles (``percentiles=``), in data units.

    The shared ``_conventions.robust_range`` rule: a fixed-seed sample, and
    when the percentiles coincide on non-constant data (signal sparser than
    (100 - hi)%), the data maximum with a warning (it used to be ``lo + 1``,
    which rendered sparse channels binary). Constant data give ``(v, v + 1)``;
    no finite value gives (0, 1).
    """
    a, b = robust_range(arr, lo, hi, n=max_samples, seed=seed, stacklevel=3)
    if b <= a:
        b = a + 1.0
    return float(a), float(b)


def _display_limits(arr: np.ndarray, percentiles) -> tuple[float, float]:
    """Default display limits of a channel (D02): the package's default display range, or ``percentiles``."""
    if percentiles is None:
        return default_display_range(arr)
    return _robust_limits(arr, *percentiles)


def _coerce_label_values(lab: np.ndarray, background: bool) -> np.ndarray:
    """Validate label values and return them as ``uint16`` (a copy; the internal storage dtype).

    Accepts unsigned ids in ``[0, 65535]``; with ``background`` also negative
    values (signed convention), which become ``BACKGROUND_ID``. Float arrays
    must hold finite integer values (NaN would become id 2**31, and 0.999
    would be floored to 0).
    """
    if lab.size and lab.dtype.kind == "f":
        if not np.isfinite(lab).all():
            raise ValueError("labels must be finite integer ids; got NaN or inf")
        if (lab != np.round(lab)).any():
            raise ValueError("labels must be integer ids; got non-integer float values")
    if lab.size:
        lo, hi = lab.min(), lab.max()
        if hi > _MAX_WIRE_LABEL or (lo < 0 and not background):
            hint = " (negative values mean annotated background: pass background=True)" if lo < 0 else ""
            if hi > _MAX_WIRE_LABEL:
                hint += " (relabel sparse ids first, e.g. skimage.segmentation.relabel_sequential)"
            raise ValueError(f"labels must be in [0, {_MAX_WIRE_LABEL}]{hint}")
        if lo < 0:
            return np.where(lab < 0, BACKGROUND_ID, lab).astype(_STORE)
    return lab.astype(_STORE, copy=True)


def _pack_samples(samples, axes, colors, names, pixel_sizes):
    """Centre 2D samples of different sizes in one ``(C, N, Y, X)`` array (samples mode).

    Each sample goes through :func:`_unpack` (arrays or DataArrays; names,
    colours and pixel sizes from the first unless given) and must be 2D
    (``(C, y, x)`` or ``(y, x)``, same C). Padding is 0. Returns
    ``(cnyx, regions, colors, names, pixel_sizes, input axes, values)``:
    ``regions[i] = [y0, y1, x0, x1]`` where sample i sits, ``values`` per
    channel the samples' pixels (no padding) for the display range.
    """
    if isinstance(samples, (str, bytes)) or not isinstance(samples, (Sequence, np.ndarray)) or len(samples) == 0:
        raise ValueError("samples must be a non-empty list of 2D samples ((C, y, x) or (y, x) arrays)")
    cyx, ps0, axes0 = [], None, None
    for k, im in enumerate(samples):
        czyx, in_axes, colors, names, ps = _unpack(im, axes, colors, names, pixel_sizes)
        if czyx.shape[1] != 1:
            raise ValueError(f"sample {k}: samples are 2D, got {czyx.shape[1]} z-slices (use a list of stacks for 3D)")
        if k == 0:
            ps0, axes0 = ps, in_axes
        elif czyx.shape[0] != cyx[0].shape[0]:
            raise ValueError(f"all samples need the same channels: {cyx[0].shape[0]} vs {czyx.shape[0]} (sample {k})")
        cyx.append(czyx[:, 0])
    c, n = cyx[0].shape[0], len(cyx)
    ny, nx = max(a.shape[1] for a in cyx), max(a.shape[2] for a in cyx)
    out = np.zeros((c, n, ny, nx), dtype=np.result_type(*[a.dtype for a in cyx]))
    regions = []
    for i, a in enumerate(cyx):
        y0, x0 = (ny - a.shape[1]) // 2, (nx - a.shape[2]) // 2
        out[:, i, y0:y0 + a.shape[1], x0:x0 + a.shape[2]] = a
        regions.append([y0, y0 + a.shape[1], x0, x0 + a.shape[2]])
    values = [np.concatenate([a[i].ravel() for a in cyx]) for i in range(c)]
    return out, regions, colors, names, ps0, axes0, values


def _shift_colliding_ids(labs: list, instance: bool, background: bool, top: int) -> tuple[list, bool]:
    """Make instance ids unique across samples (samples mode).

    ``labs``: one uint16 ``(y, x)`` array (or None) per sample. If any cell id
    occurs in two samples, every sample's cell ids are shifted by the largest
    id of the samples before it (0 and, with ``background``, ``BACKGROUND_ID``
    are kept); ids already unique are left alone. Returns ``(labs, shifted)``.
    Semantic class ids are never shifted.
    """
    if not instance:
        return labs, False

    def cells(a):
        u = np.unique(a)
        u = u[u != 0]
        return u[u != BACKGROUND_ID] if background else u

    seen, clash = set(), False
    for a in labs:
        if a is None:
            continue
        ids = set(cells(a).tolist())
        clash |= bool(ids & seen)
        seen |= ids
    if not clash:
        return labs, False
    out, offset = [], 0
    for k, a in enumerate(labs):
        if a is None:
            out.append(None)
            continue
        cell = (a != 0) & ((a != BACKGROUND_ID) if background else True)
        b = a.astype(np.int64)
        b[cell] += offset
        if b[cell].size and b[cell].max() > top:
            raise ValueError(f"sample {k}: shifting ids to keep them unique across samples exceeds id {top}; "
                             "relabel the samples first")
        offset = max(offset, int(b[cell].max()) if b[cell].size else 0)
        out.append(b.astype(_STORE))
    return out, True


def encode_image_slice(slice_cyx_u8: np.ndarray, z: int) -> bytes:
    c, y, x = slice_cyx_u8.shape
    return _IMG_HDR.pack(z, c, y, x) + np.ascontiguousarray(slice_cyx_u8, dtype=np.uint8).tobytes()


def encode_label_slice(labels_yx: np.ndarray, z: int, stack: int | None = None, epoch: int | None = None,
                       panel: int | None = None) -> bytes:
    """Wire message of one label slice: ``(z, Y, X)`` header, optional tag, uint16 body.

    ``stack`` and ``epoch`` (the stack's labels version) are given together or
    not at all; tagged edits from a stack or labels version that is no longer
    shown are ignored by the widget (R4-01). ``panel`` (ortho mode, with
    ``stack`` and ``epoch``) makes it a panel's plane: the tag is then
    ``(stack, epoch, panel)``, ``z`` is the plane's index along the panel's
    normal axis and ``labels_yx`` is ``(rows, cols)`` of the panel.
    """
    if labels_yx.size and int(labels_yx.max()) > _MAX_WIRE_LABEL:
        raise ValueError(f"labels above {_MAX_WIRE_LABEL} cannot be edited in the widget; relabel first")
    if (stack is None) != (epoch is None):
        raise ValueError("pass both stack and epoch (the label message tag), or neither")
    if panel is not None and stack is None:
        raise ValueError("a panel message needs the stack and epoch too")
    y, x = labels_yx.shape
    if stack is None:
        tag = b""
    elif panel is None:
        tag = _LBL_TAG.pack(int(stack), int(epoch))
    else:
        tag = _LBL_TAG_PANEL.pack(int(stack), int(epoch), int(panel))
    return _LBL_HDR.pack(z, y, x) + tag + np.ascontiguousarray(labels_yx, dtype="<u2").tobytes()


def _decode_label_message(buf) -> tuple[int, tuple[int, ...] | None, np.ndarray]:
    """``(z, tag, labels)`` of a label message; the tag is None, ``(stack, epoch)`` or ``(stack, epoch, panel)``."""
    data = bytes(buf)
    z, y, x = _LBL_HDR.unpack_from(data, 0)
    n = len(data) - _LBL_HDR.size
    tag = None
    for t in (_LBL_TAG, _LBL_TAG_PANEL):  # unambiguous: the body is Y*X uint16
        if n == 2 * y * x + t.size:
            tag = t.unpack_from(data, _LBL_HDR.size)
            n -= t.size
            break
    if n != 2 * y * x:
        raise ValueError(f"label message has {n / 2:g} values, expected {y * x}")
    body = np.frombuffer(data, dtype="<u2", offset=len(data) - n)
    return int(z), tag, body.reshape(y, x)


def decode_label_slice(buf) -> tuple[int, np.ndarray]:
    """``(z, labels)`` of a label message (the optional stack tag is skipped)."""
    z, _, lab = _decode_label_message(buf)
    return z, lab


class LabelAnnotator(anywidget.AnyWidget):
    """Paint labels on slices of a (multichannel) image inside a notebook.

    Parameters
    ----------
    image : array-like, xarray.DataArray, or (nested) list of these
        The data, described by ``axes`` (below) however it is passed: one
        array, a list (the list level is the leading letter of ``axes``),
        nested lists (each level the next letter), or a DataArray (its dims
        are its axes). With ``S``, the S entries are 2D samples (no Z, or
        Z = 1 for every entry: samples mode, as ``samples=``) or stacks (some
        Z > 1: the stack selector, as the list of stacks below); S entries may
        differ in Y / X (and stacks in Z), nothing else may be ragged. E.g.
        ``LabelAnnotator(list_of_cyx_slices, axes="SCYX")`` or an STCZYX
        DataArray from ``image_io.load_image`` with S > 1. A DataArray
        is unpacked exactly as by the ortho viewers
        (``tnia_plotting_anywidgets``): channel names default to the ``C``
        coordinate, colours to a ``color`` coordinate along ``C``
        (``image_io.set_channel_info``; a missing entry takes a palette
        colour) and ``pixel_sizes`` to the calibrated coordinates.
        A **list of stacks** (e.g. one 3D stack per cage / field of view; same
        channels, shapes may differ; arrays or DataArrays) shows one at a time
        with a stack selector (toolbar, ``stack`` trait, PageUp / PageDown).
        ``labels`` is then a matching sequence (or None, or an array stacked
        along axis 0), ``stack_names`` the names. Each stack keeps its own
        labels, z position, display range, pixel sizes and track-op undo
        history; ``labels`` returns the shown stack, :attr:`stack_labels` all
        of them, ``save(..., stacks="all")`` writes all. ``axes`` applies to
        every stack (older form; the same as ``axes="S" + axes`` with the
        list). After a stack is requested, edits on the image are refused
        (status "loading ...", dimmed image) until its slice has arrived, and
        Python ignores any edit made on another stack's slice.
    samples : list of array-like or xarray.DataArray, optional, keyword only
        **Samples mode**, instead of ``image`` (older form of ``image=list,
        axes="S" + axes`` with 2D entries; ``axes`` here describes each
        sample): unrelated 2D samples of
        different sizes (``(C, y_i, x_i)`` with ``axes="CYX"``, or
        ``(y_i, x_i)``; same channels; e.g. z slices from several crops, or
        one crop per cell) shown one at a time on the z slider (slider,
        ArrowUp / ArrowDown). Each is centred in one common (Y, X); the
        padding is drawn hatched, edits there are refused or clipped and
        never stored. ``labels`` is then one ``(y_i, x_i)`` array or None per
        sample, ``sample_names`` the names (readout "z / n: name"; the
        ``sample_name`` trait). Read per-sample labels with
        :attr:`sample_labels` / :meth:`sample_labels_signed`, replace one with
        :meth:`set_sample_labels`; :meth:`save` writes each sample cut to its
        own shape. The display range is computed over the samples' pixels
        only. Instance ids are unique across samples: the widget keeps them
        so (new ids continue after the largest in use, ``keep label`` takes a
        new id when the active one belongs to another sample, merges across
        samples are refused), and input ids that occur in more than one
        sample are shifted (each sample by the largest id of the samples
        before it, with a warning); unique input ids are kept. Does not
        compose with a list of stacks (``stack``); the z±1 outlines are off.
    axes : str, optional
        Axis letters of the whole ``image``: a subset of the package's
        ``"STCZYX"`` in any order (e.g. ``"YX"``, ``"CYX"``, ``"ZYX"``,
        ``"YXC"``, ``"SCYX"``, ``"SCZYX"``), each letter at most once, Y and X
        required. List levels consume the leading letters; the arrays below
        must have the remaining letters (ndim; DataArrays: those dims, others
        of size 1), else ``ValueError`` naming the item (``image[2][0]``),
        its shape and the expected letters. S: samples or stacks (see
        ``image``). **T is treated as another S**: its entries are samples
        or stacks too, for display and annotation, not as time, and a
        ``UserWarning`` says so whenever T has size > 1 (a size-1 T, as in
        every ``image_io`` STCZYX DataArray, is dropped without a warning).
        With S and T the entries are all S x T combinations in the order of
        the letters in ``axes`` (the earlier letter varies slowest, e.g.
        S-major for ``"STCZYX"``), named ``"s<i> t<j>"`` (``"t<j>"`` for T
        alone) unless names are given; labels then come as a flat list in
        that order, nested lists (``[s][t]``) or an array with the same
        leading axes. Required for ndarrays with ndim > 2 and for
        lists; for a DataArray it may be omitted and must otherwise name the
        same dims.
    labels : array-like, optional
        Initial labels in **(Z)YX order** (``YX`` or ``ZYX``), whatever the
        order of the spatial letters in ``axes``: labels are always canonical
        (Z)YX, in and out (``labels``, ``stack_labels``, ``save``). For
        ``axes="XY"`` pass and receive ``(Y, X)`` labels. With S: one entry
        per S entry, as a list (None for no labels) or an array stacked
        along a leading S axis; samples take ``(y_i, x_i)`` (or
        ``(1, y_i, x_i)``), stacks ``(z_i, y_i, x_i)``.
    mode : {"instance", "semantic"}
        ``"instance"``: every new object gets a new id (Cellpose training
        masks); strokes are closed and filled by default. After a stroke or
        fill that created a new object (an id absent from the volume before
        it) the active id advances to the next free id; an edit of an
        existing object keeps it (see *Editing an existing mask* below).
        ``"semantic"``: paint class ids ``1..len(classes)`` (pixel-classifier
        scribbles); 0 means unlabelled.
    classes : list of str, optional
        Class names for semantic mode.
    hidden_classes : list of str, optional, keyword only
        Semantic mode: classes left out of the class menu and the number keys
        (e.g. classes not annotated yet). Ids are unchanged, so stored labels
        keep their meaning, and existing pixels of a hidden class are still
        drawn and counted; the picker tool can still pick one. A trait: set it
        later to change what the menu offers (a hidden active class moves to
        the first shown one).
    channel_names, channel_colors : list of str, optional
        Colours may be any matplotlib colour (name, hex, RGB tuple) or
        colormap name or registered Colormap (a colormap such as ``"gray"``
        maps to its end colour). Missing colours take the package palette
        ('white', 'lime', 'magenta', 'yellow', 'cyan', 'red', 'blue'), cycled,
        as in the ortho viewers.
    colormap, channel_labels : optional, keyword only
        The ortho viewers' names for ``channel_colors`` and ``channel_names``
        (aliases; passing both spellings raises ``TypeError``).
    percentiles : (float, float), optional
        Automatic display range per channel over the whole volume (stack).
        None (default) uses the package's default display range, the same as
        the ortho viewers: 0 (or the data minimum if negative) to the robust
        99.99th percentile (the maximum for signal sparser than 0.01%).
        Explicit percentiles (e.g. ``(0.1, 99.99)``, the old default) fall
        back to the data maximum, with a warning, when they coincide.
    vmin, vmax : float or list of float, optional, keyword only
        Display range per channel in **data units** (a scalar applies to
        every channel; None entries take the automatic range). The browser
        shows an 8-bit slice that spans ``vmin..vmax``; changing the ``vmin``
        / ``vmax`` traits (Python or the channel sliders, which span the data
        range) re-quantises the slice in Python, so the range can be widened
        as well as narrowed (a slider drag sends at most one update per
        100 ms, and its final value). Double-click a slider to restore the automatic
        value.
    gamma : float or list of float, optional, keyword only
        Display gamma per channel (> 0, default 1), applied in the browser.
    pixel_sizes : dict, sequence or float, optional, keyword only
        ``{'Z', 'Y', 'X', 'unit'}``, ``(Z, Y, X)`` (``(Y, X)`` also for an
        image without Z) or an isotropic size, in
        µm unless a ``'unit'`` says otherwise (known length units are
        converted). Stored as :attr:`pixel_sizes` and written by :meth:`save`
        as TIFF resolution. Painting and display stay in pixels (in ortho
        mode the panels are displayed at the physical aspect; painting stays
        on the voxel grid).
    z : int, optional, keyword only
        First z-slice shown (default: the middle one); of stack ``stack``.
    auto_fill : bool, optional, keyword only
        Close and fill each brush stroke (default True in instance mode,
        False in semantic mode). The stroke is closed against the pixels of
        the active id as well as against itself: a stroke that leaves a mask
        of the active id and comes back into it fills the region between
        the stroke and the mask (extends the mask).
    brush_radius : int
        Brush radius in pixels.
    keep_label : bool
        Instance mode: keep the active id after each stroke or fill instead of
        advancing to the next free id (``auto_increment = not keep_label``).
        Use it to paint the same object on consecutive z-slices. With it off
        the id advances only after an edit that created a new object.
    show_adjacent : bool
        Show outlines of the labels on slices z-1 (dotted) and z+1 (faint) over
        the current slice, each in its id's colour ("onion skin").
    display : {"filled", "outlined"}
        ``"filled"`` (default): labels are filled at ``opacity``.
        ``"outlined"``: each label's boundary is drawn ``outline_px`` wide in its
        colour over an opaque black band ``outline_border_px`` wide on each side
        (readable on bright and dark images); the interior is only faintly tinted
        (``opacity`` / 4) and the outline fades with ``opacity`` below 0.45.
        Background (id 65535) stays hatched grey. Toolbar toggle or key ``o``.
        The legacy ``outline_only`` trait still draws thin 1-px outlines in the
        filled style and is superseded by ``display="outlined"``.
    outline_px, outline_border_px : int
        Widths in pixels of the coloured outline (default 2) and of the black
        border band around it (default 1) in the outlined display.
    show_labels : bool, optional, keyword only
        Show the labels layer (default True). False hides the labels, the
        background hatching and the z±1 outlines, so the image can be inspected
        unobstructed (the ``opacity`` slider at 0 still draws background and,
        in the outlined display, black borders). Toolbar box ``labels``, key
        ``v``, or the ``labels`` row at the bottom of the channel panel (its
        box is ``show_labels``, its α slider ``opacity``: the same traits as
        the toolbar's, so all controls agree). While hidden, pointer edits on the image (brush, eraser, fill,
        background, delete, merge, split) are refused with a status message;
        the picker, undo and ``clear slice`` still work. Display only: the
        label data and the Python API are unaffected.
    background : bool
        Instance mode only: reserve ``BACKGROUND_ID`` (65535) for annotated
        background and add a ``background`` brush (key ``g``) that paints it
        as open scribbles (never closed / filled). The id is never handed out
        as a cell id, merge / split refuse it, and it is drawn in a fixed
        neutral grey (hatched) in every display mode. ``labels`` may then
        also be signed (negative values = background). Default False: 65535
        is an ordinary id and nothing changes. ``mode`` and ``background``
        cannot be changed after construction (``TraitError``).
    ortho : str, optional, keyword only
        **Orthogonal views** instead of one z slice: three different letters
        from STCZYX that the input has, in any order (``"ZYX"``, ``"XZY"``,
        ``"TYX"`` for a movie, ``"CYX"`` for channels side by side). The
        widget shows three linked panels, the three planes through a cursor
        (``ortho_position``), laid out as ``show_zyx`` lays out XY / XZ / ZY:
        for ``ortho="ABC"`` panel 0 (top left) has rows B and columns C,
        panel 1 (right) rows B and columns A, panel 2 (below) rows A and
        columns C. ``"ZYX"`` gives XY top left, ZY on the right, XZ below;
        ``"YZX"`` gives XZ top left, YZ on the right, XY below. A small
        glyph above the panels repeats the layout; each panel is framed in
        the colour of its normal axis (x red, y green, z blue, c amber,
        t violet, s cyan), its crosshair lines take the colours of the
        panels they show, and arrows at its origin name its row / column
        axes. Every tool works in every panel and edits the label volume
        (the plane of that panel); the other panels show the edit where
        they cross it. Panels are drawn at the physical aspect of
        ``pixel_sizes`` (unknown sizes take the finest known one, with a
        warning; none known: square voxels), while painting stays on the
        voxel grid: a stroke in an XZ panel edits voxels ``(z, y_cursor,
        x)``, whatever the display stretch. C, S and T have no physical
        size: each is displayed with a size that gives it the geometric
        mean of the physical extents of the other ortho letters (the
        panels stay as close to square as the data allow; display only).
        The brush is a circle in **physical units**: ``brush_radius``
        counts voxels of the finest Z / Y / X size, so along a coarser axis
        it covers fewer voxels (radius 2 on a 0.325 µm x / 1 µm z grid
        paints one z row, 5 x voxels wide). Labels have no C axis: a panel
        with C as rows or columns shows the same labels on every channel
        line, and a stroke there paints every line (the voxel takes the
        last changed line's value); the panel normal to C shows only the
        cursor's channel. An S / T panel axis shows every entry along it
        (they must share one shape, else ``ValueError``), an edit there
        writes each entry's labels, and moving the cursor along S / T
        shows that entry (``stack``); the other S / T letter keeps the
        stack selector. Letters not in ``ortho`` are cursor axes too: Z /
        Y / X get a slider (``z`` is the cursor's Z, so ``counts``,
        ``save(slices="current")`` and the z±1 outlines refer to it; the
        outlines are drawn in the panel with rows Y and columns X), C stays
        composited. Move the cursor with Alt+click / Alt+drag in a panel
        (along that panel's two axes), the ``c`` key over a panel,
        ArrowUp / ArrowDown (step the plane of the panel under the
        pointer), the axis sliders, or ``ortho_position`` from Python. Key
        ``h`` (or the *crosshair* box, ``show_crosshair``) toggles the
        crosshairs. Fill is a 2D flood fill in the clicked plane; delete
        removes the mask in that plane (shift+click: all slices of the
        shown stack); merge / split act on the shown stack, split at the
        clicked voxel's z. Repeated letters, letters the input lacks and a
        length other than 3 raise ``ValueError``. Not with samples mode.
        Default None: one z slice and a slider, as before.
    **kwargs
        Any other trait, e.g. ``opacity`` (0..1), ``display``, ``show_labels``,
        ``outline_px``, ``tool`` (one of the toolbar's tools),
        ``active_label``, ``channel_visible`` (bool or list of bools),
        ``solo_channel`` (index or name, see *Channels* below),
        ``class_colors`` / ``instance_palette`` (lists of colours),
        ``auto_increment`` (instance mode only), ``stack``. The ones the
        constructor also sets are applied after its defaults; malformed
        values of these, of ``opacity`` and of ``tool`` raise ``ValueError``
        (or ``TraitError``), and the remaining traits get traitlets' type
        check. Traits the widget computes (``shape_zyx``, ``image_to_js``,
        ...) and unknown names raise ``TypeError``.

    Attributes
    ----------
    labels : np.ndarray
        Current labels (``uint32``), (Z)YX order.
    pixel_sizes : dict
        ``{'Z', 'Y', 'X', 'unit'}`` of the shown stack, in µm.
    BACKGROUND_ID : int
        65535, the reserved annotated-background id (with ``background=True``).
    active_label_extent : str
        z extent of the active id, e.g. ``"label 37: z 12-19 (8 slices)"``.
    ortho_position : dict
        Ortho mode: the cursor, ``{letter: index}`` for the ortho letters
        and Z / Y / X (e.g. ``{"T": 0, "Y": 30, "X": 40, "Z": 0}`` for
        ``"TYX"``); settable with a dict of some of them or a list of three
        in the ``ortho`` letters' order (clamped). Per stack, unless S / T
        is an ortho letter (one cursor for every entry).
    ortho_shape : dict
        Ortho mode: the length of each cursor axis.
    ortho_spacing : dict
        Ortho mode: ``{letter: size}`` the panels are displayed with for the
        three ortho letters (``ortho_unit``: µm, or ``"px"`` without
        calibration; C / S / T: display-only sizes, see ``ortho``).
    counts_text : str
        Readout of :meth:`counts` for the current slice and the volume.

    Notes
    -----
    z-linking ground truth: in instance mode an id is one 3D object, so the
    same id on several slices links those 2D masks. Tools for this:
    ``keep label`` (paint one id slice after slice), the ``z±1`` outlines,
    ``merge`` (click a mask: its id is replaced by the active id in all
    slices; :meth:`merge_ids`) and ``split`` (click a mask at slice z: its
    voxels at slices >= z get a new id; :meth:`split_id`). Both whole-track
    operations are undoable (ctrl+z / undo, or :meth:`undo_track_op`).

    Sparse training annotations (``background=True``): 0 = unannotated
    (ignored in training), ``BACKGROUND_ID`` = annotated background (-1 in
    :meth:`labels_signed` and ``save(signed=True)``), 1.. = cell instances.
    Paint background with the ``background`` brush; the eraser removes it like
    any id. The ``delete`` tool (and :meth:`delete_id`) removes a whole mask:
    click = this slice, shift+click = all slices; undoable like merge/split.
    The widget shows :meth:`counts` (cells, background and annotated pixels,
    annotated fraction) for the current slice and the volume. This is a
    labelling convention only: training code must map it to its own loss
    (e.g. mask out 0); Cellpose itself does not interpret -1.

    Editing an existing mask (instance mode): pick it (picker, ``p``, click
    the mask; its id becomes the active id), then switch to the brush,
    fill or eraser. Strokes now edit that id: the brush paints it on
    unlabelled pixels (its own pixels stay), a stroke that leaves the mask
    and comes back into it fills the bulge in between (``fill stroke``),
    fill and eraser act as usual. Other masks and annotated background are
    painted over only with ``overwrite`` on. The rule: auto-increment
    advances only after an edit that created a new object (an id absent
    from the volume before it); edits of an existing object, eraser and
    background strokes, and strokes that changed nothing keep the active
    id, so it stays the picked id until ``n`` / ``new``, another pick or a
    typed id. In samples mode a z move to another sample still replaces an
    active id of the previous sample with a new one (ids stay unique across
    samples).

    Channels: each row of the channel panel has a visibility box
    (``channel_visible``) and a solo circle (``solo_channel``). Clicking a
    circle shows that channel alone; clicking another circle moves the solo
    there, clicking the filled circle again ends it, and the channels ticked
    in ``channel_visible`` show again. Solo is display only: it never
    changes ``channel_visible`` (the boxes keep their state and stay
    editable), and rows that are not displayed are dimmed. ``solo_channel`` is None (no solo) or a
    channel index; setting it to a channel name stores that channel's
    index.

    Changed (ortho, 2026-12): new keyword ``ortho`` (three linked
    orthogonal panels over any three of S, T, C, Z, Y, X). The wire format
    gains a panel tag ``(stack, labels version, panel)`` (with an S / T
    ortho letter the version is the sum of every stack's) and two traits
    per extra panel; ``encode_label_slice`` takes ``panel``,
    :meth:`delete_id` takes ``axis``. Without ``ortho`` nothing changes.

    Changed (picker, 2026-12): after a pick, the next stroke used to
    advance the active id to a new id (whatever the stroke did), and
    ``fill stroke`` closed a stroke only against itself, so a bulge drawn
    out of the picked mask and back was not filled.

    Keyboard (only while the image viewport has focus: click it first): o
    toggle filled/outlined display, v show/hide the labels, b/e/f/p brush/eraser/fill/picker, g
    background brush (``background=True``), x delete mask (shift+click: all
    slices), m/s merge/split track, n new id, [ / ] brush radius,
    ArrowUp/ArrowDown or Alt+ArrowRight/Alt+ArrowLeft z+1/z-1,
    PageUp/PageDown previous/next stack, 0 fit, ctrl+z undo, space+drag or
    right/middle drag pan, 1-9 class (semantic mode); ortho mode also: c
    cursor to the pointer, Alt+click / Alt+drag move the cursor, h
    crosshairs, ArrowUp / ArrowDown step the plane of the panel under the
    pointer. Keys the widget handles
    do not reach the notebook (no JupyterLab command-mode side effects); other
    keys and modified letters (ctrl+s, ...) do. Mouse wheel: zooms once the
    viewport was clicked (focused), otherwise scrolls the page; ctrl+wheel and
    trackpad pinch always zoom.

    Changed (axes, 2026-12): ``axes`` takes the package's STCZYX letters for
    every layout (one array, lists, nested lists, DataArrays with S or
    T > 1); S selects samples or stacks, and T is treated as another S
    (with a warning when T > 1; a DataArray with T > 1 used to raise). It used to allow only CZYX, with the list
    level implicit; that older list form (``axes`` per item) and
    ``samples=`` still work.

    Changed (R4-01, 2026-12): an edit made right after a stack switch, on the
    previous stack's slice still shown, was written into the new stack (at
    the browser's stale z). Label messages now carry the stack and its labels
    version: the browser refuses edits until the new slice arrives, and Python
    ignores edits (and merge / split / delete requests) tagged with another
    stack, or made on labels that ``set_labels`` replaced.

    Changed (D17, 2026-11): handled keys used to bubble to the host, and the
    plain wheel always zoomed (the page could not be scrolled past the widget).

    Changed (D02/D03, 2026-11): the default range was (p0.1, p99.99) with
    ``lo + 1`` for sparse channels (rendered binary); the default colours
    were magenta, green, cyan, ... and more than 8 channels raised;
    RGB-tuple colours in a DataArray ``color`` coordinate were ignored.

    Changed (D18/R4-07, 2026-11): ``vmin``/``vmax`` are data units (they
    were 0..255 steps of a fixed 8-bit pre-quantisation, so the GUI could
    only narrow the range); trait kwargs such as ``z``, ``vmin``,
    ``active_label`` or ``stack`` are honoured (they were overwritten);
    unknown kwargs raise ``TypeError`` (they were ignored); ``mode`` and
    ``background`` are read-only after construction; a list of DataArrays
    keeps the coordinates' names, colours and pixel sizes; ``save`` writes
    axes and pixel sizes; labels are stored as uint16 internally (the
    getters still return uint32); ``opacity``, ``tool``,
    ``channel_visible``, colour lists, bool ``vmin``/``vmax``/``gamma`` and
    ``auto_increment`` in semantic mode are validated (they were coerced or
    ignored); a 2D image takes ``pixel_sizes=(Y, X)``; the 8-bit slice is
    computed in float64 (a narrow window on data far from 0 lost levels).
    """

    BACKGROUND_ID = BACKGROUND_ID

    _esm = _ASSETS.joinpath("label_annotator.js").read_text(encoding="utf-8")
    _css = _ASSETS.joinpath("label_annotator.css").read_text(encoding="utf-8")

    # geometry / data (Python -> JS)
    shape_zyx = traitlets.List(traitlets.Int(), default_value=[1, 1, 1]).tag(sync=True)
    z = traitlets.Int(0).tag(sync=True)
    image_to_js = traitlets.Bytes(b"").tag(sync=True)
    labels_to_js = traitlets.Bytes(b"").tag(sync=True)
    # labels of slices z-1 / z+1 for the onion-skin outlines (b"" = none)
    labels_prev_to_js = traitlets.Bytes(b"").tag(sync=True)
    labels_next_to_js = traitlets.Bytes(b"").tag(sync=True)
    # bumped whenever Python rewrites labels the browser may have edited since
    # the last labels_to_js (track ops, set_labels): the browser then reloads
    # labels_to_js even if its bytes did not change (hosts drop equal values)
    labels_rev = traitlets.Int(0).tag(sync=True)
    # (the shown stack's labels version, bumped by set_labels, tags labels_to_js:
    # see _label_tag; it is not a trait)
    # bumped when the browser's per-slice undo snapshots stop matching the shown
    # labels (stack switch, set_labels; not track ops, which keep their markers):
    # the browser then drops them and rebuilds its track-op markers
    undo_epoch = traitlets.Int(0).tag(sync=True)
    # edits (JS -> Python); Any because buffers may arrive as memoryview. Reset to
    # None once applied, so a byte-identical next message still notifies
    labels_from_js = traitlets.Any(None, allow_none=True).tag(sync=True)
    # bumped by every newly rendered view (JS -> Python): Python then re-sends the
    # current slice if labels_to_js is stale (strokes are never echoed)
    labels_resync = traitlets.Int(0).tag(sync=True)

    # display (composited in the browser; vmin / vmax re-quantise the 8-bit slice in Python)
    channel_names = traitlets.List(traitlets.Unicode()).tag(sync=True)
    channel_colors = traitlets.List(traitlets.Unicode()).tag(sync=True)
    channel_visible = traitlets.List(traitlets.Bool()).tag(sync=True)
    # solo: index of the one channel shown (None: the channels ticked in channel_visible);
    # display only, channel_visible keeps the boxes' state underneath
    solo_channel = traitlets.Union([traitlets.Int(), traitlets.Unicode()], default_value=None,
                                   allow_none=True).tag(sync=True)
    # display range per channel in DATA units (the 8-bit slice spans vmin..vmax)
    vmin = traitlets.List(traitlets.Float()).tag(sync=True)
    vmax = traitlets.List(traitlets.Float()).tag(sync=True)
    gamma = traitlets.List(traitlets.Float()).tag(sync=True)
    # per channel [lo, hi, step, auto vmin, auto vmax] for the browser's sliders (Python -> JS)
    data_range = traitlets.List(traitlets.List(traitlets.Float())).tag(sync=True)
    opacity = traitlets.Float(0.45).tag(sync=True)
    # "filled" (default) | "outlined": per-label coloured boundary (outline_px wide)
    # over an opaque black border band (outline_border_px wide), faint interior
    display = traitlets.Enum(["filled", "outlined"], default_value="filled").tag(sync=True)
    outline_px = traitlets.Int(2).tag(sync=True)
    outline_border_px = traitlets.Int(1).tag(sync=True)
    # legacy: thin 1-px outlines in the filled style; kept for old code (prefer ``display``)
    outline_only = traitlets.Bool(False).tag(sync=True)
    show_adjacent = traitlets.Bool(False).tag(sync=True)
    # labels layer visibility (toolbar "labels" box, key v): False hides the
    # labels and the z±1 outlines (background hatching too, which the opacity
    # slider cannot hide) and the browser refuses edits on the image until shown
    show_labels = traitlets.Bool(True).tag(sync=True)

    # labelling
    mode = traitlets.Unicode("instance").tag(sync=True)
    class_names = traitlets.List(traitlets.Unicode()).tag(sync=True)
    class_colors = traitlets.List(traitlets.Unicode()).tag(sync=True)
    # semantic mode: class names left out of the class menu and the number keys (ids unchanged)
    hidden_classes = traitlets.List(traitlets.Unicode()).tag(sync=True)
    # instance colours: labels_cmap palette, id k -> palette[(k - 1) % len]
    instance_palette = traitlets.List(traitlets.Unicode()).tag(sync=True)
    active_label = traitlets.Int(1).tag(sync=True)
    tool = traitlets.Unicode("brush").tag(sync=True)  # brush | eraser | fill | picker | merge | split | background | delete
    # reserve BACKGROUND_ID for annotated background (instance mode); see class docstring
    background = traitlets.Bool(False).tag(sync=True)
    counts_text = traitlets.Unicode("").tag(sync=True)
    # several stacks (list input): index of the shown stack and the stacks' names
    stack = traitlets.Int(0).tag(sync=True)
    stack_names = traitlets.List(traitlets.Unicode()).tag(sync=True)
    # samples mode (Python -> JS): per z [y0, y1, x0, x1] of the sample (empty otherwise),
    # the samples' names and the shown sample's name
    sample_regions = traitlets.List(traitlets.List(traitlets.Int())).tag(sync=True)
    sample_names = traitlets.List(traitlets.Unicode()).tag(sync=True)
    sample_name = traitlets.Unicode("").tag(sync=True)
    brush_radius = traitlets.Int(2).tag(sync=True)
    overwrite = traitlets.Bool(False).tag(sync=True)
    auto_fill = traitlets.Bool(True).tag(sync=True)
    auto_increment = traitlets.Bool(True).tag(sync=True)
    new_label_trigger = traitlets.Int(0).tag(sync=True)
    status = traitlets.Unicode("").tag(sync=True)
    active_label_extent = traitlets.Unicode("").tag(sync=True)
    # whole-track operations: JS -> Python requests
    # {"op": "merge", "src", "dst"} | {"op": "split", "id", "z"} | {"op": "delete", "id", "z" (None: all)}
    # | {"op": "undo", "serial"},
    # plus a counter "n" so repeated identical requests still notify
    track_request = traitlets.Dict().tag(sync=True)
    # serials of the undoable track operations, oldest first (Python -> JS)
    track_undo_ids = traitlets.List(traitlets.Int()).tag(sync=True)

    # ortho mode ("" = off): the three ortho letters (fixed at construction), the
    # cursor {letter: index} (the ortho letters and Z / Y / X; a list of three is
    # read in the ortho letters' order), the axes' lengths, the ortho letters'
    # display sizes ({letter: size}; C / S / T: display-only) and their unit
    ortho = traitlets.Unicode("").tag(sync=True)
    ortho_position = traitlets.Union([traitlets.Dict(), traitlets.List()]).tag(sync=True)
    ortho_shape = traitlets.Dict().tag(sync=True)
    ortho_spacing = traitlets.Dict().tag(sync=True)
    ortho_unit = traitlets.Unicode("").tag(sync=True)
    show_crosshair = traitlets.Bool(True).tag(sync=True)
    # panels 1 and 2 (panel 0 uses image_to_js / labels_to_js); b"" outside ortho mode
    panel1_image_to_js = traitlets.Bytes(b"").tag(sync=True)
    panel1_labels_to_js = traitlets.Bytes(b"").tag(sync=True)
    panel2_image_to_js = traitlets.Bytes(b"").tag(sync=True)
    panel2_labels_to_js = traitlets.Bytes(b"").tag(sync=True)
    _PANEL_TRAITS = (("image_to_js", "labels_to_js"), ("panel1_image_to_js", "panel1_labels_to_js"),
                     ("panel2_image_to_js", "panel2_labels_to_js"))

    # the browser's tools (label_annotator.js ``tools``)
    _TOOLS = ("brush", "eraser", "fill", "picker", "background", "delete", "merge", "split")

    # traits the widget computes: not constructor kwargs
    _COMPUTED = frozenset({
        "shape_zyx", "image_to_js", "labels_to_js", "labels_prev_to_js", "labels_next_to_js", "labels_rev",
        "undo_epoch", "labels_from_js", "labels_resync", "data_range", "class_names", "counts_text", "status",
        "active_label_extent", "track_request", "track_undo_ids", "new_label_trigger",
        "sample_regions", "sample_name", "ortho_spacing", "ortho_unit", "ortho_shape",
        "panel1_image_to_js", "panel1_labels_to_js", "panel2_image_to_js", "panel2_labels_to_js",
    })

    def __init__(
        self,
        image=None,
        axes: str | None = None,
        labels=None,
        mode: str = "instance",
        classes: list[str] | None = None,
        channel_names: list[str] | None = None,
        channel_colors: list[str] | None = None,
        percentiles: tuple[float, float] | None = None,
        brush_radius: int = 2,
        keep_label: bool = False,
        show_adjacent: bool = False,
        background: bool = False,
        stack_names: list[str] | None = None,
        *,
        colormap=None,
        channel_labels: list[str] | None = None,
        pixel_sizes=None,
        vmin=None,
        vmax=None,
        gamma=None,
        z: int | None = None,
        auto_fill: bool | None = None,
        samples=None,
        sample_names: list[str] | None = None,
        ortho: str | None = None,
        **kwargs,
    ):
        ortho = _check_ortho(ortho)
        if mode not in ("instance", "semantic"):
            raise ValueError("mode must be 'instance' or 'semantic'")
        background = bool(background)
        if background and mode != "instance":
            raise ValueError("background=True is for instance mode; in semantic mode add a background class")
        # tnia-style aliases (D18): one spelling per call
        if colormap is not None:
            if channel_colors is not None:
                raise TypeError("pass channel_colors or its alias colormap, not both")
            channel_colors = colormap
        if channel_labels is not None:
            if channel_names is not None:
                raise TypeError("pass channel_names or its alias channel_labels, not both")
            channel_names = channel_labels
        # trait kwargs: computed traits and unknown names raise (they used to be ignored);
        # the traits the constructor sets are applied after its defaults, validated
        traits = type(self).class_trait_names()
        for k in kwargs:
            if k in self._COMPUTED:
                raise TypeError(f"{k!r} is computed by LabelAnnotator and cannot be passed")
            if k not in traits:
                raise TypeError(f"LabelAnnotator got an unexpected keyword argument {k!r}")
        managed = {k: kwargs.pop(k) for k in
                   ("active_label", "class_colors", "stack", "channel_visible", "auto_increment", "instance_palette",
                    "solo_channel", "ortho_position", "hidden_classes")
                   if k in kwargs}

        given_ps = pixel_sizes
        regions, values, sample_ps = [], None, None
        grid = None  # S / T entry letters and sizes (ortho mode reads planes across entries)
        if axes is not None:
            axes = _check_axes(axes)  # STCZYX letters, each at most once, Y and X required
        if samples is None and image is not None and _uses_unified_axes(image, axes):
            # one STCZYX vocabulary for every layout (see the class docstring): S entries
            # of 2D samples -> samples mode, of stacks (some Z > 1) -> stacks mode
            entries, letters, has_s, auto_names, grid = _split_input(image, axes, t_is_axis="T" in ortho)
            if not has_s:
                image, axes = entries[0], letters
            else:
                if sample_names is not None and stack_names is not None:
                    raise TypeError("name the S / T entries with sample_names or stack_names, not both")
                names_s_in = sample_names if sample_names is not None else stack_names
                if names_s_in is None:
                    names_s_in = auto_names  # "s<i> t<j>" when T > 1
                labels = _entry_labels(labels, len(entries))
                if not ortho and all(_size(e, letters, "Z") == 1 for e in entries):
                    samples, image, axes, sample_names, stack_names = entries, None, letters, names_s_in, None
                    if labels is not None:  # (1, y, x) per sample is fine too
                        labels = [None if v is None else (np.asarray(v)[0] if np.ndim(v) == 3 and np.shape(v)[0] == 1
                                                         else v) for v in labels]
                else:
                    image, axes, stack_names = entries, letters, names_s_in
        if samples is not None and ortho:
            raise ValueError("ortho does not compose with samples mode (unrelated 2D samples of different sizes); "
                             "pass the data as image= with axes")
        if samples is not None:
            if image is not None:
                raise TypeError("pass image or samples, not both")
            if stack_names is not None or "stack" in kwargs or "stack" in managed:
                raise TypeError("samples mode does not compose with a list of stacks (stack / stack_names)")
            n = len(samples) if isinstance(samples, (Sequence, np.ndarray)) else 0
            if sample_names is not None and len(sample_names) != n:
                raise ValueError(f"{n} samples but {len(sample_names)} sample_names")
            if labels is not None and (isinstance(labels, (str, bytes)) or len(labels) != n):
                raise ValueError(f"labels for samples must be a list with one (y, x) array or None per sample ({n})")
            image, regions, channel_colors, channel_names, ps, in_axes, values = _pack_samples(
                samples, axes, channel_colors, channel_names, given_ps)
            sample_ps = _parse_pixel_sizes(ps, has_z="Z" in in_axes)
            sample_labs = []
            for k, (lab, (y0, y1, x0, x1)) in enumerate(zip(labels if labels is not None else [None] * n, regions)):
                if lab is None:
                    sample_labs.append(None)
                    continue
                lab = np.asarray(lab)
                if lab.shape != (y1 - y0, x1 - x0):
                    raise ValueError(f"sample {k}: labels shape {lab.shape} does not match the sample {(y1 - y0, x1 - x0)}")
                sample_labs.append(_coerce_label_values(lab, background))
            top = BACKGROUND_ID - 1 if background else _MAX_WIRE_LABEL
            sample_labs, shifted = _shift_colliding_ids(sample_labs, mode == "instance", background, top)
            if shifted:
                warnings.warn("samples share instance ids; each sample's ids were shifted by the largest id of the "
                              "samples before it (ids are unique across samples)", UserWarning, stacklevel=2)
            labels = np.zeros(image.shape[1:], dtype=_STORE)
            for k, (lab, (y0, y1, x0, x1)) in enumerate(zip(sample_labs, regions)):
                if lab is not None:
                    labels[k, y0:y1, x0:x1] = lab
            axes, given_ps = "CZYX", None
            names_s = list(sample_names) if sample_names is not None else [f"sample {i}" for i in range(n)]
        elif image is None:
            raise TypeError("pass image (an array, DataArray or list of stacks) or samples")
        if isinstance(image, (list, tuple)):
            if not image:
                raise ValueError("image: empty list of stacks")
            imgs = list(image)
            if labels is None:
                labs = [None] * len(imgs)
            elif isinstance(labels, np.ndarray) or (
                isinstance(labels, Sequence) and not isinstance(labels, (str, bytes))
            ):
                labs = list(labels)  # a sequence, or an array with one entry per stack along axis 0
            else:
                raise TypeError(
                    "labels for a list of stacks must be a list (one array or None per stack) or an array "
                    f"stacked along axis 0, not {type(labels).__name__}"
                )
            if len(labs) != len(imgs):
                raise ValueError(f"{len(imgs)} stacks but {len(labs)} label arrays")
            if stack_names is not None and len(stack_names) != len(imgs):
                raise ValueError(f"{len(imgs)} stacks but {len(stack_names)} stack_names")
            names_in = list(stack_names) if stack_names is not None else [f"stack {i}" for i in range(len(imgs))]
            if grid is None or len(imgs) != int(np.prod([n for _, n in grid] or [1])):
                grid = [("S", len(imgs))]  # a list of stacks: its entries are S
        else:
            if _is_dataarray(image) and axes is not None:
                _split_input(image, axes)  # a DataArray's dims are its axes: a given axes must match them
            imgs, labs, names_in = [image], [labels], []
        # every stack (a DataArray in a list too) is unpacked by the viewers' rule;
        # names / colours come from the first stack unless given, pixel sizes per stack
        stacks = []
        for k, im in enumerate(imgs):
            czyx, in_axes, channel_colors, channel_names, ps = _unpack(im, axes, channel_colors, channel_names, given_ps)
            if k == 0:
                input_axes = in_axes
            elif czyx.shape[0] != stacks[0][0].shape[0]:
                raise ValueError(f"all stacks need the same channels: {stacks[0][0].shape[0]} vs {czyx.shape[0]}")
            stacks.append((czyx, _parse_pixel_sizes(ps, has_z="Z" in in_axes)))
        czyx = stacks[0][0]
        c = czyx.shape[0]
        grid = [(a, int(n)) for a, n in (grid or [])]
        if ortho:
            have = set(input_axes) | {a for a, _ in grid}
            missing = [a for a in ortho if a not in have]
            if missing:
                raise ValueError(f"ortho={ortho!r}: the input has no {', '.join(missing)} axis "
                                 f"(its axes: {''.join(a for a in _AXES if a in have)})")
            if set(ortho) & set("ST") and len({s_img.shape for s_img, _ in stacks}) > 1:
                raise ValueError(
                    f"ortho={ortho!r}: an S / T panel axis needs every S / T entry to have the same shape; "
                    f"got {sorted({s_img.shape for s_img, _ in stacks})} (C, Z, Y, X)")
        if "ortho_position" in managed and not ortho:
            raise TypeError("ortho_position is for ortho mode (pass ortho='ZYX' or another order)")

        names = list(channel_names) if channel_names else [f"ch{i}" for i in range(c)]
        if len(names) != c:
            raise ValueError(f"need {c} channel names/colors")
        colors = _channel_colors(channel_colors, c)
        classes = list(classes) if classes else (["foreground"] if mode == "semantic" else [])
        gamma = [_finite(g, "gamma") for g in per_channel(gamma, c, "gamma", default=1.0)]
        if any(g <= 0 for g in gamma):
            raise ValueError(f"gamma must be > 0, got {gamma}")
        visible = managed.pop("channel_visible", None)
        if isinstance(visible, (str, bytes)):
            raise ValueError(f"channel_visible must be a bool or a list of bools, got {visible!r}")
        visible = per_channel(visible, c, "channel_visible", True)
        if not all(isinstance(v, (bool, np.bool_)) for v in visible):
            raise ValueError(f"channel_visible must be bools, got {visible!r}")
        visible = [bool(v) for v in visible]
        class_colors = managed.pop("class_colors", None)
        if class_colors is not None:
            class_colors = _colour_list(class_colors, "class_colors")
            if len(class_colors) != len(classes):
                raise ValueError(f"{len(class_colors)} class_colors for {len(classes)} classes")
        palette = managed.pop("instance_palette", None)
        if palette is not None:
            palette = _colour_list(palette, "instance_palette")
            if not palette:
                raise ValueError("instance_palette must not be empty")
        auto_increment = managed.pop("auto_increment", None)
        if auto_increment is not None and keep_label and auto_increment:
            raise ValueError("keep_label=True means auto_increment=False; pass one of them")
        if auto_increment and mode == "semantic":
            raise ValueError("auto_increment is for instance mode (semantic mode paints fixed class ids)")
        auto_increment = (not keep_label) if auto_increment is None else bool(auto_increment)
        stack = managed.pop("stack", None)
        if stack is not None and not 0 <= int(stack) < len(stacks):
            raise ValueError(f"stack={stack} out of range [0, {len(stacks) - 1}]")
        active = managed.pop("active_label", None)
        if active is not None and mode == "semantic" and not 0 <= int(active) <= len(classes):
            raise ValueError(f"active_label={active} out of range [0, {len(classes)}] (semantic classes)")
        hidden = _check_hidden_classes(managed.pop("hidden_classes", None) or [], classes, mode)
        if active is not None and mode == "semantic" and 0 < int(active) and classes[int(active) - 1] in hidden:
            raise ValueError(f"active_label={active} is a hidden class ({classes[int(active) - 1]!r})")

        # cached (nonzero ids, pixel counts) per slice: extent / counts readouts, next id
        # (serial, flat idx, old values, value written, what) per track op
        # one track serial for the whole widget (not per stack): serials never repeat, so
        # the browser can tell a new op from one it has mirrored already
        self._track_serial = 0
        self._ready = False
        self._ortho = ortho
        self._panel_axes = _ortho_panels(ortho) if ortho else ()
        self._cursor_syncing = False
        self._grid = grid
        # the cursor's letters: the ortho letters, then Z / Y / X not among them
        self._cursor_letters = ortho + "".join(a for a in "ZYX" if a not in ortho) if ortho else ""
        # an S / T panel axis shows several stacks at once: one cursor for all of them
        self._shared_cursor = bool(set(ortho) & set("ST"))
        self._cpos = 0  # the cursor's channel (C an ortho letter)
        self._spatial_axes = "".join(a for a in input_axes if a in "ZYX")
        # every stack's state; the shown one is unparked into self._image & co below
        self._stack_idx = 0
        # labels version per stack, bumped by set_labels; with the stack index it
        # tags the slices sent to the browser and its edits (R4-01, _label_tag)
        self._lab_version = [0] * len(stacks)
        self._parked: list[dict | None] = []
        for k, ((s_img, ps), s_lab) in enumerate(zip(stacks, labs)):
            sz, sy, sx = s_img.shape[1:]
            if s_lab is None:
                sl = np.zeros((sz, sy, sx), dtype=_STORE)
            else:
                sl = np.asarray(s_lab)
                sl = sl[np.newaxis] if sl.ndim == 2 else sl
                if sl.shape != (sz, sy, sx):
                    where = "image spatial shape" if len(stacks) == 1 else f"stack {k}: image"
                    raise ValueError(f"labels shape {np.asarray(s_lab).shape} does not match {where} {(sz, sy, sx)}")
                sl = _coerce_label_values(sl, background)
            auto, lo, hi, drange = _channel_ranges(s_img, percentiles, vmin, vmax, values=values)
            self._parked.append(dict(
                image=s_img, labels=sl, limits=auto, vmin=lo, vmax=hi, data_range=drange,
                ps=ps if sample_ps is None else sample_ps,
                hist=[None] * sz, undo=[], z=0 if regions else sz // 2,
                pos={"Z": sz // 2, "Y": sy // 2, "X": sx // 2},
                # ortho display sizes (warns once here if a size is unknown)
                spacing=_ortho_spacing(ps if sample_ps is None else sample_ps, ortho,
                                       {"Z": sz, "Y": sy, "X": sx, "C": c, **dict(grid)}) if ortho else None,
            ))
        # samples mode: [y0, y1, x0, x1] per z (empty otherwise)
        self._regions = [list(map(int, r)) for r in regions]
        st = self._unpark(0)

        super().__init__(**kwargs)
        nz, ny, nx = self._labels.shape
        with self.hold_sync():
            self.stack_names = names_in
            self.sample_regions = self._regions
            self.sample_names = names_s if regions else []
            self.shape_zyx = [nz, ny, nx]
            self.channel_names = names
            self.channel_colors = colors
            self.channel_visible = visible
            self.data_range = st["data_range"]
            self.vmin = st["vmin"]
            self.vmax = st["vmax"]
            self.gamma = gamma
            self.mode = mode
            self.class_names = classes
            self.hidden_classes = hidden
            self.class_colors = class_colors if class_colors is not None else _class_palette(len(classes))
            self.instance_palette = palette if palette is not None else [_rgb_hex(c) for c in LABELS_CMAP_COLORS]
            self.auto_fill = (mode == "instance") if auto_fill is None else bool(auto_fill)
            self.auto_increment = mode == "instance" and auto_increment
            self.brush_radius = brush_radius
            self.show_adjacent = bool(show_adjacent)
            self.background = background
            self.ortho = ortho
            self.active_label = self._next_label() if mode == "instance" else self._first_shown_class()
            self.z = st["z"]
            self._update_sample_name()
            self._ready = True
            self._frozen = True  # mode / background / ortho are fixed from here on
            self._send_slice()
            self._update_extent()
            self._update_counts()
        # the user's choices, applied once the geometry is known (stack, then z, then the id)
        if stack is not None:
            self.stack = int(stack)
        if z is not None:
            nz = self._labels.shape[0]
            if not 0 <= int(z) < nz:
                raise ValueError(f"z={z} out of range [0, {nz - 1}]")
            self.z = int(z)
        pos = managed.pop("ortho_position", None)
        if pos is not None:
            try:
                self.ortho_position = dict(pos) if isinstance(pos, dict) else list(pos)
            except traitlets.TraitError as e:
                raise ValueError(str(e)) from None
        if active is not None:
            self.active_label = int(active)
        solo = managed.pop("solo_channel", None)
        if solo is not None:  # validated against the channel names, which are known only now
            try:
                self.solo_channel = solo
            except traitlets.TraitError as e:
                raise ValueError(str(e)) from None

    # ------------------------------------------------------------------ sync
    def _slice_u8(self, z: int) -> np.ndarray:
        """The 8-bit display slice: each channel scaled from ``vmin`` (0) to ``vmax`` (255), in data units.

        Computed in float64 (``vmin`` is subtracted before any rounding, so a
        narrow window on data far from 0 keeps its 256 levels). The last
        slice is cached per channel: a range change re-reads only the
        channels whose ``vmin``/``vmax`` changed.
        """
        return self._u8((id(self._image), int(z)), lambda i: self._image[i, z],
                        self._image.shape[:1] + self._image.shape[2:], "_u8_cache")

    def _plane_u8(self, k: int) -> np.ndarray:
        """The 8-bit display plane of ortho panel ``k`` (``(C, rows, cols)``), cached like :meth:`_slice_u8`.

        Every channel spans the shown stack's ``vmin`` .. ``vmax`` (an S / T
        panel axis shows other stacks at the shown one's display range). A
        panel with C as rows or columns shows channel ``i`` on its line
        ``i`` only, and a panel normal to C only the cursor's channel: the
        other channels' pixels are 0 there (NaN before quantising), so the
        browser's composite shows each line in its channel's colour.
        """
        normal, rows, cols = self._panel_axes[k]
        pos = self._pos()
        inner, parts = self._panel_parts(k, pos)
        sizes = self._sizes()
        h, w = sizes[rows], sizes[cols]
        key = (tuple(sorted((a, v) for a, v in pos.items() if a not in (rows, cols))),
               tuple(id(self._entry_state(e)[0]) for e, _, _ in parts))

        def plane(c):  # channel c's raw values (c None: C is a panel axis)
            letters = (["C"] if c is None else []) + [a for a in "ZYX" if a in inner]
            if len(parts) == 1 and parts[0][2] == (slice(None), slice(None)):
                e, sel, _ = parts[0]
                return _arrange(self._entry_state(e)[0][(slice(None) if c is None else c,) + sel], letters, inner)
            out = np.empty((h, w), dtype=self._image.dtype)
            for e, sel, o in parts:
                out[o] = _arrange(self._entry_state(e)[0][(slice(None) if c is None else c,) + sel], letters, inner)
            return out

        def channel(i):
            if "C" in (rows, cols):
                raw, out = plane(None), np.full((h, w), np.nan)
                line = (i, slice(None)) if rows == "C" else (slice(None), i)
                out[line] = raw[line]
                return out
            if normal == "C" and i != pos["C"]:
                return np.full((h, w), np.nan)
            return plane(i)

        return self._u8(key, channel, (self._image.shape[0], h, w), f"_u8_cache_panel{k}")

    def _u8(self, key, channel, shape, slot: str) -> np.ndarray:
        """``(C, h, w)`` 8-bit planes, channel ``i`` read by ``channel(i)`` only when its range changed (cache in ``slot``)."""
        cache = getattr(self, slot, None)
        if cache is not None and cache[0] != key:
            cache = None
        out = np.empty(shape, dtype=np.uint8)
        ranges = []
        for i in range(out.shape[0]):
            lo, hi = float(self.vmin[i]), float(self.vmax[i])
            ranges.append((lo, hi))
            if cache is not None and cache[1][i] == (lo, hi):
                out[i] = cache[2][i]
                continue
            s = np.asarray(channel(i), dtype=np.float64)
            if hi > lo:
                s = (s - lo) * (255.0 / (hi - lo))
            else:  # crossed sliders: a threshold
                s = np.where(s > lo, 255.0, 0.0)
            # NaN survives the clip and would warn in the uint8 cast: show it as 0
            np.nan_to_num(s, copy=False, nan=0.0, posinf=255.0, neginf=0.0)
            np.clip(s, 0, 255, out=s)
            out[i] = s.astype(np.uint8)
        setattr(self, slot, (key, ranges, out))
        return out

    @traitlets.validate("vmin", "vmax", "gamma")
    def _valid_range(self, proposal):
        v = list(proposal["value"])
        name = proposal["trait"].name
        if getattr(self, "_ready", False) and len(v) != self._image.shape[0]:
            raise traitlets.TraitError(f"{name} needs {self._image.shape[0]} values (one per channel), got {len(v)}")
        if not all(np.isfinite(x) for x in v):
            raise traitlets.TraitError(f"{name} values must be finite, got {v}")
        if name == "gamma" and any(x <= 0 for x in v):
            raise traitlets.TraitError(f"gamma values must be > 0, got {v}")
        return v

    @traitlets.observe("vmin", "vmax")
    def _on_range(self, change):
        """Re-quantise the shown slice for the new range (labels are not re-sent)."""
        if not getattr(self, "_ready", False) or getattr(self, "_switching", False):
            return
        dr = [list(r) for r in self.data_range]
        changed = False
        for i, r in enumerate(dr):
            lo, hi = min(r[0], self.vmin[i], self.vmax[i]), max(r[1], self.vmin[i], self.vmax[i])
            if (lo, hi) != (r[0], r[1]):
                r[0], r[1], changed = lo, hi, True
        with self.hold_sync():
            if changed:  # the sliders must be able to show the new value
                self.data_range = dr
            if self._ortho:
                for k in range(3):
                    self._send_panel(k, labels=False)
            else:
                self.image_to_js = encode_image_slice(self._slice_u8(self.z), self.z)

    @traitlets.validate("solo_channel")
    def _valid_solo(self, proposal):
        v = proposal["value"]
        if v is None:
            return None
        names = list(self.channel_names) or [f"ch{i}" for i in range(self._image.shape[0])]
        if isinstance(v, str):
            if names.count(v) != 1:
                raise traitlets.TraitError(
                    f"solo_channel {v!r} is not a channel name (or is not unique); channels: {names}")
            return names.index(v)
        if isinstance(v, (bool, np.bool_)) or not 0 <= v < self._image.shape[0]:
            raise traitlets.TraitError(
                f"solo_channel must be None, a channel index in [0, {self._image.shape[0] - 1}] or a name; got {v!r}")
        return int(v)

    @traitlets.validate("mode", "background", "ortho")
    def _valid_fixed(self, proposal):
        name, v = proposal["trait"].name, proposal["value"]
        if getattr(self, "_frozen", False) and v != getattr(self, name):
            raise traitlets.TraitError(
                f"{name} is fixed at construction (labels and ids depend on it); create a new LabelAnnotator"
            )
        return v

    @traitlets.validate("opacity")
    def _valid_opacity(self, proposal):
        v = proposal["value"]
        if not 0.0 <= v <= 1.0:
            raise traitlets.TraitError(f"opacity must be in [0, 1], got {v}")
        return v

    @traitlets.validate("tool")
    def _valid_tool(self, proposal):
        v = proposal["value"]
        if v not in self._TOOLS:
            raise traitlets.TraitError(f"tool must be one of {', '.join(self._TOOLS)}; got {v!r}")
        return v

    def _label_tag(self) -> tuple[int, int]:
        """``(stack, labels version)`` of the shown labels: the tag of ``labels_to_js`` and of current edits.

        With an S / T ortho letter the panels show several stacks: the version
        is then the sum of every stack's (each only grows), so replacing any
        stack's labels makes edits painted before it stale.
        """
        if getattr(self, "_shared_cursor", False):
            return self._stack_idx, sum(self._lab_version)
        return self._stack_idx, self._lab_version[self._stack_idx]

    def _encode_shown(self) -> bytes:
        """``labels_to_js`` for the shown slice: its labels, tagged with :meth:`_label_tag`."""
        if self._ortho:
            return self._encode_panel(0)
        return encode_label_slice(self._labels[self.z], self.z, *self._label_tag())

    # ------------------------------------------------------------ ortho mode
    def _encode_panel(self, k: int) -> bytes:
        """Labels message of ortho panel ``k``: its plane, tagged ``(stack, labels version, k)``."""
        index = self._pos()[self._panel_axes[k][0]]
        return encode_label_slice(self._panel_labels(k), index, *self._label_tag(), panel=k)

    def _send_panel(self, k: int, image: bool = True, labels: bool = True) -> None:
        """Send ortho panel ``k``'s 8-bit image and / or its labels (its plane through the cursor)."""
        img_trait, lab_trait = self._PANEL_TRAITS[k]
        if image:
            setattr(self, img_trait, encode_image_slice(self._plane_u8(k), self._pos()[self._panel_axes[k][0]]))
        if labels:
            setattr(self, lab_trait, self._encode_panel(k))

    # the cursor over every axis a panel can need: Z / Y / X (per stack, or shared
    # with an S / T ortho letter), C (an ortho letter) and the shown entry's S / T
    def _entry_coords(self, e: int) -> dict:
        if not self._grid:
            return {}
        idx = np.unravel_index(int(e), [n for _, n in self._grid])
        return {a: int(i) for (a, _), i in zip(self._grid, idx)}

    def _entry_at(self, co: dict) -> int:
        if not self._grid:
            return 0
        return int(np.ravel_multi_index([int(co[a]) for a, _ in self._grid], [n for _, n in self._grid]))

    def _entry_state(self, e: int) -> tuple:
        """``(CZYX image, ZYX labels, slice histograms)`` of entry (stack) ``e``, shown or parked."""
        if e == self._stack_idx:
            return self._image, self._labels, self._slice_hist
        p = self._parked[e]
        return p["image"], p["labels"], p["hist"]

    def _sizes(self) -> dict:
        """Length of every axis a panel can show (C, Z, Y, X of the shown stack, S / T entries)."""
        out = dict(zip("ZYX", self._labels.shape))
        out["C"] = int(self._image.shape[0])
        out.update(self._grid)
        return out

    def _pos(self) -> dict:
        p = dict(self._cursor)
        if "C" in self._ortho:
            p["C"] = self._cpos
        p.update(self._entry_coords(self._stack_idx))
        return p

    def _panel_parts(self, k: int, pos: dict | None = None) -> tuple:
        """How panel ``k``'s plane maps onto the stacks: ``(inner, [(entry, zyx index, plane index), ...])``.

        ``inner`` are the panel's row / column letters inside one stack (C,
        Z, Y, X); an S / T row or column axis gives one part per entry along
        it. The ZYX index (basic indexing) selects the part in the entry's
        (Z, Y, X) labels, the plane index places it in the (rows, cols) plane.
        """
        normal, rows, cols = self._panel_axes[k]
        pos = self._pos() if pos is None else pos
        ent = [a for a, _ in self._grid]
        var = [a for a in (rows, cols) if a in ent]
        inner = tuple(a for a in (rows, cols) if a not in ent)
        sizes = self._sizes()
        sel = tuple(slice(None) if a in inner else int(pos[a]) for a in "ZYX")
        parts = []
        for vals in itertools.product(*(range(sizes[a]) for a in var)):
            co = {a: pos[a] for a in ent}
            co.update(zip(var, vals))
            plane_idx = tuple(co[a] if a in var else slice(None) for a in (rows, cols))
            parts.append((self._entry_at(co), sel, plane_idx))
        return inner, parts

    def _panel_labels(self, k: int, pos: dict | None = None) -> np.ndarray:
        """Labels of ortho panel ``k`` (rows, cols); constant along a C row / column axis."""
        normal, rows, cols = self._panel_axes[k]
        inner, parts = self._panel_parts(k, pos)
        letters = [a for a in "ZYX" if a in inner]
        nc = int(self._image.shape[0])
        if len(parts) == 1 and parts[0][2] == (slice(None), slice(None)):
            e, sel, _ = parts[0]
            return _arrange(self._entry_state(e)[1][sel], letters, inner, nc)
        sizes = self._sizes()
        out = np.empty((sizes[rows], sizes[cols]), dtype=_STORE)
        for e, sel, o in parts:
            out[o] = _arrange(self._entry_state(e)[1][sel], letters, inner, nc)
        return out

    def _sync_ortho_traits(self) -> None:
        """``ortho_position`` / ``ortho_shape`` / ``ortho_spacing`` / ``ortho_unit`` of the shown stack."""
        self._cursor_syncing = True
        try:
            pos = self._pos()
            self.ortho_position = {a: pos[a] for a in self._cursor_letters}
        finally:
            self._cursor_syncing = False
        sizes = self._sizes()
        self.ortho_shape = {a: sizes[a] for a in self._cursor_letters}
        self.ortho_spacing, self.ortho_unit = self._spacing

    @traitlets.validate("ortho_position")
    def _valid_ortho_position(self, proposal):
        v = proposal["value"]
        if not getattr(self, "_ortho", ""):
            if v:
                raise traitlets.TraitError("ortho_position is for ortho mode (LabelAnnotator(..., ortho='ZYX'))")
            return {}
        if isinstance(v, (list, tuple)):
            if len(v) != 3:
                raise traitlets.TraitError(
                    f"ortho_position: a list needs 3 indices (order {self._ortho!r}), or pass a dict; got {v!r}")
            v = dict(zip(self._ortho, v))
        if not hasattr(self, "_cursor"):
            return dict(v)
        pos, sizes = self._pos(), self._sizes()
        out = {a: pos[a] for a in self._cursor_letters}
        for a, i in v.items():
            a = str(a).upper()
            if a not in out:
                raise traitlets.TraitError(
                    f"ortho_position: {a!r} is not a cursor axis (axes {', '.join(self._cursor_letters)})")
            if isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer, float)):
                raise traitlets.TraitError(f"ortho_position[{a!r}] must be an integer index, got {i!r}")
            out[a] = int(min(max(int(i), 0), sizes[a] - 1))
        return out

    @traitlets.observe("ortho_position")
    def _on_ortho_position(self, change):
        if self._ortho and not self._cursor_syncing and getattr(self, "_ready", False):
            self._move_cursor(change["new"])

    def _move_cursor(self, upd: dict) -> None:
        """Move the ortho cursor (``{letter: index}``, clamped) and send the panels whose plane changed.

        A panel's plane changes when the cursor moves along an axis that is
        not one of its rows / columns (its normal, or a letter outside the
        three, such as Z in ``"TYX"``); for the other panels only the
        crosshair moves, which the browser draws from ``ortho_position``. A
        move along C re-sends the labels too (the same values: labels have no
        C axis, but the message carries the plane's index); a move along an
        S / T ortho letter shows another stack (``stack``).
        """
        pos, sizes = self._pos(), self._sizes()
        new = dict(pos)
        for a, v in upd.items():
            if a in new:
                new[a] = int(min(max(int(v), 0), sizes[a] - 1))
        changed = [a for a in new if new[a] != pos[a]]
        self._cursor = {a: new[a] for a in "ZYX"}
        if "C" in new:
            self._cpos = new["C"]
        ent = [a for a, _ in self._grid]
        if any(a in ent for a in changed):
            self.stack = self._entry_at({a: new[a] for a in ent})  # sends every panel
            return
        with self.hold_sync():
            self._cursor_syncing = True
            try:
                self.ortho_position = {a: new[a] for a in self._cursor_letters}
                self.z = new["Z"]
            finally:
                self._cursor_syncing = False
            for k, (_, rows, cols) in enumerate(self._panel_axes):
                if any(a not in (rows, cols) for a in changed):
                    self._send_panel(k)
            if "Z" in changed:
                self._send_adjacent()
                self._update_counts()

    def _stale(self, tag, what: str) -> bool:
        """True (and a status message) when an edit's tag is not the shown labels' (R4-01).

        The browser tags every edit with the slice it was made on; a tag from
        another stack (a click right after a stack switch, before the new
        slice arrived) or from labels that ``set_labels`` replaced must not be
        applied to the shown stack. Untagged edits (Python API) pass.
        """
        if tag is None or tuple(int(t) for t in tag[:2]) == self._label_tag():
            return False
        s = int(tag[0])
        if s != self._stack_idx:
            name = self.stack_names[s] if 0 <= s < len(self.stack_names) else f"stack {s}"
            self.status = f"ignored {what} made on {name} after switching away from it; nothing was changed"
        else:
            self.status = f"ignored {what} made before the labels were replaced (set_labels); nothing was changed"
        return True

    def _send_slice(self):
        z = self.z
        with self.hold_sync():
            if self._ortho:  # every panel, and the cursor / display sizes of the shown stack
                self._sync_ortho_traits()
                for k in range(3):
                    self._send_panel(k)
            else:
                self.image_to_js = encode_image_slice(self._slice_u8(z), z)
                self.labels_to_js = self._encode_shown()
            self._send_adjacent()

    def _send_labels(self):
        """Re-send the current slice's labels and its neighbours (after a volume edit).

        ``labels_rev`` is bumped so the browser reloads the slice even when the
        encoded bytes equal the previous ``labels_to_js`` (e.g. a merge that
        restores what Python last sent, after browser strokes Python has
        received but never echoed); otherwise the browser would keep showing,
        and later send back, its stale slice.
        """
        with self.hold_sync():
            if self._ortho:
                for k in range(3):
                    self._send_panel(k, image=False)
            else:
                self.labels_to_js = self._encode_shown()
            self._send_adjacent()
            self.labels_rev += 1

    def _send_adjacent(self):
        nz = self._labels.shape[0]

        def enc(k):
            # samples mode: neighbouring slices are unrelated samples, no onion skin
            on = self.show_adjacent and not self._regions
            return encode_label_slice(self._labels[k], k) if on and 0 <= k < nz else b""

        self.labels_prev_to_js = enc(self.z - 1)
        self.labels_next_to_js = enc(self.z + 1)

    @traitlets.observe("show_adjacent")
    def _on_show_adjacent(self, change):
        if hasattr(self, "_image"):
            self._send_adjacent()

    def _park(self) -> dict:
        return dict(
            image=self._image, labels=self._labels, limits=self._limits, hist=self._slice_hist,
            undo=self._track_undo, z=int(self.z), ps=self._ps, pos=dict(self._cursor), spacing=self._spacing,
            vmin=list(self.vmin), vmax=list(self.vmax), data_range=[list(r) for r in self.data_range],
        )

    def _unpark(self, k: int) -> dict:
        """Make stack ``k`` the shown one (Python state only); returns its parked dict."""
        st = self._parked[k]
        self._parked[k] = None
        self._stack_idx = k
        self._image, self._labels, self._limits = st["image"], st["labels"], st["limits"]
        self._slice_hist, self._track_undo, self._ps = st["hist"], st["undo"], st["ps"]
        if not (self._shared_cursor and hasattr(self, "_cursor")):
            self._cursor = dict(st["pos"])  # the ortho cursor (Z is z); every stack keeps its own
        self._spacing = st["spacing"]
        return st

    @property
    def pixel_sizes(self) -> dict:
        """Pixel sizes of the shown stack, ``{'Z', 'Y', 'X', 'unit'}`` in µm (None where unknown).

        From ``pixel_sizes=`` (any form the package accepts; known length units
        are converted to µm) or, for a DataArray, its calibrated coordinates.
        :meth:`save` writes Y/X as TIFF resolution. Display stays in pixels.
        """
        return dict(self._ps)

    @traitlets.validate("stack")
    def _valid_stack(self, proposal):
        n = max(1, len(self._parked)) if hasattr(self, "_parked") else 1
        return int(min(max(proposal["value"], 0), n - 1))

    @traitlets.observe("stack")
    def _on_stack(self, change):
        if not hasattr(self, "_parked") or change["new"] == self._stack_idx:
            return
        self._parked[self._stack_idx] = self._park()
        st = self._unpark(change["new"])
        with self.hold_sync():
            nz, ny, nx = self._labels.shape
            self.shape_zyx = [nz, ny, nx]
            # each stack keeps its own display range; the slice is sent once below
            self._switching = True
            try:
                self.data_range = st["data_range"]
                self.vmin, self.vmax = st["vmin"], st["vmax"]
            finally:
                self._switching = False
            self.track_undo_ids = [u[0] for u in self._track_undo]
            # triggers _send_slice when it differs; resend anyway below (ortho: z is the cursor's Z)
            self._cursor_syncing = bool(self._ortho)
            try:
                self.z = self._cursor["Z"] if self._ortho else st["z"]
            finally:
                self._cursor_syncing = False
            self._send_slice()
            self.labels_rev += 1
            self.undo_epoch += 1  # the browser's slice snapshots belong to the previous stack
            if self.mode == "instance":
                self.active_label = self._next_label()
            self._update_extent()
            self._update_counts()

    @property
    def stack_labels(self) -> list[np.ndarray]:
        """Labels of every stack (copies, ``uint32``, (Z)YX), in input order."""
        out = []
        for k, p in enumerate(self._parked):
            lab = self._labels if k == self._stack_idx else p["labels"]
            out.append(_restore_axes(lab.astype(np.uint32), self._spatial_axes))
        return out

    @traitlets.validate("z")
    def _valid_z(self, proposal):
        nz = self._image.shape[1] if hasattr(self, "_image") else 1
        return int(min(max(proposal["value"], 0), nz - 1))

    @traitlets.observe("z")
    def _on_z(self, change):
        if hasattr(self, "_image") and self._ortho:
            # z is the cursor's Z: only the panel whose normal is Z changes
            if not self._cursor_syncing:
                self._move_cursor({"Z": int(self.z)})
            return
        if hasattr(self, "_image"):
            self._send_slice()
            self._update_counts()
            self._update_sample_name()
            if self._regions and self.mode == "instance" and getattr(self, "_ready", False):
                # ids are unique across samples: an active id used by another sample is not reused
                a = int(self.active_label)
                if a and any(k != self.z for k in self.label_extent(a)):
                    self.active_label = self._next_label()

    # ------------------------------------------------------------ samples mode
    def _update_sample_name(self) -> None:
        names = self.sample_names
        self.sample_name = names[self.z] if self._regions and self.z < len(names) else ""

    def _pad_mask(self, z: int) -> np.ndarray | None:
        """``(Y, X)`` bool, True in slice ``z``'s padding (samples mode); None otherwise."""
        if not self._regions:
            return None
        y0, y1, x0, x1 = self._regions[z]
        pad = np.ones(self._labels.shape[1:], dtype=bool)
        pad[y0:y1, x0:x1] = False
        return pad

    def _clip_padding(self, vol: np.ndarray) -> int:
        """Zero ``vol`` ((Z, Y, X) labels) outside the samples' regions, in place; returns the pixels cleared."""
        n = 0
        for z in range(vol.shape[0]) if self._regions else ():
            pad = self._pad_mask(z)
            n += int(np.count_nonzero(vol[z][pad]))
            vol[z][pad] = 0
        return n

    def _need_samples(self, what: str) -> None:
        if not self._regions:
            raise ValueError(f"{what} is for samples mode (LabelAnnotator(samples=[...]))")

    @property
    def sample_labels(self) -> list[np.ndarray]:
        """Labels of every sample cut to its own ``(y_i, x_i)`` shape (copies, ``uint32``; samples mode)."""
        self._need_samples("sample_labels")
        return [self._labels[k, y0:y1, x0:x1].astype(np.uint32) for k, (y0, y1, x0, x1) in enumerate(self._regions)]

    def sample_labels_signed(self) -> list[np.ndarray]:
        """:attr:`sample_labels` as ``int32`` with ``BACKGROUND_ID`` -> -1 (signed convention, see :meth:`labels_signed`)."""
        self._need_samples("sample_labels_signed")
        return [self._signed(self._labels[k, y0:y1, x0:x1]) for k, (y0, y1, x0, x1) in enumerate(self._regions)]

    def set_sample_labels(self, i: int, labels) -> None:
        """Replace the labels of sample ``i`` (a ``(y_i, x_i)`` array; samples mode).

        Values as for :meth:`set_labels` (signed input with ``background``).
        Instance ids that also occur in another sample are shifted above the
        largest id of the other samples (with a warning), so ids stay unique.
        Like :meth:`set_labels`, this clears the undo histories.
        """
        self._need_samples("set_sample_labels")
        i = int(i)
        if not 0 <= i < len(self._regions):
            raise ValueError(f"sample {i} out of range [0, {len(self._regions) - 1}]")
        y0, y1, x0, x1 = self._regions[i]
        lab = np.asarray(labels)
        if lab.shape != (y1 - y0, x1 - x0):
            raise ValueError(f"sample {i}: labels shape {lab.shape} does not match the sample {(y1 - y0, x1 - x0)}")
        lab = _coerce_label_values(lab, self.background)
        vol = self._labels.copy()
        vol[i] = 0
        if self.mode == "instance":
            others = np.unique(vol)
            others = others[(others != 0) & ((others != BACKGROUND_ID) if self.background else True)]
            cell = (lab != 0) & ((lab != BACKGROUND_ID) if self.background else True)
            if np.isin(lab[cell], others).any():
                off = int(others.max())
                if lab[cell].size and int(lab[cell].max()) + off > self._max_cell_id():
                    raise ValueError(f"sample {i}: shifting ids above {off} exceeds id {self._max_cell_id()}; relabel first")
                lab = lab.astype(np.int64)
                lab[cell] += off
                lab = lab.astype(_STORE)
                warnings.warn(f"sample {i}: ids also used by other samples were shifted by {off} "
                              "(ids are unique across samples)", UserWarning, stacklevel=2)
        vol[i, y0:y1, x0:x1] = lab
        self.set_labels(vol)

    @traitlets.observe("background")
    def _on_background(self, change):
        if hasattr(self, "_slice_hist"):
            self._update_extent()
            self._update_counts()

    @traitlets.observe("labels_from_js")
    def _on_labels_from_js(self, change):
        buf = change["new"]
        if buf is None:
            return
        try:
            if len(bytes(buf)) == 0:
                return
            z, tag, lab = _decode_label_message(buf)
            if tag is not None and len(tag) == 3:  # an ortho panel's plane
                if not self._stale(tag, f"an edit of panel {tag[2]}"):
                    self._apply_panel_edit(int(tag[2]), z, lab)
                return
            if self._stale(tag, f"an edit of z={z}"):
                return
            if lab.shape != self._labels.shape[1:] or not 0 <= z < self._labels.shape[0]:
                self.status = f"ignored label message for z={z} with shape {lab.shape}"
                return
            advance = self.mode == "instance" and self.auto_increment
            before = self._cell_ids() if advance else None
            self._labels[z] = lab
            pad = self._pad_mask(z)
            dropped = int(np.count_nonzero(self._labels[z][pad])) if pad is not None else 0
            if dropped:  # never stored: the browser clips edits, this is the guarantee
                self._labels[z][pad] = 0
            self._slice_hist[z] = None
            # auto-increment advances only after an edit that created a new object
            # (an id absent from the volume before it). An edit of an existing
            # object (e.g. picked with the picker), an eraser or background
            # stroke and a stroke that changed nothing keep the active id.
            if advance and self._created_ids(z, before).size:
                self.active_label = self._next_label()
            self._update_extent()
            self._update_counts()
            if dropped:
                self.status = f"dropped {dropped} labelled px in the padding of {self.sample_names[z]} (outside the sample)"
                if z == self.z:
                    self._send_labels()  # the browser must not keep showing them
            if self._ortho:  # a z slice written from Python: the other panels cross it
                self._send_labels()
        finally:
            # traitlets (and the hosts) drop a value equal to the current one, so a
            # second identical message (e.g. "clear slice" again after set_labels or
            # a stack switch changed the slice) would be lost: forget this one
            self.labels_from_js = None

    def _apply_panel_edit(self, k: int, index: int, lab: np.ndarray) -> None:
        """Write an edited plane of ortho panel ``k`` (at ``index`` along its normal) into the volume.

        The plane may span several stacks (an S / T row or column axis): each
        stack's part is written to that stack. Labels have no C axis: along a
        C row / column axis a voxel takes the value of its last changed C line
        (the browser shows every line equal, so they agree).
        """
        if not self._ortho or not 0 <= k < 3:
            self.status = f"ignored an edit of panel {k}: " + ("not in ortho mode" if not self._ortho else "no such panel")
            return
        normal, rows, cols = self._panel_axes[k]
        sizes, pos = self._sizes(), self._pos()
        if lab.shape != (sizes[rows], sizes[cols]) or not 0 <= index < sizes[normal]:
            self.status = f"ignored label message for panel {k} ({normal}={index}) with shape {lab.shape}"
            return
        if normal in dict(self._grid) and index != pos[normal]:
            self.status = f"ignored an edit of panel {k} made at {normal.lower()}={index}: the cursor moved"
            return
        pos[normal] = index
        inner, parts = self._panel_parts(k, pos)
        flat = [a for a in inner if a != "C"]  # the part's axes in the labels, in panel order
        zyx = [a for a in "ZYX" if a in flat]
        to_zyx = [flat.index(a) for a in zyx]
        advance = self.mode == "instance" and self.auto_increment
        before = self._cell_ids() if advance else None
        written, touched = [], {}
        for e, sel, o in parts:
            _, vol, hist = self._entry_state(e)
            cur = np.asarray(vol[sel])  # (Z, Y, X) order
            new = np.asarray(lab[o])  # panel order, with C
            if "C" in inner:
                ci = inner.index("C")
                old = np.transpose(cur, np.argsort(to_zyx)) if cur.ndim > 1 else cur
                ch = new != np.expand_dims(old, ci)
                last = ch.shape[ci] - 1 - np.argmax(np.flip(ch, axis=ci), axis=ci)
                picked = np.take_along_axis(new, np.expand_dims(last, ci), axis=ci).squeeze(ci)
                new = np.where(ch.any(axis=ci), picked, old)
            new = np.transpose(new, to_zyx) if new.ndim > 1 else new
            diff = cur != new
            if not diff.any():
                continue
            written.append(np.atleast_1d(new[diff]))
            if "Z" in zyx:
                other = tuple(i for i in range(diff.ndim) if i != zyx.index("Z"))
                zs = np.flatnonzero(diff.any(axis=other) if other else diff).tolist()
            else:
                zs = [int(sel[0])]
            if cur.ndim:
                vol[sel] = new
            else:
                vol[sel] = new.item()
            for z in zs:
                hist[int(z)] = None
            touched.setdefault(e, set()).update(int(z) for z in zs)
        if not touched:
            return
        if advance:  # as for a z slice: advance only after an edit that created a new object
            new_ids = np.unique(np.concatenate(written))
            new_ids = new_ids[new_ids != 0]
            if self.background:
                new_ids = new_ids[new_ids != BACKGROUND_ID]
            if np.setdiff1d(new_ids, before).size:
                self.active_label = self._next_label()
        if self.show_adjacent and touched.get(self._stack_idx, set()) & {self.z - 1, self.z + 1}:
            self._send_adjacent()  # the z±1 outlines show slices this edit changed
        self._update_extent()
        self._update_counts()

    @traitlets.observe("labels_resync")
    def _on_labels_resync(self, change):
        """A newly rendered view starts from ``labels_to_js``: re-send it if browser strokes made it stale."""
        if not hasattr(self, "_image"):
            return
        if self._ortho:
            if any(bytes(getattr(self, self._PANEL_TRAITS[k][1])) != self._encode_panel(k) for k in range(3)):
                self._send_labels()
        elif bytes(self.labels_to_js) != self._encode_shown():
            self._send_labels()

    @traitlets.observe("new_label_trigger")
    def _on_new_label(self, change):
        self.active_label = self._next_label()

    def _max_cell_id(self) -> int:
        """Largest id usable for an object: 65535, or 65534 when 65535 is the background id."""
        return BACKGROUND_ID - 1 if self.background else _MAX_WIRE_LABEL

    def _cell_ids(self) -> np.ndarray:
        """Sorted ids present in the volume, excluding 0 and (with ``background``) ``BACKGROUND_ID``."""
        ids = [self._hist(z)[0] for z in range(self._labels.shape[0])]
        ids = np.unique(np.concatenate(ids)) if ids else np.zeros(0, np.intp)
        return ids[ids != BACKGROUND_ID] if self.background else ids

    def _created_ids(self, z: int, before: np.ndarray) -> np.ndarray:
        """Object ids on slice ``z`` that are not in ``before`` (``_cell_ids()`` taken before an edit)."""
        ids = self._ids_in_slice(z)
        if self.background:
            ids = ids[ids != BACKGROUND_ID]
        return np.setdiff1d(ids, before, assume_unique=True)

    def _next_label(self) -> int:
        """``max + 1`` over the object ids; once that exceeds the largest usable id
        (65535, or 65534 with ``background``), the smallest unused id. Never the background id."""
        top = self._max_cell_id()
        ids = self._cell_ids()
        nxt = int(ids[-1]) + 1 if ids.size else 1
        if nxt <= top:
            return nxt
        free = np.setdiff1d(np.arange(1, top + 1), ids, assume_unique=True)
        if free.size == 0:
            raise ValueError(f"all ids 1..{top} are in use")
        return int(free[0])

    @traitlets.validate("active_label")
    def _valid_active_label(self, proposal):
        v = int(proposal["value"])
        if not 0 <= v <= _MAX_WIRE_LABEL:
            # the browser paints uint16: a larger id would wrap (65536 -> 0, 65537 -> 1)
            raise traitlets.TraitError(f"active_label must be in [0, {_MAX_WIRE_LABEL}], got {v}")
        if v == BACKGROUND_ID and self.background:
            raise traitlets.TraitError(f"id {BACKGROUND_ID} is reserved for annotated background; use the background tool")
        return v

    @traitlets.validate("hidden_classes")
    def _valid_hidden_classes(self, proposal):
        try:
            return _check_hidden_classes(proposal["value"], list(self.class_names), self.mode)
        except ValueError as e:
            raise traitlets.TraitError(str(e)) from None

    @traitlets.observe("hidden_classes")
    def _on_hidden_classes(self, change):
        # the active class was just hidden: move to the first shown class (a class the picker
        # tool picks later may still be hidden; it stays active until another is chosen)
        a = int(self.active_label)
        if self.mode == "semantic" and 0 < a <= len(self.class_names) and self.class_names[a - 1] in change["new"]:
            self.active_label = self._first_shown_class()

    def _first_shown_class(self) -> int:
        """Id of the first class not in ``hidden_classes`` (semantic mode)."""
        hidden = set(self.hidden_classes)
        return next(i for i, n in enumerate(self.class_names, 1) if n not in hidden)

    @traitlets.observe("active_label")
    def _on_active_label(self, change):
        if hasattr(self, "_slice_hist"):
            self._update_extent()

    def _hist(self, z: int) -> tuple[np.ndarray, np.ndarray]:
        """(nonzero ids, their pixel counts) on slice ``z``; cached until the slice is edited."""
        h = self._slice_hist[z]
        if h is None:
            # ids <= 65535 (wire limit), so a bincount is a cheap O(n) unique
            bc = np.bincount(self._labels[z].ravel())
            ids = np.flatnonzero(bc)
            ids = ids[ids != 0]
            h = self._slice_hist[z] = (ids, bc[ids])
        return h

    def _ids_in_slice(self, z: int) -> np.ndarray:
        return self._hist(z)[0]

    def label_extent(self, label: int) -> list[int]:
        """z indices of the slices that contain ``label`` (sorted)."""
        return [z for z in range(self._labels.shape[0]) if bool((self._ids_in_slice(z) == label).any())]

    def _update_extent(self):
        a = int(self.active_label)
        if self.mode != "instance":
            self.active_label_extent = ""
            return
        if a == 0:
            self.active_label_extent = "label 0 (unannotated)" if self.background else "label 0 (background)"
            return
        zs = self.label_extent(a)
        if not zs:
            self.active_label_extent = f"label {a}: not present"
            return
        lo, hi = zs[0], zs[-1]
        txt = f"label {a}: z {lo}-{hi} ({len(zs)} slice{'s' if len(zs) != 1 else ''})"
        missing = sorted(set(range(lo, hi + 1)) - set(zs))
        if missing:
            txt += f", missing z {', '.join(map(str, missing))}"
        self.active_label_extent = txt

    def counts(self, z: int | None = None) -> dict:
        """Annotation counts for slice ``z`` or, with ``z=None``, the whole volume.

        Returns
        -------
        dict
            ``n_cells``: number of distinct object ids (excluding 0 and, with
            ``background``, ``BACKGROUND_ID``); ``cell_px``: pixels with such
            an id; ``background_px``: pixels with ``BACKGROUND_ID`` (0 unless
            ``background``); ``annotated_px``: ``cell_px + background_px``
            (all nonzero pixels); ``annotated_fraction``: ``annotated_px`` /
            pixels in the slice or volume (samples mode: in the samples,
            without the padding). In semantic mode "cells" are the
            class ids.
        """
        nz = self._labels.shape[0]
        if z is None:
            zs = range(nz)
        else:
            z = int(z)
            if not 0 <= z < nz:
                raise ValueError(f"z={z} out of range [0, {nz - 1}]")
            zs = [z]
        cell_px = bg_px = 0
        ids = []
        for k in zs:
            i, c = self._hist(k)
            bg = (i == BACKGROUND_ID) if self.background else np.zeros(i.shape, bool)
            bg_px += int(c[bg].sum())
            cell_px += int(c[~bg].sum())
            ids.append(i[~bg])
        n_cells = int(np.unique(np.concatenate(ids)).size) if ids else 0
        if self._regions:  # samples mode: the samples' own pixels, not the padding
            total = sum((self._regions[k][1] - self._regions[k][0]) * (self._regions[k][3] - self._regions[k][2]) for k in zs)
        else:
            total = len(zs) * self._labels.shape[1] * self._labels.shape[2]
        annotated = cell_px + bg_px
        return {
            "n_cells": n_cells,
            "cell_px": cell_px,
            "background_px": bg_px,
            "annotated_px": annotated,
            "annotated_fraction": annotated / total if total else 0.0,
        }

    def _update_counts(self) -> None:
        def fmt(c):
            frac = f"{c['annotated_px']} annotated px ({100 * c['annotated_fraction']:.1f}%)"
            if self.mode != "instance":
                return frac
            bg = f", {c['background_px']} bg px" if self.background else ""
            return f"{c['n_cells']} cell{'s' if c['n_cells'] != 1 else ''}{bg}, {frac}"

        if self._labels.shape[0] == 1:
            self.counts_text = fmt(self.counts(0))
        else:
            self.counts_text = f"z {self.z}: {fmt(self.counts(self.z))} | all z: {fmt(self.counts())}"

    # ------------------------------------------------------- track operations
    @traitlets.observe("track_request")
    def _on_track_request(self, change):
        req = change["new"] or {}
        op = req.get("op")
        tag = (req["stack"], req["epoch"]) if "stack" in req and "epoch" in req else None
        if op in ("merge", "split", "delete", "undo") and self._stale(tag, f"a {op} request"):
            return
        if op == "merge":
            self.merge_ids(int(req["src"]), int(req["dst"]))
        elif op == "split":
            self.split_id(int(req["id"]), int(req["z"]))
        elif op == "delete":
            zr = req.get("z")
            self.delete_id(int(req["id"]), None if zr is None else int(zr), axis=str(req.get("axis") or "Z"))
        elif op == "undo":
            serial = req.get("serial")
            if self._track_undo and (serial is None or int(serial) == self._track_undo[-1][0]):
                self.undo_track_op()
            else:
                self.status = "track undo out of sync; nothing undone"
                self.track_undo_ids = [u[0] for u in self._track_undo]

    def _apply_track_op(self, idx: np.ndarray, new_values: int, what: str) -> None:
        """Write the id ``new_values`` at flat indices ``idx``, record the old values for undo, refresh."""
        flat = self._labels.reshape(-1)
        self._track_serial += 1
        # compact undo entry: int32 indices when they fit, uint16 old values (R4-19)
        if flat.size <= np.iinfo(np.int32).max:
            idx = idx.astype(np.int32, copy=False)
        self._track_undo.append((self._track_serial, idx, flat[idx].copy(), int(new_values), what))
        del self._track_undo[:-_TRACK_UNDO_MAX]
        while len(self._track_undo) > 1 and sum(u[1].nbytes + u[2].nbytes for u in self._track_undo) > _TRACK_UNDO_MAX_BYTES:
            del self._track_undo[0]
        flat[idx] = new_values
        self._after_volume_edit(idx)
        self.status = what

    def _after_volume_edit(self, idx: np.ndarray) -> None:
        plane = self._labels.shape[1] * self._labels.shape[2]
        for z in np.unique(idx // plane):
            self._slice_hist[int(z)] = None
        with self.hold_sync():
            self.track_undo_ids = [u[0] for u in self._track_undo]
            self._send_labels()
        self._update_extent()
        self._update_counts()

    def merge_ids(self, src: int, dst: int) -> bool:
        """Relabel ``src`` as ``dst`` in every slice (link two tracks into one object).

        Parameters
        ----------
        src : int
            Id to replace (e.g. the id of the clicked mask).
        dst : int
            Id it becomes (the active id in the widget).

        Returns
        -------
        bool
            True if voxels changed. Refused (False, reason in ``status``) if
            either id is 0 or the background id (``background=True``), they
            are equal, or ``src`` is absent. If both ids
            occur on a common slice the merge is applied and ``status`` warns,
            since that slice then holds one id on two masks.
        """
        src, dst = int(src), int(dst)
        if self.mode != "instance":
            self.status = "merge: instance mode only"
            return False
        if src == 0 or dst == 0:
            self.status = "merge refused: id 0 is background"
            return False
        if self.background and BACKGROUND_ID in (src, dst):
            self.status = f"merge refused: id {BACKGROUND_ID} is annotated background, not a cell"
            return False
        if src == dst:
            self.status = f"merge refused: clicked label {src} is already the active label"
            return False
        if dst > _MAX_WIRE_LABEL:
            self.status = f"merge refused: id {dst} > {_MAX_WIRE_LABEL}"
            return False
        idx = np.flatnonzero(self._labels.reshape(-1) == src)
        if idx.size == 0:
            self.status = f"merge refused: label {src} not present"
            return False
        if self._regions:
            ext_d = self.label_extent(dst)
            if ext_d and set(ext_d) != set(self.label_extent(src)):
                self.status = f"merge refused: labels {src} and {dst} belong to different samples"
                return False
        both = sorted(set(self.label_extent(src)) & set(self.label_extent(dst)))
        what = f"merged label {src} into {dst} ({len(np.unique(idx // (self._labels.shape[1] * self._labels.shape[2])))} slices)"
        if both:
            what += f"; warning: both on z {', '.join(map(str, both))}"
        self._apply_track_op(idx, dst, what)
        return True

    def split_id(self, label: int, z_from: int) -> int | None:
        """Give the voxels of ``label`` at slices ``>= z_from`` a new id (``max + 1``).

        Parameters
        ----------
        label : int
            Id to split (e.g. the clicked mask's id).
        z_from : int
            First slice of the new object.

        Returns
        -------
        int or None
            The new id, or None if refused (reason in ``status``): ``label`` is
            0 or the background id (``background=True``), or it has no voxels below ``z_from`` or none at/above it (the
            split would only rename the track).
        """
        label, z_from = int(label), int(z_from)
        if self.mode != "instance":
            self.status = "split: instance mode only"
            return None
        if label == 0:
            self.status = "split refused: id 0 is background"
            return None
        if self.background and label == BACKGROUND_ID:
            self.status = f"split refused: id {BACKGROUND_ID} is annotated background, not a cell"
            return None
        zs = self.label_extent(label)
        if not any(z >= z_from for z in zs) or not any(z < z_from for z in zs):
            self.status = f"split refused: label {label} has no slices on both sides of z={z_from}"
            return None
        new = self._next_label()
        tail = self._labels[z_from:].reshape(-1)
        idx = np.flatnonzero(tail == label) + z_from * self._labels.shape[1] * self._labels.shape[2]
        self._apply_track_op(idx, new, f"split label {label} at z={z_from}: z>={z_from} -> label {new}")
        if self.mode == "instance" and (self.auto_increment or int(self.active_label) == new):
            self.active_label = self._next_label()  # the active id must not silently join the new track
        return new

    def delete_id(self, label: int, z: int | None = None, *, axis: str = "Z") -> bool:
        """Remove a whole mask: set ``label`` to 0 on slice ``z`` (``None``: every slice).

        Undoable like merge / split (ctrl+z in the widget, :meth:`undo_track_op`).
        Works for any nonzero id, including ``BACKGROUND_ID``.

        Parameters
        ----------
        label : int
            Id to remove (e.g. the clicked mask's id).
        z : int, optional
            Slice to remove it from; None (default) removes it from all slices.
            With ``axis``, the index of the plane along that axis.
        axis : {"Z", "Y", "X"}
            Normal of the plane ``z`` indexes (default ``"Z"``: a z slice). The
            ortho panels' delete tool sends the clicked panel's normal, so a
            click removes the mask in that plane only.

        Changed (ortho, 2026-12): new keyword ``axis``.

        Returns
        -------
        bool
            True if voxels changed; False (reason in ``status``) if ``label`` is
            0, ``z`` is out of range, or ``label`` is absent there.
        """
        label = int(label)
        if label == 0:
            self.status = "delete refused: id 0 is already unannotated"
            return False
        axis = str(axis).upper()
        if axis not in ("Z", "Y", "X"):
            raise ValueError(f"axis must be 'Z', 'Y' or 'X', got {axis!r}")
        nz = self._labels.shape["ZYX".index(axis)]
        if z is None:
            idx = np.flatnonzero(self._labels.reshape(-1) == label)
            where = "all slices"
        else:
            z = int(z)
            if not 0 <= z < nz:
                self.status = f"delete refused: {axis.lower()}={z} out of range [0, {nz - 1}]"
                return False
            if axis == "Z":
                plane = self._labels.shape[1] * self._labels.shape[2]
                idx = np.flatnonzero(self._labels[z].reshape(-1) == label) + z * plane
            else:  # flat indices of the plane's voxels holding label (plane axes: Z, then X or Y)
                ax = "ZYX".index(axis)
                sel = [slice(None)] * 3
                sel[ax] = z
                a, b = np.nonzero(self._labels[tuple(sel)] == label)
                coords = [a, b]
                coords.insert(ax, np.full(a.shape, z))
                idx = np.ravel_multi_index(tuple(coords), self._labels.shape)
            where = f"{axis.lower()}={z}"
        if idx.size == 0:
            self.status = f"delete refused: label {label} not present on {where}"
            return False
        if z is None:
            n = len(np.unique(idx // (self._labels.shape[1] * self._labels.shape[2])))
            where = f"all slices ({n} slice{'s' if n != 1 else ''})"
        self._apply_track_op(idx, 0, f"deleted label {label} on {where} ({idx.size} px)")
        return True

    def undo_track_op(self) -> bool:
        """Undo the most recent :meth:`merge_ids` / :meth:`split_id` / :meth:`delete_id` (last few kept).

        Restores the voxels the operation changed that still hold the id it
        wrote; voxels edited since (e.g. erased or painted with another id on
        a slice whose browser undo history was dropped on a z change) are left
        alone and counted in ``status``. Returns False if there is nothing to
        undo.
        """
        if not self._track_undo:
            self.status = "no track operation to undo"
            return False
        _, idx, old, written, what = self._track_undo.pop()
        flat = self._labels.reshape(-1)
        keep = flat[idx] == written
        flat[idx[keep]] = old[keep]
        self._after_volume_edit(idx)
        skipped = int(keep.size - keep.sum())
        self.status = f"undone: {what}" + (f" ({skipped} voxels edited since were left as they are)" if skipped else "")
        return True

    # ------------------------------------------------------------------ API
    @property
    def labels(self) -> np.ndarray:
        """Copy of the labels (``uint32``) in (Z)YX order (YX without Z), whatever the input's axis order."""
        return _restore_axes(self._labels.astype(np.uint32), self._spatial_axes)

    def labels_signed(self) -> np.ndarray:
        """Copy of the labels as ``int32`` with ``BACKGROUND_ID`` -> -1 ((Z)YX).

        Signed convention for sparse training: 0 unannotated, -1 annotated
        background, 1.. cells. Without ``background`` there is no background
        id and this is ``labels`` as ``int32``.
        """
        return _restore_axes(self._signed(self._labels), self._spatial_axes)

    def _signed(self, lab: np.ndarray) -> np.ndarray:
        out = lab.astype(np.int32)
        if self.background:
            out[lab == BACKGROUND_ID] = -1
        return out

    def set_labels(self, labels) -> None:
        """Replace all labels ((Z)YX order) and refresh the view.

        Accepts unsigned ids in ``[0, 65535]`` and, with ``background=True``,
        the signed convention of :meth:`labels_signed` (negative values become
        ``BACKGROUND_ID``). Clears the track undo history and the browser's
        per-slice undo history (ctrl+z cannot bring back the replaced labels).
        Browser edits made on the replaced labels that arrive afterwards are
        ignored (status message), not written over the new labels.
        """
        lab = np.asarray(labels)
        lab = lab[np.newaxis] if lab.ndim == 2 else lab
        if lab.shape != self._labels.shape:
            raise ValueError(f"expected labels of shape {self._labels.shape}, got {lab.shape}")
        self._labels = _coerce_label_values(lab, self.background)
        self._clip_padding(self._labels)  # samples mode: the padding never holds labels
        self._slice_hist = [None] * self._labels.shape[0]
        self._track_undo.clear()
        self.track_undo_ids = []
        self._lab_version[self._stack_idx] += 1  # edits painted on the old labels are now stale
        with self.hold_sync():
            self._send_slice()
            self.labels_rev += 1  # reload even if the bytes equal the last labels_to_js
            self.undo_epoch += 1  # the browser's slice snapshots predate the new labels
        if self.mode == "instance":
            self.active_label = self._next_label()
        self._update_extent()
        self._update_counts()

    def annotated_slices(self) -> list[int]:
        """Indices of z-slices containing at least one labelled pixel (cells or annotated background)."""
        return [int(z) for z in np.flatnonzero(self._labels.reshape(self._labels.shape[0], -1).any(axis=1))]

    def save(
        self, out_dir, name: str, slices: str = "annotated", overwrite: bool = False, signed: bool = False,
        stacks: str = "current",
    ) -> list[Path]:
        """Write training pairs ``<name>[_z<k>]_img.tif`` / ``..._masks.tif``.

        Images are the original (unscaled) data as ``(C, Y, X)`` per slice;
        masks are ``uint32`` ``(Y, X)`` (``int32`` with ``signed=True``). This matches Cellpose's
        ``io.load_train_test_data(dir, image_filter="_img", mask_filter="_masks")``.
        Apply any training normalization afterwards (e.g. Cellpose with
        ``normalize={"normalize": False}`` on pre-normalized data).

        Parameters
        ----------
        slices : {"annotated", "all", "current"}
        signed : bool
            Write masks as ``int32`` in the signed convention of
            :meth:`labels_signed`: 0 unannotated, -1 annotated background
            (``BACKGROUND_ID``), 1.. cells. For sparse-training loaders that
            mask out 0; Cellpose's own loader does not interpret -1. Default
            False: ``uint32`` masks with the background id stored as 65535.
        stacks : {"current", "all"}
            With several stacks, ``"all"`` saves every stack as
            ``<name>_<stack name>...``. Stack names that map to the same file
            names raise ``ValueError`` before anything is written.

        Samples mode: each selected sample is written as
        ``<name>_<sample name>_img.tif`` / ``..._masks.tif``, cut to its own
        ``(y_i, x_i)`` (no padding); duplicate sample names raise.

        Warns (and returns ``[]``) when no slice is selected, e.g. nothing is
        annotated yet.

        Both files carry tifffile ``axes`` metadata (``YX`` or ``CYX``) and,
        when :attr:`pixel_sizes` gives Y and X in µm, the Y/X pixel size as
        TIFF resolution tags (pixels per cm), which ``image_io.load_image``
        reads back. Images are written ``photometric="minisblack"``: a 3- or
        4-channel slice stays channels, never an RGB(A) picture. Plain
        ``tifffile.imread`` (what Cellpose uses) returns the same arrays.

        Changed (D18/R8-10, 2026-11): the files had no axes or resolution
        metadata (``load_image`` raised on their 'QYX' axes, and pixel
        sizes were lost), and a 3- or 4-channel slice was left to tifffile's default,
        planar RGB(A) with a DeprecationWarning.
        """
        import tifffile

        if slices not in ("annotated", "all", "current"):
            raise ValueError(f"slices must be one of 'annotated', 'all', 'current', got {slices!r}")
        if stacks not in ("current", "all"):
            raise ValueError(f"stacks must be one of 'current', 'all', got {stacks!r}")
        # (image, labels, current z, pixel sizes, file stem) per stack; parked stacks are
        # read in place, so saving never switches the shown stack
        jobs = [(self._image, self._labels, int(self.z), self._ps, name)]
        if stacks == "all" and len(self._parked) > 1:
            jobs = []
            for k, p in enumerate(self._parked):
                image, labels, zc, ps = (
                    (self._image, self._labels, int(self.z), self._ps) if k == self._stack_idx
                    else (p["image"], p["labels"], p["z"], p["ps"])
                )
                tag = re.sub(r"[^\w.-]+", "_", (self.stack_names[k] if k < len(self.stack_names) else f"stack{k}")).strip("_")
                jobs.append((image, labels, zc, ps, f"{name}_{tag or k}"))

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        targets = []
        for image, labels, zc, ps, stem0 in jobs:
            nz = labels.shape[0]
            if slices == "annotated":
                zs = [int(z) for z in np.flatnonzero(labels.reshape(nz, -1).any(axis=1))]
            else:
                zs = list(range(nz)) if slices == "all" else [zc]
            for z in zs:
                reg = self._regions[z] if self._regions else None
                if reg is not None:  # samples mode: <name>_<sample name>, cut to the sample
                    tag = re.sub(r"[^\w.-]+", "_", self.sample_names[z]).strip("_") or f"s{z:03d}"
                    stem = f"{stem0}_{tag}"
                else:
                    stem = stem0 if nz == 1 else f"{stem0}_z{z:03d}"
                targets.append((image, labels, z, ps, reg, out / f"{stem}_img.tif", out / f"{stem}_masks.tif"))
        # check everything first so a refused save writes nothing
        paths = [p for *_, pi, pm in targets for p in (pi, pm)]
        dup = sorted(str(p) for p, n in Counter(paths).items() if n > 1)
        if dup:
            what = "samples" if self._regions else "stacks"
            raise ValueError(f"several {what} would write {dup}: give the {what} distinct {what[:-1]}_names")
        if not overwrite:
            clash = [str(p) for p in paths if p.exists()]
            if clash:
                raise FileExistsError(f"{clash} exist (pass overwrite=True)")
        if not targets:
            warnings.warn(f"save: no {slices} slices to write; nothing written", UserWarning, stacklevel=2)
            return []
        written = []
        for image, labels, z, ps, reg, pi, pm in targets:
            img, lab = image[:, z], labels[z]
            if reg is not None:
                img, lab = img[:, reg[0]:reg[1], reg[2]:reg[3]], lab[reg[0]:reg[1], reg[2]:reg[3]]
            # axes (tifffile's shaped metadata) and the Y/X calibration (resolution tags in
            # pixels per cm), so image_io.load_image reads the pair back; Cellpose ignores both
            cal = {}
            if ps["unit"] == UM and ps["Y"] and ps["X"]:
                cal = dict(resolution=(1e4 / ps["X"], 1e4 / ps["Y"]), resolutionunit="CENTIMETER")
            one = img.shape[0] == 1
            # minisblack: 3 or 4 channels are channels, not an RGB(A) picture
            tifffile.imwrite(pi, img[0] if one else img, compression="zlib", photometric="minisblack",
                             metadata={"axes": "YX" if one else "CYX"}, **cal)
            tifffile.imwrite(pm, self._signed(lab) if signed else lab.astype(np.uint32),
                             compression="zlib", metadata={"axes": "YX"}, **cal)
            written += [pi, pm]
        return written
