# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "anywidget",
#     "matplotlib",
#     "numpy",
#     "traitlets",
# ]
# ///
"""Interactive ortho-slab and point-annotator AnyWidget classes.

Internal module backing :mod:`eigenp_utils.tnia_plotting_anywidgets`.
"""

import base64
import io
import logging
import pathlib
import warnings

import anywidget
import matplotlib
import matplotlib.colors as mcolors
import numpy as np
import traitlets

_log = logging.getLogger("eigenp_utils.tnia_plotting_anywidgets")
_ASSET_DIR = pathlib.Path(__file__).resolve().parent

try:
    from . import _ortho_render as _or
except ImportError:  # standalone PEP 723 run: load sibling module
    import importlib.util as _ilu
    import sys as _sys
    _sib_name = '_eigenp_ortho_render'
    if _sib_name in _sys.modules:
        _or = _sys.modules[_sib_name]
    else:
        _spec = _ilu.spec_from_file_location(
            _sib_name, pathlib.Path(__file__).resolve().with_name('_ortho_render.py'))
        _or = _ilu.module_from_spec(_spec)
        _sys.modules[_sib_name] = _or
        _spec.loader.exec_module(_or)

UM = _or.UM
_UncalibratedXYPixelSizes = _or._UncalibratedXYPixelSizes
_auto_figsize = _or._auto_figsize
_channel_specs = _or._channel_specs
_check_blending = _or._check_blending
_check_projection = _or._check_projection
_close_pyplot_figures = _or._close_pyplot_figures
_conv_color_hex = _or._conv_color_hex
_draw_slab_crosshairs = _or._draw_slab_crosshairs
_export_figure = _or._export_figure
_gui_channel_color = _or._gui_channel_color
_join_docs = _or._join_docs
_new_figure = _or._new_figure
_ortho_extents = _or._ortho_extents
_ortho_input = _or._ortho_input
_pad_list = _or._pad_list
_PanelRotation = _or._PanelRotation
_parse_rotate_view = _or._parse_rotate_view
_parse_zyx_tuple_or_dict = _or._parse_zyx_tuple_or_dict
_pyplot_fignums = _or._pyplot_fignums
_resolve_channels = _or._resolve_channels
_scale_bar_fontsize = _or._scale_bar_fontsize
_unique_path = _or._unique_path
_viewer_pixel_sizes = _or._viewer_pixel_sizes
channel_spec = _or.channel_spec
compute_histogram = _or.compute_histogram
default_display_range = _or.default_display_range
format_length = _or.format_length
infer_histogram_range = _or.infer_histogram_range
per_channel = _or.per_channel
resolve_blending = _or.resolve_blending
show_zyx_max_slabs = _or.show_zyx_max_slabs

class TNIAWidgetBase(anywidget.AnyWidget):
    _esm = _ASSET_DIR.joinpath("tnia_plotting_anywidgets.js").read_text(encoding="utf-8")
    _css = _ASSET_DIR.joinpath("tnia_plotting_anywidgets.css").read_text(encoding="utf-8")

    # Data traits
    image_data = traitlets.Unicode().tag(sync=True)
    # Monotonic render acknowledgement echoed back to the browser after every
    # interactive render request (even deduplicated or failed ones), enabling
    # latest-wins in-flight gating without deadlocks.
    render_seq = traitlets.Int(0).tag(sync=True)

    # Slabs: inclusive voxel index range [start, end] per axis is the single
    # source of truth (retired legacy x_s..z_t traits in 2026-12).
    x_start = traitlets.Int(0).tag(sync=True)
    x_end = traitlets.Int(1).tag(sync=True)
    y_start = traitlets.Int(0).tag(sync=True)
    y_end = traitlets.Int(1).tag(sync=True)
    z_start = traitlets.Int(0).tag(sync=True)
    z_end = traitlets.Int(1).tag(sync=True)

    sx = traitlets.Float(1.0).tag(sync=True)
    sy = traitlets.Float(1.0).tag(sync=True)
    sz = traitlets.Float(1.0).tag(sync=True)

    # Last index of each axis (the range-slider tracks); set once in __init__.
    x_max_pos = traitlets.Int(100).tag(sync=True)
    y_max_pos = traitlets.Int(100).tag(sync=True)
    z_max_pos = traitlets.Int(100).tag(sync=True)

    # How the range boxes show an index i: ``(i + offset) * scale`` followed
    # by ``unit``, per axis ('x', 'y', 'z'), with integer steps when not
    # calibrated (R3-08). Set by the subclasses (`_set_range_display`).
    range_display = traitlets.Dict().tag(sync=True)

    # Resolution of the on-screen PNG in dots per inch, independent of
    # rcParams['figure.dpi'] (D14); exports keep their own 300 dpi.
    display_dpi = traitlets.Float(100.0)

    @traitlets.validate('display_dpi')
    def _validate_display_dpi(self, proposal):
        dpi = float(proposal['value'])
        if not np.isfinite(dpi) or dpi <= 0:
            raise traitlets.TraitError(
                f"display_dpi must be a positive finite number, got {proposal['value']!r}")
        return dpi

    # Channels
    channel_names = traitlets.List(traitlets.Unicode()).tag(sync=True)
    channel_dtypes = traitlets.List(traitlets.Unicode()).tag(sync=True)
    channel_colors = traitlets.List(traitlets.Unicode()).tag(sync=True)

    # Channel Parameters
    vmin_list = traitlets.List(traitlets.Any()).tag(sync=True)
    vmax_list = traitlets.List(traitlets.Any()).tag(sync=True)
    # The value a cleared ("") vmin / vmax box stands for, per channel
    # (R3-04): the box placeholder, and the slider / tone-curve position.
    vmin_auto = traitlets.List(traitlets.Float()).tag(sync=True)
    vmax_auto = traitlets.List(traitlets.Float()).tag(sync=True)
    # Controls that act on each channel: 'all', or 'opacity' where vmin /
    # vmax / gamma do nothing (categorical scatter points; R3-09).
    channel_controls = traitlets.List(traitlets.Unicode()).tag(sync=True)
    gamma_list = traitlets.List(traitlets.Float()).tag(sync=True)
    opacity_list = traitlets.List(traitlets.Float()).tag(sync=True)
    histograms_data = traitlets.List(traitlets.Dict()).tag(sync=True)

    # Compositing mode (synced dropdown in the GUI; aliases normalized).
    blending = traitlets.Unicode("additive").tag(sync=True)

    @traitlets.validate('blending')
    def _validate_blending(self, proposal):
        try:
            mode = _check_blending(proposal['value'])
        except ValueError as e:
            raise traitlets.TraitError(str(e)) from None
        if mode is None:
            raise traitlets.TraitError("blending cannot be None once the widget is constructed")
        return mode

    # UI Toggles
    show_crosshair = traitlets.Bool(True).tag(sync=True)
    scale_bar_show = traitlets.Bool(True).tag(sync=True)
    scale_bar_fontsize_pt = traitlets.Any(None).tag(sync=True)  # None/'' auto, 0 hides the label only
    # 'C' pressed while the pointer is over a panel (no modifier, not typing
    # in a box) moves the other slabs to the voxel under the pointer.
    sync_on_hover = traitlets.Bool(True).tag(sync=True)

    warning_msg = traitlets.Unicode("").tag(sync=True)
    # Outcome of the last export ('saved <absolute path>' or 'error: ...'),
    # shown in the widget's status line (D15).
    status_msg = traitlets.Unicode("").tag(sync=True)

    # Communication
    hover_coords = traitlets.Dict().tag(sync=True)  # {'plane': 'xy', 'x': 0.5, 'y': 0.5, 't': 123}
    axis_bounds = traitlets.Dict().tag(sync=True)   # Bounding boxes of axes in figure coords

    # Save UI
    save_filename = traitlets.Unicode("filepath_save.svg").tag(sync=True)
    save_trigger = traitlets.Int(0).tag(sync=True)

    # Copy PNG UI: JS bumps the trigger, Python answers with a base64 PNG of
    # the figure (panels + channel labels + scale bar, no GUI controls).
    copy_png_trigger = traitlets.Int(0).tag(sync=True)
    copy_png_data = traitlets.Unicode("").tag(sync=True)

    # Copy Params UI
    copy_params_trigger = traitlets.Int(0).tag(sync=True)
    copy_params_string = traitlets.Unicode("").tag(sync=True)

    def __init__(self, X, Y, Z, show_crosshair=True, sync_on_hover=True, scale_bar_show=True, scale_bar_fontsize_pt=None, **kwargs):
        super().__init__(**kwargs)
        self.show_crosshair = show_crosshair
        self.scale_bar_show = bool(scale_bar_show)
        self.scale_bar_fontsize_pt = _scale_bar_fontsize(scale_bar_fontsize_pt)
        self.sync_on_hover = sync_on_hover
        self.dims = (Z, Y, X)  # (Z, Y, X) convention from numpy shape
        # Last index per axis (the slab handlers clamp to the volume)
        self.x_max_pos = max(0, X - 1)
        self.y_max_pos = max(0, Y - 1)
        self.z_max_pos = max(0, Z - 1)

    def _set_range_display(self, offsets=(0.0, 0.0, 0.0)):
        """
        Fill ``range_display``: per axis, the range boxes show index i as
        ``(i + offset) * scale`` in ``unit`` (R3-08).

        Calibrated axes show physical positions in µm, or in nm / mm chosen by
        the magnitude of the axis (`_conventions.format_length`; an unknown
        unit is shown as given); uncalibrated ones show the index (plus the
        data offset of the scatter viewer) in 'px'. ``offsets`` is (z, y, x).
        """
        calibrated = bool(getattr(self, '_pixel_sizes_given', False))
        unit_in = getattr(self, '_length_unit', None)
        out = {}
        for axis, off, step in zip('zyx', offsets, (self.sz, self.sy, self.sx)):
            off = float(off)
            if not calibrated:
                out[axis] = {'offset': off, 'scale': 1.0, 'unit': 'px', 'calibrated': False}
                continue
            scale, unit = float(step), UM
            if unit_in is None:
                n = getattr(self, f'{axis}_max_pos')
                far = max(abs(off), abs(off + n)) * float(step)
                if far > 0 and np.isfinite(far):
                    value, unit = format_length(far)
                    scale = float(step) * (value / far)
            else:
                unit = str(unit_in)
            out[axis] = {'offset': off, 'scale': scale, 'unit': unit, 'calibrated': True}
        self.range_display = out

    def _on_blending_changed(self, change):
        """Hook for subclasses to refresh default palettes/theme on live blending change."""

    def _init_observers(self):
        # Clamp out-of-bounds slab writes before rendering.
        self.observe(self._on_start_end_changed, names=['x_start', 'x_end', 'y_start', 'y_end', 'z_start', 'z_end'])
        # Update default palettes/theme before _render_wrapper fires on blending changes.
        self.observe(self._on_blending_changed, names=['blending'])

        self.observe(
            self._render_wrapper,
            names=[
                'x_start', 'x_end', 'y_start', 'y_end', 'z_start', 'z_end',
                'vmin_list', 'vmax_list', 'gamma_list', 'opacity_list', 'blending',
                'show_crosshair', 'scale_bar_show', 'scale_bar_fontsize_pt', 'display_dpi',
            ],
        )

        self.observe(self._handle_hover_sync, names=['hover_coords'])
        self.observe(self._save_svg, names='save_trigger')
        self.observe(self._copy_png, names='copy_png_trigger')
        self.observe(self._copy_params, names='copy_params_trigger')

        # Traits that change the first frame (display_dpi) are set before it
        # is rendered, not by a second render in _apply_trait_kwargs.
        for k, v in getattr(self, '_early_trait_kwargs', {}).items():
            setattr(self, k, v)

        # Initial render
        self._render_wrapper(None)

    # Slabs (D10). The inclusive index range [start, end] of each axis is the
    # sole state that is drawn, exported, and used for selection.
    _AXIS_INDEX = {'x': 2, 'y': 1, 'z': 0}

    def _axis_size(self, axis):
        return self.dims[self._AXIS_INDEX[axis]]

    def _slab_center(self, axis):
        """Integer centre index of an axis's inclusive ``[start, end]`` slab."""
        return (getattr(self, f'{axis}_start') + getattr(self, f'{axis}_end')) // 2

    def _set_slab_traits(self, axis, start, end, keep_width=False):
        """Write one axis's inclusive ``[start, end]`` slab clamped to the volume.

        The requested width ``end - start`` (before clamping) is remembered as
        the slab's nominal width, which hover moves keep (``keep_width``), so a
        slab narrowed at a border widens again when it moves back.
        """
        if not keep_width:
            if not hasattr(self, '_slab_width'):
                self._slab_width = {}
            self._slab_width[axis] = max(0, int(end) - int(start))
        n = self._axis_size(axis)
        start = max(0, min(n - 1, int(start)))
        end = max(start, min(n - 1, int(end)))
        was = getattr(self, '_clamping_slab', False)
        self._clamping_slab = True
        try:
            with self.hold_trait_notifications():
                setattr(self, f'{axis}_start', start)
                setattr(self, f'{axis}_end', end)
        finally:
            self._clamping_slab = was

    def _init_slab(self, axis, centre, half):
        """Place a slab from a centre and half-thickness in index units (floats).

        ``centre`` is clamped into the volume first. When ``centre -/+ half``
        are whole indices (half-voxel values, as copy-kwargs emits for even
        widths) they are the inclusive range exactly; otherwise the centre and
        half-thickness are rounded and ``[s - t, s + t]`` is clipped.
        """
        n = self._axis_size(axis)
        c = min(max(float(centre), 0.0), n - 1.0)
        h = max(0.0, float(half))
        lo, hi = c - h, c + h
        if abs(lo - round(lo)) < 1e-6 and abs(hi - round(hi)) < 1e-6:
            start, end = int(round(lo)), int(round(hi))
        else:
            s, t = int(round(c)), int(round(h))
            start, end = s - t, s + t
        self._set_slab_traits(axis, start, end)

    def _translate_slab(self, axis, centre):
        """Centre the slab on index ``centre``, keeping its nominal width."""
        widths = getattr(self, '_slab_width', {})
        width = widths.get(axis, getattr(self, f'{axis}_end') - getattr(self, f'{axis}_start'))
        start = int(centre) - width // 2
        self._set_slab_traits(axis, start, start + width, keep_width=True)

    def _on_start_end_changed(self, change):
        if getattr(self, '_clamping_slab', False):
            return
        axis = change.name[0]
        raw_start = int(getattr(self, f'{axis}_start'))
        raw_end = int(getattr(self, f'{axis}_end'))
        n = self._axis_size(axis)
        clamped_start = max(0, min(n - 1, raw_start))
        clamped_end = max(clamped_start, min(n - 1, raw_end))
        if not hasattr(self, '_slab_width'):
            self._slab_width = {}
        self._slab_width[axis] = max(0, raw_end - raw_start)
        if clamped_start != raw_start or clamped_end != raw_end:
            self._set_slab_traits(axis, clamped_start, clamped_end, keep_width=True)

    def _render_wrapper(self, change):
        if getattr(self, '_clamping_slab', False):
            return

        interactive = change is not None
        try:
            # Traits set in one message (e.g. a slider drag sets x_start and
            # x_end; hover sync moves two axes) notify one at a time after all
            # values are applied, so subsequent notifications skip redundant work.
            state = self._render_state()
            if interactive and getattr(change, 'name', None) in self._RENDER_STATE_TRAITS:
                if state == getattr(self, '_last_render_state', None):
                    return

            open_before = _pyplot_fignums()
            fig = None
            try:
                fig = self._render()
                if fig:
                    new_bounds = None
                    if hasattr(fig, 'axXY') and hasattr(fig, 'axZY') and hasattr(fig, 'axXZ'):
                        def get_axis_info(ax):
                            xlim = ax.get_xlim()
                            ylim = ax.get_ylim()
                            p_top_left = fig.transFigure.inverted().transform(ax.transData.transform((xlim[0], ylim[1])))
                            p_bot_right = fig.transFigure.inverted().transform(ax.transData.transform((xlim[1], ylim[0])))
                            x0 = float(p_top_left[0])
                            x1 = float(p_bot_right[0])
                            y1_mpl = float(p_top_left[1])
                            y0_mpl = float(p_bot_right[1])
                            # Map Matplotlib figure coordinates (bottom-left) to JS top-left origin
                            y0_js = float(1.0 - y1_mpl)
                            y1_js = float(1.0 - y0_mpl)
                            return {
                                'x0': x0,
                                'x1': x1,
                                'y0': y0_mpl,
                                'y1': y1_mpl,
                                'y0_js': y0_js,
                                'y1_js': y1_js,
                                'bbox': [x0, y0_js, x1 - x0, y1_js - y0_js],
                                'bbox_mpl': [x0, y0_mpl, x1 - x0, y1_mpl - y0_mpl],
                                'xlim': [float(xlim[0]), float(xlim[1])],
                                'ylim': [float(ylim[0]), float(ylim[1])],
                            }

                        new_bounds = {
                            'xy': get_axis_info(fig.axXY),
                            'zy': get_axis_info(fig.axZY),
                            'xz': get_axis_info(fig.axXZ),
                        }

                    buf = io.BytesIO()
                    # The PNG must show the whole figure frame that axis_bounds were
                    # computed in, whatever the user's savefig rcParams (e.g. 'tight').
                    # Fast zlib compression (compress_level=1) keeps interactive frames
                    # snappy; 300 dpi exports keep default compression.
                    dpi = float(self.display_dpi)
                    with matplotlib.rc_context({'savefig.bbox': 'standard'}):
                        fig.savefig(buf, format='png', dpi=dpi, pil_kwargs={'compress_level': 1})
                    # Size of the displayed PNG, for distances in screen pixels
                    self._png_px = tuple(float(v) for v in fig.get_size_inches() * dpi)
                    encoded = base64.b64encode(buf.getvalue()).decode('utf-8')
                    with self.hold_trait_notifications():
                        if new_bounds is not None:
                            self.axis_bounds = new_bounds
                        self.image_data = encoded
                # Recorded only after a successful render, so a state whose render
                # failed is retried by the next notification.
                self._last_render_state = state
            except Exception as e:
                # A pyplot figure opened by a render that failed half-way (e.g. by a
                # user projector) was never returned.
                _close_pyplot_figures(_pyplot_fignums() - open_before)
                if not interactive:
                    raise  # building the widget: report to the caller
                # From an interactive change keep the last frame and report why.
                self.warning_msg = f"⚠️ Render failed: {type(e).__name__}: {e}"
        finally:
            if interactive:
                # Always acknowledge interactive notifications (including
                # deduplicated or errored renders) so JS backpressure never stalls.
                self.render_seq += 1

    # Traits whose values fully describe what the slab/channel observers render.
    _RENDER_STATE_TRAITS = (
        'x_start', 'x_end', 'y_start', 'y_end', 'z_start', 'z_end',
        'vmin_list', 'vmax_list', 'gamma_list', 'opacity_list', 'blending',
        'show_crosshair', 'scale_bar_show', 'scale_bar_fontsize_pt', 'display_dpi',
    )

    def _render_state(self):
        return tuple(repr(getattr(self, name)) for name in self._RENDER_STATE_TRAITS)

    def _warn_inverted_ranges(self, channels):
        """Tell the GUI that these channels' vmin > vmax is drawn with vmax = vmin + 1."""
        if not channels:
            return
        which = (f"channel {channels[0]}" if len(channels) == 1
                 else "channels " + ", ".join(str(c) for c in channels))
        msg = f"⚠️ vmin > vmax for {which}: using vmax = vmin + 1"
        self.warning_msg = f"{self.warning_msg}  {msg}" if self.warning_msg else msg

    def _fraction_to_panel_coords(self, plane, frac_x, frac_y):
        """Map top-left figure fractions on ``plane`` to ``(phys_x, phys_y, idx, info)``.

        Returns ``None`` if bounds are missing or the pointer lies outside the panel.
        """
        info = self.axis_bounds.get(plane)
        if not info or not isinstance(info, dict):
            return None
        x0, x1 = info.get('x0'), info.get('x1')
        y0_js, y1_js = info.get('y0_js'), info.get('y1_js')
        if x0 is None or x1 is None or y0_js is None or y1_js is None:
            return None
        if not (x0 <= frac_x <= x1 and y0_js <= frac_y <= y1_js):
            return None
        xlim, ylim = info.get('xlim'), info.get('ylim')
        if not xlim or not ylim:
            return None
        u = (frac_x - x0) / (x1 - x0) if (x1 - x0) > 0 else 0.0
        v = (frac_y - y0_js) / (y1_js - y0_js) if (y1_js - y0_js) > 0 else 0.0
        phys_x = xlim[0] + u * (xlim[1] - xlim[0])
        phys_y = ylim[1] + v * (ylim[0] - ylim[1])
        idx = self._phys_to_index(plane, phys_x, phys_y)
        if idx is None:
            return None
        return phys_x, phys_y, idx, info

    def _handle_hover_sync(self, change):
        if not self.sync_on_hover:
            return
        coords = change.new if hasattr(change, 'new') else change.get('new', {})
        if not coords:
            return
        mapped = self._fraction_to_panel_coords(coords.get('plane'), coords.get('x'), coords.get('y'))
        if mapped is None:
            return
        _, _, idx, _ = mapped
        with self.hold_trait_notifications():
            # Move each slab under the cursor, keeping its width (D10)
            for axis, i in idx.items():
                self._translate_slab(axis, max(0, min(self._axis_size(axis) - 1, i)))

    def _panel_geometry(self, plane):
        """
        ``_PanelRotation`` of a displayed panel; the same object maps the
        image, the crosshairs and click/hover positions.
        """
        Z, Y, X = self.dims
        rot_z, rot_y, rot_x = _parse_rotate_view(getattr(self, 'rotate_view', None))
        if plane == 'xy':
            return _PanelRotation((Y, X), rot_z, self.sy, self.sx)
        if plane == 'zy':
            return _PanelRotation((Y, Z), rot_x, self.sy, self.sz)
        if plane == 'xz':
            return _PanelRotation((Z, X), rot_y, self.sz, self.sx)
        return None

    def _phys_to_index(self, plane, phys_x, phys_y):
        """
        Displayed physical position on a panel -> voxel indices, e.g.
        ``{'x': 3, 'y': 7}`` for the XY panel. Voxel i spans
        ``[i * s, (i + 1) * s)`` before rotation.
        """
        g = self._panel_geometry(plane)
        if g is None:
            return None
        u, v = g.inverse(phys_x, phys_y)
        if plane == 'xy':
            return {'x': int(np.floor(u / self.sx)), 'y': int(np.floor(v / self.sy))}
        if plane == 'zy':
            return {'z': int(np.floor(u / self.sz)), 'y': int(np.floor(v / self.sy))}
        return {'x': int(np.floor(u / self.sx)), 'z': int(np.floor(v / self.sz))}

    def _render(self):
        raise NotImplementedError

    def _check_trait_kwargs(self, kwargs):
        """Reject keyword arguments that are neither parameters nor traits (D12: no silent typos)."""
        traits = set(type(self).class_trait_names())
        unknown = [k for k in kwargs if k not in traits]
        if unknown:
            raise TypeError(f"{type(self).__name__}() got unexpected keyword argument(s): "
                            + ", ".join(repr(k) for k in unknown))
        # Applied before the first render (see _init_observers)
        self._early_trait_kwargs = {k: kwargs.pop(k) for k in self._EARLY_TRAITS if k in kwargs}

    _EARLY_TRAITS = ('display_dpi',)

    def _apply_trait_kwargs(self, kwargs):
        """Set traits passed as keyword arguments (after the widget is built, so observers see them)."""
        if kwargs:
            with self.hold_trait_notifications():
                for k, v in kwargs.items():
                    setattr(self, k, v)

    def _slab_origin(self):
        """Data coordinate (z, y, x) of widget index 0 (copy-kwargs positions are measured from 0)."""
        return (0, 0, 0)

    def _save_svg(self, change):
        """The figure to ``save_filename`` (see `_export_figure`); outcome in ``status_msg``."""
        _export_figure(self, self._render, self.save_filename)

    def _png_bytes(self, dpi=300):
        """The figure as PNG bytes, cropped like the SVG export (bbox 'tight')."""
        fig = self._render()
        if not fig:
            return None
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
        return buf.getvalue()

    def _copy_png(self, change):
        # Clear first so an identical image still fires a change event in JS.
        self.copy_png_data = ""
        try:
            data = self._png_bytes()
        except Exception as e:
            warnings.warn(f"Error rendering PNG: {e}", UserWarning, stacklevel=2)
            data = None
        self.copy_png_data = base64.b64encode(data).decode('utf-8') if data else "error"

    def _copy_params(self, change):
        s = "\n".join(self._copy_params_lines())
        # Clear first so an unchanged view still fires a change event in JS
        # (which copies on change), and assign the final string only once.
        self.copy_params_string = ""
        self.copy_params_string = s

    def _copy_params_lines(self):
        """The current view as keyword-argument lines (one ``key=value,`` each)."""
        s = []

        # Physical centre and half-thickness of the drawn [start, end] slabs
        # (half-voxel values for even widths, so the paste rebuilds the same
        # slabs; D10). The scatter viewer's index 0 is its data minimum.
        oz, oy, ox = self._slab_origin()
        pos, half = [], []
        for axis, o, step in (('z', oz, self.sz), ('y', oy, self.sy), ('x', ox, self.sx)):
            a, b = getattr(self, f'{axis}_start'), getattr(self, f'{axis}_end')
            pos.append(float(((a + b) / 2.0 + o) * step))
            half.append(float((b - a) / 2.0 * step))
        s.append(f"slabs_position=({pos[0]}, {pos[1]}, {pos[2]}),")
        s.append(f"slabs_thickness=({half[0]}, {half[1]}, {half[2]}),")

        if hasattr(self, 'num_channels'):
            n = self.num_channels
        else:
            n = getattr(self, 'C', 1)

        vmin = [None if v == "" else float(v) for v in self.vmin_list][:n]
        vmax = [None if v == "" else float(v) for v in self.vmax_list][:n]
        gamma = [float(g) for g in self.gamma_list][:n]
        opacity = [float(o) for o in self.opacity_list][:n]

        s.append(f"vmin={vmin},")
        s.append(f"vmax={vmax},")
        s.append(f"gamma={gamma},")
        s.append(f"opacity={opacity},")

        if hasattr(self, 'rotate_view') and self.rotate_view is not None:
            s.append(f"rotate_view={self.rotate_view},")
        if not self.scale_bar_show:
            s.append("scale_bar_show=False,")
        if _scale_bar_fontsize(self.scale_bar_fontsize_pt) is not None:
            s.append(f"scale_bar_fontsize_pt={_scale_bar_fontsize(self.scale_bar_fontsize_pt)},")
        # Emit non-default rendering options so a paste reproduces the view.
        if self.blending != 'additive':
            s.append(f"blending={self.blending!r},")
        proj = getattr(self, 'projection', None)
        if proj is not None and proj != 'mip':
            s.append(f"projection={proj!r},")
            if proj == 'attenuated_mip':
                s.append(f"attenuation={self.attenuation},")

        return s

class TNIASliceWidget(TNIAWidgetBase):
    """
    Interactive ortho-slab viewer of a 3D image (or a list of channels).

    Interactive rendering controls (synced traits, exposed in the GUI):

    - ``blending``: how channels are composited — 'additive' (default for
      plain colours and dark-start colormaps), 'maximum', 'screen', or
      'minimum' (auto-selected when every colormap starts at white; switches
      default channel palette and panel theme to white).
    - ``projection``: how each slab is projected — 'mip' (default),
      'attenuated_mip', 'average', or 'minip'.
    - ``attenuation``: per-voxel ray attenuation for 'attenuated_mip'
      (napari default 0.05; must be finite and >= 0).
    - ``bit_depth``: range of the channel histograms (None / 'auto', int,
      'dtype', 'data', or per-channel list). See `infer_histogram_range`.

    Display defaults follow the package conventions (`_conventions`): per
    channel, vmin / vmax default to the channel's default display range on
    its whole volume (0, or the data minimum if negative; the robust 99.99th
    percentile), and a cleared GUI box restores that cached value. Pixel
    sizes are converted to µm; without X/Y sizes the scale bar reads 'px'.

    Changed (2026-12): ``blending=None`` defaults to 'additive' for dark-start
    colormaps as well as plain colours; ``blending``, ``projection``, and
    ``attenuation`` are now synced GUI controls; legacy ``x_s``..``z_t`` traits
    and the deprecated ``colors=`` kwarg are removed; ``render_seq`` is echoed
    after every interactive render for latest-wins JS slider backpressure.
    """

    projection = traitlets.Unicode("mip").tag(sync=True)
    attenuation = traitlets.Float(0.05).tag(sync=True)

    @traitlets.validate('projection')
    def _validate_projection(self, proposal):
        try:
            return _check_projection(proposal['value'])
        except ValueError as e:
            raise traitlets.TraitError(str(e)) from None

    @traitlets.validate('attenuation')
    def _validate_attenuation(self, proposal):
        val = float(proposal['value'])
        if not np.isfinite(val) or val < 0:
            raise traitlets.TraitError(f"attenuation must be a finite number >= 0, got {proposal['value']!r}")
        return val

    _RENDER_STATE_TRAITS = TNIAWidgetBase._RENDER_STATE_TRAITS + ('projection', 'attenuation')

    def __init__(
        self,
        im,
        pixel_sizes=None,
        figsize=None,
        colormap=None,
        vmin=None,
        vmax=None,
        gamma=1,
        show_crosshair=True,
        sync_on_hover=True,
        scale_bar_show=True,
        scale_bar_fontsize_pt=None,
        slabs_position=None,
        slabs_thickness=None,
        opacity=None,
        rotate_view=None,
        channel_labels=None,
        channel_label_fontsize_pt=None,
        blending=None,
        projection=None,
        attenuation=0.05,
        bit_depth=None,
        channel_axis=None,
        **kwargs,
    ):
        self._check_trait_kwargs(kwargs)
        # DataArrays, tuples, channel_axis and 2D images, as in every viewer (D12)
        im, colormap, channel_labels, pixel_sizes = _ortho_input(
            im, colormap, channel_labels, pixel_sizes, channel_axis)

        resolved_projection = _check_projection(projection, attenuation)
        self.rotate_view = rotate_view
        self.channel_labels_input = channel_labels
        self.channel_label_fontsize_pt = channel_label_fontsize_pt
        self._colormap_input = colormap

        # Handle 2D images gracefully by adding a Z dimension of 1
        if isinstance(im, list):
            if im[0].ndim == 2:
                im = [img[np.newaxis, ...] for img in im]
        elif im.ndim == 2:
            im = im[np.newaxis, ...]

        # Pixel sizes in µm (D01); X/Y unknown -> drawn as 1 with a 'px' scale bar
        (pz, py, px), self._pixel_sizes_given, self._length_unit = _viewer_pixel_sizes(pixel_sizes)
        z_t, y_t, x_t = _parse_zyx_tuple_or_dict(slabs_thickness, default_val=None)
        z_s, y_s, x_s = _parse_zyx_tuple_or_dict(slabs_position, default_val=None)

        im_shape = (im[0].shape if isinstance(im, list) else im.shape)
        Z, Y, X = im_shape

        super().__init__(
            X, Y, Z,
            show_crosshair=show_crosshair,
            sync_on_hover=sync_on_hover,
            scale_bar_show=scale_bar_show,
            scale_bar_fontsize_pt=scale_bar_fontsize_pt,
        )

        # Override base trait defaults with physical scaling
        self.sx = px
        self.sy = py
        self.sz = pz
        self.X_arr_phys = X * px
        self.Y_arr_phys = Y * py
        self.Z_arr_phys = Z * pz

        self.im_orig = im

        if figsize is None:
            cols, rows = _ortho_extents(X * px, Y * py, Z * pz, rotate_view)
            figsize = _auto_figsize(cols, rows, True, box=(8.0, 8.0), label_fontsize_pt=channel_label_fontsize_pt)
        self.figsize = figsize
        self.colormap = colormap
        self.colors_orig = colormap

        # Initialize channel info and resolve initial blending + colours
        if isinstance(im, list):
            self.num_channels = len(im)
            self.channel_names = (
                _pad_list(channel_labels, self.num_channels, "Channel")
                if channel_labels is not None
                else [f"Channel {i}" for i in range(self.num_channels)]
            )
            self.channel_dtypes = [img.dtype.name for img in im]
            self.colors_resolved, blending_eff = _resolve_channels(colormap, self.num_channels, blending)
        else:
            self.num_channels = 1
            self.channel_names = (
                _pad_list(channel_labels, 1, "Channel") if channel_labels is not None else ["Channel 0"]
            )
            self.channel_dtypes = [im.dtype.name]
            specs = self._resolve_single_channel_specs(colormap, blending)
            self.colors_resolved = specs
            blending_eff = resolve_blending(specs, blending, stacklevel=3)
            if blending is None and blending_eff == 'minimum' and colormap is None:
                self.colors_resolved = _channel_specs(None, 1, blending_eff)

        self.blending = blending_eff
        self.projection = resolved_projection
        self.attenuation = float(attenuation)
        self.channel_colors = [_gui_channel_color(c, self.blending) for c in self.colors_resolved]

        # Default display range per channel (D02): computed once on the whole volume
        channels = im if isinstance(im, list) else [im]
        ranges = [default_display_range(c) for c in channels]
        self._auto_vmin = [r[0] for r in ranges]
        self._auto_vmax = [r[1] for r in ranges]
        self.vmin_list = [
            self._auto_vmin[i] if v is None else float(v)
            for i, v in enumerate(per_channel(vmin, self.num_channels, 'vmin'))
        ]
        self.vmax_list = [
            self._auto_vmax[i] if v is None else float(v)
            for i, v in enumerate(per_channel(vmax, self.num_channels, 'vmax'))
        ]
        self.vmin_auto = [float(v) for v in self._auto_vmin]
        self.vmax_auto = [float(v) for v in self._auto_vmax]
        self.channel_controls = ['all'] * self.num_channels
        self._set_range_display()
        self.gamma_list = per_channel(gamma, self.num_channels, 'gamma', 1.0)
        self.opacity_list = per_channel(opacity, self.num_channels, 'opacity', 1.0)

        # Physical position / half-thickness -> inclusive index slabs (D10)
        def _default_t(n):
            return max(1, n // 64)

        for axis, n, pos, half, step in (('x', X, x_s, x_t, px), ('y', Y, y_s, y_t, py), ('z', Z, z_s, z_t, pz)):
            h = half / step if half is not None else _default_t(n)
            c = pos / step if pos is not None else n // 2
            if round(h) >= n:
                c, h = n // 2, max(1, n // 2)
            self._init_slab(axis, c, h)

        # Compute histograms over each channel's (inferred or enforced) bit-depth range
        hists = []
        for img, bd in zip(channels, _pad_list(bit_depth, len(channels), None)):
            value_range, bits = infer_histogram_range(img, bd)
            h = compute_histogram(img, value_range=value_range)
            h['bit_depth'] = bits
            hists.append(h)
        self.histograms_data = hists

        self._init_observers()
        self._apply_trait_kwargs(kwargs)

    @staticmethod
    def _resolve_single_channel_specs(colormap, blending):
        if colormap is None:
            return _channel_specs(None, 1, blending)
        if isinstance(colormap, (list, tuple)) and not (
            isinstance(colormap, tuple) and mcolors.is_color_like(colormap)
        ):
            return [channel_spec(c) for c in colormap]
        return [channel_spec(colormap)]

    def _on_blending_changed(self, change):
        """Re-resolve default channel colours when blending switches to/from 'minimum'."""
        if isinstance(self.im_orig, list):
            self.colors_resolved = _channel_specs(self._colormap_input, self.num_channels, self.blending)
        else:
            self.colors_resolved = self._resolve_single_channel_specs(self._colormap_input, self.blending)
        self.channel_colors = [_gui_channel_color(c, self.blending) for c in self.colors_resolved]

    def _init_observers(self):
        super()._init_observers()
        self.observe(self._render_wrapper, names=['projection', 'attenuation'])

    def _render(self):
        Z, Y, X = self.dims

        # The slab [start, end] is inclusive, as shown by the range sliders.
        x0 = max(0, self.x_start)
        x1 = max(x0, min(X - 1, self.x_end))
        y0 = max(0, self.y_start)
        y1 = max(y0, min(Y - 1, self.y_end))
        z0 = max(0, self.z_start)
        z1 = max(z0, min(Z - 1, self.z_end))

        # Half-open index ranges for slicing
        x_lims = [x0, x1 + 1]
        y_lims = [y0, y1 + 1]
        z_lims = [z0, z1 + 1]

        clipped = (
            x0 > self.x_start or x1 < self.x_end
            or y0 > self.y_start or y1 < self.y_end
            or z0 > self.z_start or z1 < self.z_end
        )
        self.warning_msg = "⚠️ Projection clipped to image boundaries" if clipped else ""

        is_multi = isinstance(self.im_orig, list)
        channels = self.im_orig if is_multi else [self.im_orig]

        # A cleared box ("") restores the channel's cached automatic value.
        vmin_resolved = [self._auto_vmin[i] if v == "" else float(v) for i, v in enumerate(self.vmin_list)]
        vmax_resolved = [self._auto_vmax[i] if v == "" else float(v) for i, v in enumerate(self.vmax_list)]
        gamma_resolved = [float(g) for g in self.gamma_list]
        opacity_resolved = [float(o) for o in self.opacity_list]

        visible_indices = [i for i, op in enumerate(opacity_resolved) if op > 0]
        if not visible_indices:
            white_theme = self.blending == 'minimum'
            fig = _new_figure(figsize=self.figsize if self.figsize else (8, 8))
            fig.text(0.5, 0.5, "No Channels Visible", ha='center', va='center',
                     color='black' if white_theme else 'white')
            fig.patch.set_facecolor('white' if white_theme else 'black')
            return fig

        inverted = [i for i in visible_indices if vmin_resolved[i] is not None and vmin_resolved[i] > vmax_resolved[i]]
        self._warn_inverted_ranges(inverted)

        def _color_name(c):
            return c.name if isinstance(c, mcolors.Colormap) else str(c)

        if is_multi:
            im_curr = [channels[i] for i in visible_indices]
            if isinstance(self.colors_resolved, list) and len(self.colors_resolved) == self.num_channels:
                colors_curr = [self.colors_resolved[i] for i in visible_indices]
            else:
                colors_curr = self.colors_resolved
            vmin_curr = [vmin_resolved[i] for i in visible_indices]
            vmax_curr = [vmax_resolved[i] for i in visible_indices]
            gamma_curr = [gamma_resolved[i] for i in visible_indices]
            opacity_curr = [opacity_resolved[i] for i in visible_indices]
            if self.channel_labels_input is not None:
                channel_labels_curr = [self.channel_names[i] for i in visible_indices]
            else:
                channel_labels_curr = (
                    [_color_name(c) for c in colors_curr] if isinstance(colors_curr, list) else _color_name(colors_curr)
                )
        else:
            im_curr = self.im_orig
            colors_curr = self.colors_resolved
            vmin_curr = vmin_resolved[0]
            vmax_curr = vmin_curr + 1.0 if (vmin_curr is not None and vmin_curr > vmax_resolved[0]) else vmax_resolved[0]
            gamma_curr = gamma_resolved[0]
            opacity_curr = opacity_resolved[0]
            if self.channel_labels_input is not None:
                channel_labels_curr = self.channel_names
            else:
                channel_labels_curr = (
                    [_color_name(c) for c in colors_curr] if isinstance(colors_curr, list) else [_color_name(colors_curr)]
                )

        # Pass pixel_sizes directly to trigger scale bar logic
        pass_pixel_sizes = None
        if getattr(self, '_pixel_sizes_given', False):
            pass_pixel_sizes = {'Z': self.sz, 'Y': self.sy, 'X': self.sx,
                                'unit': getattr(self, '_length_unit', None)}
        elif (getattr(self, 'sz', 1.0), getattr(self, 'sy', 1.0), getattr(self, 'sx', 1.0)) != (1.0, 1.0, 1.0):
            pass_pixel_sizes = _UncalibratedXYPixelSizes(Z=self.sz, Y=self.sy, X=self.sx)

        fig = show_zyx_max_slabs(
            im_curr, x_lims, y_lims, z_lims,
            pixel_sizes=pass_pixel_sizes, figsize=self.figsize, colormap=colors_curr,
            vmin=vmin_curr, vmax=vmax_curr, gamma=gamma_curr, opacity=opacity_curr,
            rotate_view=self.rotate_view, channel_labels=channel_labels_curr,
            channel_label_fontsize_pt=self.channel_label_fontsize_pt,
            blending=self.blending, projection=self.projection, attenuation=self.attenuation,
            scale_bar_show=self.scale_bar_show,
            scale_bar_fontsize_pt=_scale_bar_fontsize(self.scale_bar_fontsize_pt),
        )

        if self.show_crosshair and fig:
            axXY = getattr(fig, 'axXY', None)
            axZY = getattr(fig, 'axZY', None)
            axXZ = getattr(fig, 'axXZ', None)
            if axXY and axZY and axXZ:
                _draw_slab_crosshairs(
                    {'xy': axXY, 'zy': axZY, 'xz': axXZ},
                    {plane: self._panel_geometry(plane) for plane in ('xy', 'zy', 'xz')},
                    x_edges=(x_lims[0] * self.sx, x_lims[1] * self.sx),
                    y_edges=(y_lims[0] * self.sy, y_lims[1] * self.sy),
                    z_edges=(z_lims[0] * self.sz, z_lims[1] * self.sz),
                    widths=(X * self.sx, Y * self.sy, Z * self.sz),
                )

        return fig


# Colour of the annotator's point channel: the first not used by an image channel
_ANNOTATION_COLORS = ['red', 'orange', 'cyan', 'lime', 'magenta', 'yellow']


class _PointList(traitlets.List):
    """List trait that also takes a tuple or an (N, 3) array of points."""
    def validate(self, obj, value):
        if isinstance(value, (tuple, np.ndarray)):
            value = list(value)
        return super().validate(obj, value)


class TNIAAnnotatorWidget(TNIASliceWidget):
    """
    Subclass of TNIASliceWidget that supports interactive point annotation.

    ``points`` are voxel indices ``[z, y, x]`` (not physical coordinates).
    In delete mode a click removes the nearest point drawn within about 12
    screen pixels (at least the marker's size) among the points inside the
    panel's drawn slab. Clicks on the padding of a rotated panel are ignored.

    ``snap_depth`` (default True): a click on a projection stores, as the
    out-of-plane coordinate, the depth of the voxel the projection shows
    there (argmax of the summed visible channels inside the slab, argmin for
    'minip'), falling back to the slab centre for a flat profile or the
    'average' projection. False stores the slab centre.

    Changed (D11, 2026-11): the slab centre was always stored, up to half
    the slab thickness away from the clicked object.
    Changed (D10, 2026-11): the delete radius was 20 voxel indices mixed
    across axes, and the visible slab was the (x_s, x_t) form, which drops
    one plane of an even-width slab.
    """
    # UI Toggles
    annotation_mode = traitlets.Bool(False).tag(sync=True)
    annotation_action = traitlets.Unicode('add').tag(sync=True) # 'add' or 'delete'

    # Save CSV UI
    save_csv_filename = traitlets.Unicode("points.csv").tag(sync=True)
    save_csv_trigger = traitlets.Int(0).tag(sync=True)

    # Communication
    click_coords = traitlets.Dict().tag(sync=True) # {'plane': 'xy', 'x': 0.5, 'y': 0.5, 't': 123}

    # Data
    # List of [z, y, x] index lists. Python-only (the front end never reads
    # it; R3-16): observe it from Python as before.
    points = _PointList()

    @traitlets.validate('points')
    def _validate_points(self, proposal):
        """
        Store every point as a ``[z, y, x]`` list of ints, so tuples or integral
        float rows (e.g. from ``np.loadtxt``) match the points that clicks,
        ``add_point`` and ``remove_point`` build. Non-integral or malformed
        points are refused; points outside the volume are dropped (never drawn).
        """
        dims = getattr(self, 'dims', None)
        out = []
        n_outside = 0
        for p in proposal['value']:
            try:
                v = np.asarray(p, dtype=float).reshape(-1)
            except (TypeError, ValueError):
                v = None
            if v is None or v.size != 3 or not np.all(np.isfinite(v)) or not np.all(v == np.round(v)):
                raise traitlets.TraitError(
                    f"each point must be three integer voxel indices (z, y, x), got {p!r}")
            pt = [int(c) for c in v]
            if dims is not None and not all(0 <= c < n for c, n in zip(pt, dims)):
                n_outside += 1
                continue
            out.append(pt)
        if n_outside:
            warnings.warn(f"Dropped {n_outside} point(s) outside the volume (Z, Y, X) = {tuple(dims)}.",
                          UserWarning, stacklevel=2)
        return out

    @property
    def annotate(self):
        return self.annotation_mode

    @annotate.setter
    def annotate(self, value):
        self.annotation_mode = bool(value)

    def __init__(self, im, colormap=None, opacity=None, point_size_scale=0.01, annotate=False,
                 *args, snap_depth=True, channel_axis=None, **kwargs):
        # DataArrays, tuples, channel_axis and 2D images, as in every viewer (D12)
        im, colormap, labels, ps = _ortho_input(
            im, colormap, kwargs.get('channel_labels'), kwargs.get('pixel_sizes'), channel_axis)
        if labels is not None:
            kwargs['channel_labels'] = labels
        if ps is not None:
            kwargs['pixel_sizes'] = ps

        im_list = list(im) if isinstance(im, list) else [im]
        self._image_colormap_input = colormap

        # One colour per image channel, padded like the slice viewer
        colors_list, _ = _resolve_channels(colormap, len(im_list), kwargs.get('blending'))
        opacity_list = _pad_list(opacity, len(im_list), 1.0)

        # Gracefully handle 2D
        if im_list[0].ndim == 2:
            im_list = [img[np.newaxis, ...] for img in im_list]

        Z, Y, X = im_list[0].shape
        self.point_size = max(3, int(np.ceil(point_size_scale * min(X, Y))))

        # Create persistent annotation channel in a colour no image channel uses (R2-19)
        self._annot_img = np.zeros((Z, Y, X), dtype=np.uint8)
        im_list.append(self._annot_img)
        used = {_conv_color_hex(c, strict=False) for c in colors_list}
        self._annotation_color = next(
            (c for c in _ANNOTATION_COLORS if _conv_color_hex(c) not in used),
            _ANNOTATION_COLORS[0],
        )
        colors_list.append(self._annotation_color)
        opacity_list.append(1.0)

        # Pad vmax and bit_depth for the appended 8-bit annotation channel
        n_img = len(im_list) - 1
        kwargs['vmax'] = _pad_list(kwargs.get('vmax', None), n_img, None) + [255.0]
        kwargs['bit_depth'] = _pad_list(kwargs.get('bit_depth', None), n_img, None) + [8]

        self.snap_depth = bool(snap_depth)

        super().__init__(im_list, colormap=colors_list, opacity=opacity_list, *args, **kwargs)
        self.annotation_mode = bool(annotate)
        self.channel_names = self.channel_names[:-1] + ['Annotations']

    def _on_blending_changed(self, change):
        """Re-resolve image channel defaults while keeping the Annotations channel colour."""
        n_img = self.num_channels - 1
        img_specs = _channel_specs(self._image_colormap_input, n_img, self.blending)
        self.colors_resolved = img_specs + [self._annotation_color]
        self.channel_colors = [_gui_channel_color(c, self.blending) for c in self.colors_resolved]

    def _init_observers(self):
        super()._init_observers()
        self.observe(self._handle_click, names=['click_coords'])
        self.observe(self._on_points_changed, names=['points'])
        # annotation_mode changes no pixel (the JS sets the cursor), so it
        # does not re-render (R3-16).
        self.observe(self._save_csv, names='save_csv_trigger')

    def _handle_click(self, change):
        if not self.annotation_mode:
            return
        coords = change.new if hasattr(change, 'new') else change.get('new', {})
        if not coords:
            return
        plane = coords.get('plane')
        frac_x, frac_y = coords.get('x'), coords.get('y')
        mapped = self._fraction_to_panel_coords(plane, frac_x, frac_y)
        if mapped is None:
            return
        _, _, idx, info = mapped

        Z, Y, X = self.dims
        # A click on the padding of a rotated panel maps outside the volume;
        # it must not be clamped onto the border and added as a real point.
        extent = {'x': X, 'y': Y, 'z': Z}
        if any(not 0 <= i < extent[axis] for axis, i in idx.items()):
            return

        # Out-of-plane coordinate: depth of what the projection shows at the click (D11)
        normal = next(a for a in 'xyz' if a not in idx)
        idx[normal] = self._snap_depth(normal, idx)
        data_x = max(0, min(X - 1, idx.get('x', self._slab_center('x'))))
        data_y = max(0, min(Y - 1, idx.get('y', self._slab_center('y'))))
        data_z = max(0, min(Z - 1, idx.get('z', self._slab_center('z'))))

        if self.annotation_action == 'add':
            self.add_point(data_z, data_y, data_x)
        elif self.annotation_action == 'delete':
            self._delete_near(plane, frac_x, frac_y, info)

    def _snap_depth(self, axis, idx):
        """
        Index along ``axis`` (the panel's normal) of the voxel the projection
        shows at the in-plane indices ``idx`` (D11).

        With ``snap_depth`` the visible image channels (opacity > 0, the
        annotation channel excluded), each normalised by its display range,
        are summed along the ray inside the drawn slab; the argmax ('mip') or
        argmin ('minip') is returned. For 'attenuated_mip' each channel's
        profile is first scaled exactly as the projection scales it
        (``v * exp(-attenuation * (cumsum(v) - 1))`` on the clipped
        normalised samples, rays entering at the slab start), so the voxel
        that wins the display wins the snap. NaN voxels are ignored, as the
        projections ignore them. A flat profile (all-NaN included), the
        'average' projection or ``snap_depth=False`` give the slab centre.
        """
        centre = self._slab_center(axis)
        if not self.snap_depth or self.projection == 'average':
            return centre
        lo, hi = getattr(self, f'{axis}_start'), getattr(self, f'{axis}_end')
        if hi <= lo:
            return centre
        sl = {a: idx.get(a) for a in 'xyz'}
        sl[axis] = slice(lo, hi + 1)
        minip = self.projection == 'minip'
        profile = None
        n_img = self.num_channels - 1  # the last channel holds the annotations
        for i in range(n_img):
            if float(self.opacity_list[i]) <= 0:
                continue
            vmin = self._auto_vmin[i] if self.vmin_list[i] == "" else float(self.vmin_list[i])
            vmax = self._auto_vmax[i] if self.vmax_list[i] == "" else float(self.vmax_list[i])
            ray = np.asarray(self.im_orig[i][sl['z'], sl['y'], sl['x']], dtype=np.float64)
            ray = (ray - vmin) / max(vmax - vmin, 1e-12)
            if self.projection == 'attenuated_mip':
                v = np.clip(np.nan_to_num(ray, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
                ray = v * np.exp(-float(self.attenuation) * (np.cumsum(v) - 1.0))
            else:
                # NaN never wins (the projections skip it); infinities are
                # bounded so that summing channels stays finite.
                ray = np.clip(ray, -1e12, 1e12)
                ray[np.isnan(ray)] = 1e15 if minip else -1e15
            profile = ray if profile is None else profile + ray
        if profile is None or profile.size == 0:
            return centre
        shown = np.abs(profile) < 1e14  # voxels with no NaN in any visible channel
        if not shown.any() or np.all(profile[shown] == profile[shown][0]):
            return centre
        k = np.argmin(profile) if minip else np.argmax(profile)
        return lo + int(k)

    # Delete radius in rendered (PNG) pixels (D10): fixed on screen, whatever
    # the voxel size or the panel's zoom.
    _DELETE_RADIUS_PX = 12.0

    def _delete_near(self, plane, frac_x, frac_y, info):
        """Remove the visible point drawn nearest to a click, if within ~12 screen px.

        Visible means inside the drawn slab ``[start, end]`` of the panel's
        normal axis. Distances are measured on the rendered image between the
        click and each point's drawn position (voxel centre, rotation applied).
        """
        if not self.points:
            return
        pts = np.array(self.points)
        normal = {'xy': ('z', 0), 'zy': ('x', 2), 'xz': ('y', 1)}[plane]
        lo, hi = getattr(self, f'{normal[0]}_start'), getattr(self, f'{normal[0]}_end')
        visible = pts[(pts[:, normal[1]] >= lo) & (pts[:, normal[1]] <= hi)]
        if visible.size == 0:
            return
        # Panel coordinates (horizontal, vertical) of each point's voxel centre
        steps = {0: self.sz, 1: self.sy, 2: self.sx}
        col_ax, row_ax = {'xy': (2, 1), 'zy': (0, 1), 'xz': (2, 0)}[plane]
        a = (visible[:, col_ax] + 0.5) * steps[col_ax]
        b = (visible[:, row_ax] + 0.5) * steps[row_ax]
        a, b = self._panel_geometry(plane).forward(a, b)

        (x0, x1), (y0, y1) = (info['x0'], info['x1']), (info['y0_js'], info['y1_js'])
        (xl0, xl1), (yl0, yl1) = info['xlim'], info['ylim']
        w_px, h_px = getattr(self, '_png_px', (1.0, 1.0))
        fx = x0 + (np.asarray(a) - xl0) / (xl1 - xl0) * (x1 - x0)
        fy = y0 + (np.asarray(b) - yl1) / (yl0 - yl1) * (y1 - y0)
        dist = np.hypot((fx - frac_x) * w_px, (fy - frac_y) * h_px)

        # At least the drawn marker's half-size on screen
        marker_um = max(1, self.point_size // 2) * min(self.sx, self.sz)
        marker_px = marker_um / abs(xl1 - xl0) * (x1 - x0) * w_px
        k = int(np.argmin(dist))
        if dist[k] <= max(self._DELETE_RADIUS_PX, marker_px):
            self.remove_point(*visible[k])

    def add_point(self, z, y, x):
        """Programmatically add a point"""
        pt = [int(z), int(y), int(x)]
        if pt not in self.points:
            self.points = self.points + [pt]

    def remove_point(self, z, y, x):
        """Programmatically remove a point"""
        pt = [int(z), int(y), int(x)]
        new_points = []
        deleted = False
        for p in self.points:
            if not deleted and p == pt:
                deleted = True
                continue
            new_points.append(p)
        if deleted:
            self.points = new_points

    def _save_csv(self, change):
        """
        Write ``points`` to ``save_csv_filename`` (D15).

        Columns ``z,y,x`` are voxel indices, followed by the physical
        positions ``z_um,y_um,x_um`` (index x pixel size; ``*_px`` when the
        X/Y pixel sizes are unknown, in the panels' units). The file is
        always written (header only without points, with a warning), never
        overwrites an existing file (``points_1.csv``, ...), and the outcome
        goes to ``status_msg``.

        Changed (D15, 2026-11): the CSV had only ``z,y,x``, overwrote the
        file, and nothing was written without points, so a file with
        deleted points stayed the latest.
        """
        filename = None
        self.status_msg = ""  # a repeated outcome must still notify (see _export_figure)
        try:
            filename = _unique_path(self.save_csv_filename, "points.csv")
            suffix = 'um' if self._pixel_sizes_given else 'px'
            steps = (self.sz, self.sy, self.sx)
            with open(filename, 'w', encoding="utf-8") as f:
                f.write(f"z,y,x,z_{suffix},y_{suffix},x_{suffix}\n")
                for p in self.points:
                    phys = [float(i) * float(s) for i, s in zip(p, steps)]
                    f.write(f"{p[0]},{p[1]},{p[2]},{phys[0]!r},{phys[1]!r},{phys[2]!r}\n")
        except Exception as e:
            name = filename or self.save_csv_filename
            warnings.warn(f"Error saving CSV {name}: {e}", UserWarning, stacklevel=2)
            self.status_msg = f"error: could not save {name}: {e}"
            return
        if not self.points:
            warnings.warn(f"No points to save: wrote a CSV with only the header to {filename}.",
                          UserWarning, stacklevel=2)
        _log.info("Saved %d points to %s", len(self.points), filename)
        self.status_msg = f"saved {len(self.points)} points to {filename}"


    def _on_points_changed(self, change):
        # Update annotation mask efficiently
        self._annot_img.fill(0)
        Z, Y, X = self.dims
        s = max(1, self.point_size // 2)
        R = s * min(self.sx, self.sz)
        s_xy = max(1, int(np.round(R / self.sx)))
        s_z = max(1, int(np.round(R / self.sz)))
        for p in self.points:
            pz, py, px = p
            z0 = max(0, pz - s_z)
            z1 = min(Z, pz + s_z + 1)
            y0 = max(0, py - s_xy)
            y1 = min(Y, py + s_xy + 1)
            x0 = max(0, px - s_xy)
            x1 = min(X, px + s_xy + 1)
            if z1 <= z0 or y1 <= y0 or x1 <= x0:
                continue  # marker box entirely outside the volume
            self._annot_img[z0:z1, y0:y1, x0:x1] = 255

        self._render_wrapper(change)



def _prepare_viewer_args(
    im,
    pixel_sizes=None,
    colormap=None,
    channel_labels=None,
    channel_axis=None,
    figsize=None,
    figsize_scale=1,
    rotate_view=None,
    channel_label_fontsize_pt=None,
    slabs_position=None,
    slabs_thickness=None,
):
    """Argument preparation shared by the interactive image-viewer factories.

    Normalises the input (`_ortho_input`: DataArray, tuple, ``channel_axis``,
    2D) and computes the automatic figure size (physical extents in an 8-inch
    box) times ``figsize_scale``. Returns keyword arguments for
    ``TNIASliceWidget`` / ``TNIAAnnotatorWidget``.
    """
    im, colormap, channel_labels, pixel_sizes = _ortho_input(im, colormap, channel_labels, pixel_sizes, channel_axis)
    if figsize is None:
        # The widget parses pixel_sizes again and warns about missing axes once
        (pz, py, px), _, _ = _viewer_pixel_sizes(pixel_sizes, warn=False)
        Z, Y, X = np.shape(im[0] if isinstance(im, list) else im)
        cols, rows = _ortho_extents(X * px, Y * py, Z * pz, rotate_view)
        figsize = _auto_figsize(cols, rows, True, box=(8.0, 8.0), label_fontsize_pt=channel_label_fontsize_pt)
    if figsize_scale != 1:
        figsize = (figsize[0] * figsize_scale, figsize[1] * figsize_scale)
    return dict(
        im=im,
        pixel_sizes=pixel_sizes,
        colormap=colormap,
        channel_labels=channel_labels,
        figsize=figsize,
        slabs_position=slabs_position,
        slabs_thickness=slabs_thickness,
    )


def _viewer_doc(func):
    """Append the parameters shared by the interactive viewers to a factory docstring."""
    func.__doc__ = _join_docs(func.__doc__, _VIEWER_DOC)
    return func


_VIEWER_DOC = """
Parameters shared by the interactive viewers
--------------------------------------------
pixel_sizes : dict or (Z, Y, X) sequence, optional
    Voxel size per axis. A dict may carry a 'unit' (known length units are
    converted to µm); without one the numbers are taken as µm. Missing X/Y
    sizes draw the panels in pixels with a 'px' scale bar; a missing Z with
    known X/Y takes the finest of them (with a warning).
figsize : (width, height) in inches, optional
    None (default): fit the physical extents of the (rotated) panels and the
    channel-label row in an 8-inch box. ``figsize_scale`` multiplies it.
colormap : colour, colormap name, registered Colormap, or a list of them
    One per channel; None takes the package palette ('white', 'lime',
    'magenta', ...; inverted complements for ``blending='minimum'``).
vmin, vmax : float or per-channel list, optional (data units)
    Display range. In the image viewers None (per channel) is the default
    display range of the whole channel volume (0, or the data minimum if
    negative; robust 99.99th percentile), which a box cleared in the GUI
    restores; for the scatter viewer see its own entry.
gamma, opacity : float or per-channel list
    Gamma after the linear window (1 = linear); opacity 0..1 (0 hides).
slabs_position : (Z, Y, X) or dict, optional (physical units, µm)
    Centre of the slab of each axis; None centres it. Half-voxel values are
    allowed (copy-kwargs emits them for even widths).
slabs_thickness : (Z, Y, X) or dict, optional (physical units, µm)
    Half-thickness of each slab: the slab spans centre +/- half-thickness
    (inclusive voxel range). None is 1/64 of the axis (at least one voxel);
    a value beyond the volume shows the whole axis.
rotate_view : float or (Z, Y, X) degrees, optional
    Rotates the XY panel (a float) or the XY, XZ and ZY panels
    counter-clockwise for display only; slabs stay along the array axes.
channel_labels : list of str, optional
    Names drawn above the panels and shown as hover tooltips on the
    indexed GUI rows.
channel_label_fontsize_pt : float, optional
    Label font size in points; None is 3% of the figure width (8..24 pt).
blending : str, optional
    'additive', 'maximum', 'screen' or 'minimum' (white canvas). None picks
    'additive' for plain colours and dark-start colormaps, and 'minimum' when
    every colormap starts at white. Exposed as a dropdown in the GUI.
show_crosshair : bool
    Draw the slab boundaries on the panels.
sync_on_hover : bool
    Enables hover sync: pressing 'C' while the pointer is over a panel moves
    the other slabs to the voxel under it (keeping their widths).
display_dpi : float
    Resolution of the on-screen image (default 100 dots per inch), independent
    of rcParams['figure.dpi']. Exports use 300 dpi.
scale_bar_show : bool
    Draw the scale bar (also a GUI checkbox).
scale_bar_fontsize_pt : float, optional
    Scale-bar label size in points (None = auto; 0 hides the label only).

Exports: the save button writes the figure to the file name in the box,
in the format of its extension (.svg with editable text, .pdf, .png; none
adds .svg), at 300 dpi without overwriting (adds ``_1``, ``_2``, ...) and
reports the outcome in ``status_msg``. The PNG button copies the figure to
the clipboard; "kwargs" copies the current view settings.

GUI: light (white) theme; range boxes show physical positions with their unit
(indices in 'px' when uncalibrated); cleared vmin / vmax boxes restore
``vmin_auto`` / ``vmax_auto``. Sliders use latest-wins in-flight gating
(``render_seq``) for smooth live previews without render backlogs.

Changed (2026-12): ``blending=None`` defaults to 'additive' for dark-start
colormaps as well as plain colours; ``blending`` (and ``projection`` /
``attenuation`` on image viewers) are interactive GUI controls; retired
0.1.0 legacy kwargs (``colors``, ``sxy``, ``sz``, ``x_s``..``z_t``) and
``x_s``..``z_t`` traits are removed.
"""


@_viewer_doc
def show_zyx_max_slice_interactive(
    im,
    pixel_sizes=None,
    figsize=None,
    colormap=None,
    vmin=None,
    vmax=None,
    gamma=1,
    figsize_scale=1,
    show_crosshair=True,
    sync_on_hover=True,
    scale_bar_show=True,
    scale_bar_fontsize_pt=None,
    opacity=None,
    slabs_position=None,
    slabs_thickness=None,
    rotate_view=None,
    channel_labels=None,
    channel_label_fontsize_pt=None,
    blending=None,
    projection=None,
    attenuation=0.05,
    bit_depth=None,
    channel_axis=None,
    display_dpi=100,
):
    """
    Interactive ortho-slab viewer of a 3D image (anywidget): XY, XZ and ZY
    projections of movable slabs, per-channel display controls, histograms,
    and blending/projection controls.

    Returns a `TNIASliceWidget`.

    Parameters
    ----------
    im : ndarray, list/tuple of ndarrays, or xarray.DataArray
        ZYX (or YX) array, a list of them (one per channel), an ndarray with
        a channel axis given by ``channel_axis`` (e.g. 0 for CZYX; a 4D array
        without it raises), or a DataArray with C/Z/Y/X dims (other dims of
        size 1, e.g. STCZYX from ``image_io``).
    channel_axis : int, optional
        Axis of ``im`` holding the channels (ndarray input).
    projection : str, optional
        Slab projection: 'mip' (default), 'attenuated_mip', 'average' or
        'minip' (napari's names). Exposed as a dropdown in the GUI.
    attenuation : float, optional
        Attenuation per voxel along the ray for 'attenuated_mip' (default 0.05).
    bit_depth : None, 'auto', int, 'dtype', 'data' or list, optional
        Range of the channel histograms.
    figsize_scale : float
        Multiplies ``figsize`` (automatic or given).
    """
    a = _prepare_viewer_args(
        im, pixel_sizes, colormap, channel_labels, channel_axis, figsize, figsize_scale,
        rotate_view, channel_label_fontsize_pt, slabs_position, slabs_thickness,
    )
    return TNIASliceWidget(
        a['im'], pixel_sizes=a['pixel_sizes'], figsize=a['figsize'], colormap=a['colormap'],
        vmin=vmin, vmax=vmax, gamma=gamma, opacity=opacity, show_crosshair=show_crosshair,
        sync_on_hover=sync_on_hover, scale_bar_show=scale_bar_show, scale_bar_fontsize_pt=scale_bar_fontsize_pt,
        slabs_position=a['slabs_position'], slabs_thickness=a['slabs_thickness'], rotate_view=rotate_view,
        channel_labels=a['channel_labels'], channel_label_fontsize_pt=channel_label_fontsize_pt,
        blending=blending, projection=projection, attenuation=attenuation, bit_depth=bit_depth,
        display_dpi=display_dpi,
    )


@_viewer_doc
def show_zyx_max_slice_interactive_point_annotator(
    im,
    pixel_sizes=None,
    figsize=None,
    colormap=None,
    vmin=None,
    vmax=None,
    gamma=1,
    figsize_scale=1,
    show_crosshair=True,
    sync_on_hover=True,
    scale_bar_show=True,
    scale_bar_fontsize_pt=None,
    opacity=None,
    point_size_scale=0.01,
    annotate=False,
    snap_depth=True,
    slabs_position=None,
    slabs_thickness=None,
    rotate_view=None,
    channel_labels=None,
    channel_label_fontsize_pt=None,
    blending=None,
    projection=None,
    attenuation=0.05,
    bit_depth=None,
    channel_axis=None,
    display_dpi=100,
):
    """
    Interactive ortho-slab viewer with point annotation (anywidget).

    The same viewer as `show_zyx_max_slice_interactive` (same ``im``,
    ``channel_axis``, ``projection``, ``attenuation`` and ``bit_depth``),
    plus an annotation toggle: a left click on a panel adds a point, or in
    delete mode removes the nearest point drawn within about 12 screen
    pixels among the points inside the panel's slab. Returns a
    `TNIAAnnotatorWidget`; ``w.points`` is the list of points as voxel
    indices ``[z, y, x]`` (not physical coordinates), and the CSV button
    writes them as ``z,y,x`` rows.

    Parameters
    ----------
    point_size_scale : float
        Marker size as a fraction of min(X, Y) in voxels (at least 3).
    annotate : bool
        Start with annotation mode on.
    snap_depth : bool
        A click on a projection stores the depth of the voxel the projection
        shows there (argmax of the visible channels inside the slab, argmin
        for 'minip'; the slab centre for flat profiles or 'average'). False
        stores the slab centre.
    """
    a = _prepare_viewer_args(
        im, pixel_sizes, colormap, channel_labels, channel_axis, figsize, figsize_scale,
        rotate_view, channel_label_fontsize_pt, slabs_position, slabs_thickness,
    )
    return TNIAAnnotatorWidget(
        a['im'], pixel_sizes=a['pixel_sizes'], figsize=a['figsize'], colormap=a['colormap'],
        vmin=vmin, vmax=vmax, gamma=gamma, opacity=opacity, show_crosshair=show_crosshair,
        sync_on_hover=sync_on_hover, scale_bar_show=scale_bar_show, scale_bar_fontsize_pt=scale_bar_fontsize_pt,
        point_size_scale=point_size_scale, annotate=annotate, snap_depth=snap_depth,
        slabs_position=a['slabs_position'], slabs_thickness=a['slabs_thickness'], rotate_view=rotate_view,
        channel_labels=a['channel_labels'], channel_label_fontsize_pt=channel_label_fontsize_pt,
        blending=blending, projection=projection, attenuation=attenuation, bit_depth=bit_depth,
        display_dpi=display_dpi,
    )

