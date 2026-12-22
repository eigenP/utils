# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib",
#     "numpy",
# ]
# ///
"""Interactive ortho-slab scatter viewer (points and binned density modes).

Internal module backing :mod:`eigenp_utils.tnia_plotting_anywidgets`.
"""

import pathlib
import warnings

import matplotlib
import matplotlib.colors as mcolors
from matplotlib.colors import PowerNorm
import numpy as np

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

try:
    from . import _ortho_widgets as _ow
except ImportError:  # standalone PEP 723 run: load sibling module
    import importlib.util as _ilu
    import sys as _sys
    _sib_name = '_eigenp_ortho_widgets'
    if _sib_name in _sys.modules:
        _ow = _sys.modules[_sib_name]
    else:
        _spec = _ilu.spec_from_file_location(
            _sib_name, pathlib.Path(__file__).resolve().with_name('_ortho_widgets.py'))
        _ow = _ilu.module_from_spec(_spec)
        _sys.modules[_sib_name] = _ow
        _spec.loader.exec_module(_ow)

_DEFAULT_CHANNEL_COLORS = _or._DEFAULT_CHANNEL_COLORS
_DEFAULT_INVERTED_CHANNEL_COLORS = _or._DEFAULT_INVERTED_CHANNEL_COLORS
_GAP_IN = _or._GAP_IN
_MARGIN_IN = _or._MARGIN_IN
_PanelRotation = _or._PanelRotation
_PointRotation = _or._PointRotation
_add_scale_bar = _or._add_scale_bar
_auto_figsize = _or._auto_figsize
_check_blending = _or._check_blending
_composite_planes = _or._composite_planes
_create_ortho_figure = _or._create_ortho_figure
_draw_slab_crosshairs = _or._draw_slab_crosshairs
_finite_max = _or._finite_max
_finite_min = _or._finite_min
_gui_channel_color = _or._gui_channel_color
_ortho_extents = _or._ortho_extents
_pad_list = _or._pad_list
_parse_rotate_view = _or._parse_rotate_view
_parse_zyx_tuple_or_dict = _or._parse_zyx_tuple_or_dict
_rotated_extent = _or._rotated_extent
_scale_bar_fontsize = _or._scale_bar_fontsize
_viewer_pixel_sizes = _or._viewer_pixel_sizes
black_to = _or.black_to
blend_colors = _or.blend_colors
channel_spec = _or.channel_spec
compute_histogram = _or.compute_histogram
is_colormap = _or.is_colormap
per_channel = _or.per_channel
resolve_blending = _or.resolve_blending
resolve_color = _or.resolve_color
show_zyx = _or.show_zyx
white_to = _or.white_to

TNIAWidgetBase = _ow.TNIAWidgetBase
_viewer_doc = _ow._viewer_doc

def _int_bounds(a):
    """(floor(min), ceil(max)) of a coordinate array; (0, 0) when it is empty."""
    if len(a) == 0:
        return 0.0, 0.0
    return float(np.floor(np.min(a))), float(np.ceil(np.max(a)))


def _scatter_auto_figsize(xb, yb, zb, sizes, rotate_view, has_labels, label_fontsize_pt=None):
    """Automatic scatter figure size: the data box ``[min - 0.5, max + 0.5)`` per axis, in physical units."""
    pz, py, px = sizes
    (x0, x1), (y0, y1), (z0, z1) = xb, yb, zb
    cols, rows = _ortho_extents((x1 + 1 - x0) * px, (y1 + 1 - y0) * py, (z1 + 1 - z0) * pz, rotate_view)
    return _auto_figsize(cols, rows, has_labels, box=(8.0, 8.0), label_fontsize_pt=label_fontsize_pt)


_CHANNEL_MODES = ('auto', 'values', 'categories', 'index_lists')
# 'auto' reads one integer label per point as categories up to this many
# distinct labels; more are ambiguous (intensities?) and need channel_mode.
_MAX_AUTO_CATEGORIES = 64


def _is_index_list(a, n):
    """True if ``a`` could be indices of distinct points among ``n`` (integers in [0, n), no repeats)."""
    a = np.asarray(a)
    if a.size and not (np.issubdtype(a.dtype, np.integer) and a.min() >= 0 and a.max() < n):
        return False
    return len(np.unique(a)) == a.size


def _classify_scatter_channels(channels, n, channel_mode='auto'):
    """
    Interpret the scatter viewer's ``channels`` for ``n`` points (D13).

    Returns ``(mode, data)``: 'single' (None), 'cont_single' ((n,) floats),
    'cont_multi' ((n, C) floats), 'ids' (``(codes, labels)`` from
    ``np.unique``, so sparse and negative labels work), or 'idx_lists'
    (list of integer index arrays).

    ``channel_mode='auto'`` infers, and raises ValueError when the input is
    ambiguous: a list of equal-length (n) arrays is values unless every one
    is a valid index list (then ambiguous); lists of other lengths are index
    lists; an (n, C) array or one float array is values; one integer/bool
    array is categories up to 64 distinct labels (ambiguous above); strings
    are categories. 'values', 'categories' and 'index_lists' force a reading.
    """
    if channel_mode not in _CHANNEL_MODES:
        raise ValueError(f"channel_mode must be one of {_CHANNEL_MODES}, got {channel_mode!r}")
    if channels is None:
        return 'single', None
    hint = "pass channel_mode='values', 'categories' or 'index_lists'"
    if isinstance(channels, (list, tuple)):
        if len(channels) == 0:
            # No channel at all: zero index lists (as before D13), not an ambiguity
            if channel_mode not in ('auto', 'index_lists'):
                raise ValueError(f"channels is an empty list; channel_mode={channel_mode!r} needs data")
            return 'idx_lists', []
        arrs = [np.asarray(a).reshape(-1) for a in channels]
        per_point = all(len(a) == n for a in arrs)
        mode = channel_mode
        if mode == 'auto':
            if not per_point:
                mode = 'index_lists'
            elif any(not np.issubdtype(a.dtype, np.integer) for a in arrs) or \
                    not all(_is_index_list(a, n) for a in arrs):
                mode = 'values'
            else:
                raise ValueError(f"channels is a list of {len(arrs)} integer arrays of one entry per point that "
                                 f"are also valid point-index lists; {hint}.")
        if mode == 'values':
            if not per_point:
                raise ValueError(f"channel_mode='values' needs one value per point ({n}) in every channel, "
                                 f"got lengths {[len(a) for a in arrs]}")
            return 'cont_multi', np.stack([a.astype(float) for a in arrs], axis=1)
        if mode == 'index_lists':
            lists = []
            for a in arrs:
                if a.size and not (np.issubdtype(a.dtype, np.integer) or np.all(a == np.round(a))):
                    raise ValueError("index lists must hold integer point indices")
                a = a.astype(int)
                if a.size and (a.min() < 0 or a.max() >= n):
                    raise ValueError(f"index lists must hold point indices in [0, {n}), got [{a.min()}, {a.max()}]")
                lists.append(a)
            return 'idx_lists', lists
        raise ValueError("channel_mode='categories' takes one label per point (an array), not a list")

    a = np.asarray(channels)
    if a.ndim == 2:
        if channel_mode not in ('auto', 'values'):
            raise ValueError(f"an (n_points, n_channels) array holds values; got channel_mode={channel_mode!r}")
        if a.shape[0] != n:
            raise ValueError(
                f"A 2D channels array must have shape (n_points, n_channels) = ({n}, C), got {a.shape}")
        return 'cont_multi', a.astype(float)
    a = a.reshape(-1)
    if len(a) != n:
        if channel_mode in ('auto', 'index_lists'):
            return _classify_scatter_channels([a], n, 'index_lists')
        raise ValueError(f"channels has {len(a)} entries for {n} points")
    numeric = np.issubdtype(a.dtype, np.number) or a.dtype == bool
    mode = channel_mode
    if mode == 'auto':
        if not numeric:
            mode = 'categories'
        elif np.issubdtype(a.dtype, np.integer) or a.dtype == bool:
            if len(np.unique(a)) > _MAX_AUTO_CATEGORIES:
                raise ValueError(f"channels has {len(np.unique(a))} distinct integer values: categories or "
                                 f"values (e.g. intensities)? {hint}.")
            mode = 'categories'
        else:
            mode = 'values'
    if mode == 'values':
        if not numeric:
            raise ValueError("channel_mode='values' needs numeric channels")
        return 'cont_single', a.astype(float)
    if mode == 'categories':
        labels, codes = np.unique(a, return_inverse=True)
        return 'ids', (codes.reshape(-1).astype(int), labels)
    return _classify_scatter_channels([a], n, 'index_lists')


def _filter_channels(mode, data, keep):
    """Keep the channel data of the points where ``keep`` (index lists are re-indexed)."""
    if keep is None or mode == 'single':
        return data
    if mode == 'idx_lists':
        new_index = np.cumsum(keep) - 1
        return [new_index[ix[keep[ix]]] for ix in data]
    if mode == 'ids':
        return data[0][keep], data[1]
    return data[keep]


def _finite_mask(X, Y, Z, warn=True):
    """Coordinates as 1D arrays, and the mask of points with finite coordinates (None if all are)."""
    X, Y, Z = (np.asarray(a).reshape(-1) for a in (X, Y, Z))
    if not (len(X) == len(Y) == len(Z)):
        raise ValueError(f"X, Y and Z must have the same length, got {len(X)}, {len(Y)}, {len(Z)}")
    keep = np.isfinite(X.astype(float)) & np.isfinite(Y.astype(float)) & np.isfinite(Z.astype(float))
    if keep.all():
        return X, Y, Z, None
    if warn:
        warnings.warn(f"Dropping {int((~keep).sum())} of {len(X)} points with non-finite coordinates.",
                      UserWarning, stacklevel=4)
    return X, Y, Z, keep


def _finite_points(X, Y, Z, channels=None):
    """
    Drop points with a non-finite coordinate (with a warning), together with
    their per-point channel values; index-list channels are re-indexed.
    """
    X, Y, Z = (np.asarray(a).reshape(-1) for a in (X, Y, Z))
    if not (len(X) == len(Y) == len(Z)):
        raise ValueError(f"X, Y and Z must have the same length, got {len(X)}, {len(Y)}, {len(Z)}")
    keep = np.isfinite(X.astype(float)) & np.isfinite(Y.astype(float)) & np.isfinite(Z.astype(float))
    if keep.all():
        return X, Y, Z, channels
    n_drop = int((~keep).sum())
    warnings.warn(f"Dropping {n_drop} of {len(X)} points with non-finite coordinates.",
                  UserWarning, stacklevel=3)
    N = len(X)
    new_index = np.cumsum(keep) - 1

    if channels is not None:
        if isinstance(channels, (list, tuple)):
            arrs = [np.asarray(a) for a in channels]
            if all(len(a) == N for a in arrs) and any(np.issubdtype(a.dtype, np.floating) for a in arrs):
                channels = [a[keep] for a in arrs]  # one value per point and channel
            else:
                channels = [new_index[ix[keep[ix]]] for ix in (np.asarray(i, dtype=int) for i in arrs)]
        else:
            channels = np.asarray(channels)[keep]
    return X[keep], Y[keep], Z[keep], channels


class TNIAScatterWidget(TNIAWidgetBase):
    """
    Interactive ortho-slab viewer of 3D points (see
    `show_zyx_max_scatter_interactive`, whose docstring lists every
    parameter). ``X_arr``, ``Y_arr``, ``Z_arr`` are coordinates in data
    units; ``pixel_sizes`` (Z, Y, X) converts them to µm.

    Changed (D10, 2026-11): ``slabs_position`` / ``slabs_thickness`` are
    physical (data units x pixel size), like the image viewer: the slab
    index is ``physical / pixel size - data minimum``; copy-kwargs emits the
    same physical values. The legacy ``x_s`` ... ``z_t`` kwargs (FutureWarning,
    D08) are now applied; they used to be ignored by the class.

    Changed (D13, 2026-11): new ``channel_mode='auto'|'values'|'categories'|
    'index_lists'``. In 'auto', ambiguous integer channels raise ValueError
    (one integer array with more than 64 distinct values, or equal-length
    integer lists that are also valid index lists); categories go through
    ``np.unique`` (negative and sparse labels kept, channels named after the
    labels, see ``category_labels``).

    Changed (D12, 2026-11): unknown keyword arguments raise TypeError and
    trait kwargs are applied; ``figsize=None`` is an automatic size from the
    physical extents in an 8-inch box (it was 10 x 10 inches).

    Changed (D14 / R3-09 / R2-23 / R3-04, 2026-11): in points mode the
    per-channel opacity multiplies ``alpha`` (0 hides the channel) and gamma
    applies to a single continuous channel (both were ignored); categorical
    channels (one colour per channel, points mode) expose only opacity in
    the GUI (``channel_controls``) and 'ids' has no histogram of ID values;
    a cleared vmin / vmax box means ``vmin_auto`` / ``vmax_auto`` (0, or
    the data minimum for negative data, and the data maximum; for categorical
    channels in density mode, the largest bin count of the full-volume
    panels), not the data minimum or the panel range of the current slab;
    vmin=None is the data minimum for negative channels (it was 0, which
    inverted their display range). See also `TNIASliceWidget` (display_dpi,
    exports, synced traits).
    """
    def __init__(
        self,
        X_arr,
        Y_arr,
        Z_arr,
        channels=None,
        pixel_sizes=None,
        render='points',
        bins=512,
        point_size=4,
        alpha=0.6,
        colormap=None,
        opacity=None,
        gamma=1,
        vmin=None,
        vmax=None,
        figsize=None,
        show_crosshair=True,
        sync_on_hover=True,
        scale_bar_show=True,
        scale_bar_fontsize_pt=None,
        subplot_bg=None,
        slabs_position=None,
        slabs_thickness=None,
        rotate_view=None,
        channel_labels=None,
        channel_label_fontsize_pt=None,
        blending=None,
        channel_mode='auto',
        **kwargs,
    ):
        self._check_trait_kwargs(kwargs)
        self.rotate_view = rotate_view
        self.channel_label_fontsize_pt = channel_label_fontsize_pt
        self._colormap_input = colormap
        self._subplot_bg_input = subplot_bg

        if channel_mode is None:
            channel_mode = 'auto'
        X_arr, Y_arr, Z_arr, keep = _finite_mask(X_arr, Y_arr, Z_arr)
        mode, ch_data = _classify_scatter_channels(channels, len(X_arr), channel_mode)
        if keep is not None:
            X_arr, Y_arr, Z_arr = X_arr[keep], Y_arr[keep], Z_arr[keep]
            ch_data = _filter_channels(mode, ch_data, keep)
        self.X_arr = X_arr
        self.Y_arr = Y_arr
        self.Z_arr = Z_arr

        (xmin, xmax), (ymin, ymax), (zmin, zmax) = (_int_bounds(a) for a in (X_arr, Y_arr, Z_arr))
        X_dim = int(np.ceil(xmax - xmin + 1))
        Y_dim = int(np.ceil(ymax - ymin + 1))
        Z_dim = int(np.ceil(zmax - zmin + 1))

        super().__init__(
            X_dim, Y_dim, Z_dim,
            show_crosshair=show_crosshair,
            sync_on_hover=sync_on_hover,
            scale_bar_show=scale_bar_show,
            scale_bar_fontsize_pt=scale_bar_fontsize_pt,
        )

        self.channels = channels
        (pz, py, px), self._pixel_sizes_given, self._length_unit = _viewer_pixel_sizes(pixel_sizes)
        self.sx = px
        self.sy = py
        self.sz = pz
        self.channel_labels_input = channel_labels
        self.render = render
        self.bins = bins
        self.point_size = point_size
        self.alpha = alpha
        if figsize is None:
            figsize = _scatter_auto_figsize((xmin, xmax), (ymin, ymax), (zmin, zmax), (pz, py, px),
                                            rotate_view, channel_labels is not None, channel_label_fontsize_pt)
        self.figsize = figsize

        self.xmin, self.ymin, self.zmin = xmin, ymin, zmin
        self.xmax, self.ymax, self.zmax = xmax, ymax, zmax

        # Precompute density bin helpers
        if isinstance(bins, (tuple, list)) and len(bins) == 2:
            bx, by = max(1, int(bins[0])), max(1, int(bins[1]))
        else:
            bx = by = max(1, int(bins))
        self.BX, self.BY = bx, by

        # Widget index i covers data [min + i - 0.5, min + i + 0.5)
        self._box_size = (xmax + 1 - xmin, ymax + 1 - ymin, zmax + 1 - zmin)
        Wx, Wy, Wz = self._box_size
        self._box_lo = (xmin - 0.5, ymin - 0.5, zmin - 0.5)
        self._box_centre_phys = ((xmin + xmax) / 2.0 * px, (ymin + ymax) / 2.0 * py, (zmin + zmax) / 2.0 * pz)
        bxs, bys = Wx / self.BX * px, Wy / self.BY * py
        self.BZ = int(np.clip(np.round(Wz * pz / min(bxs, bys)), 1, 4 * max(self.BX, self.BY)))
        self._bin_data = (Wx / self.BX, Wy / self.BY, Wz / self.BZ)
        self._bin_phys = (bxs, bys, Wz / self.BZ * pz)

        self.N = len(self.X_arr)
        self.mode = mode
        self.ch_ids = self.category_labels = None
        self.cont_single = self.cont_multi = self.idx_lists = None
        if mode == 'ids':
            self.ch_ids, self.category_labels = ch_data
        elif mode == 'cont_single':
            self.cont_single = ch_data
        elif mode == 'cont_multi':
            self.cont_multi = ch_data
        elif mode == 'idx_lists':
            self.idx_lists = ch_data

        if self.mode in ('single', 'cont_single'):
            self.C = 1
        elif self.mode == 'ids':
            self.C = max(1, len(self.category_labels))
        elif self.mode == 'idx_lists':
            self.C = len(self.idx_lists)
        else:
            self.C = self.cont_multi.shape[1]

        explicit_blend = _check_blending(blending)
        self._apply_scatter_colors(explicit_blend)
        resolved_blend = resolve_blending(self._composite_colors(), explicit_blend, stacklevel=3)
        if explicit_blend is None and resolved_blend == 'minimum' and self._colormap_input is None:
            self._apply_scatter_colors(resolved_blend)
        self.blending = resolved_blend
        self.subplot_bg = (
            ('white' if self.blending == 'minimum' else 'black')
            if self._subplot_bg_input is None
            else self._subplot_bg_input
        )

        def _channel_values(i):
            if self.mode == 'cont_single':
                return self.cont_single
            if self.mode == 'cont_multi':
                return self.cont_multi[:, i]
            return None

        def _resolve_vmin(val, n):
            lst = per_channel(val, n, 'vmin')
            res = []
            for i, x in enumerate(lst):
                if x is not None:
                    res.append(float(x))
                    continue
                vals = _channel_values(i)
                m = None if vals is None else _finite_min(vals)
                res.append(0.0 if m is None else min(0.0, m))
            return res

        def _resolve_vmax(val, n):
            lst = per_channel(val, n, 'vmax')
            res = []
            for i, x in enumerate(lst):
                if x is not None:
                    res.append(float(x))
                elif self.mode == 'cont_single':
                    m = _finite_max(self.cont_single)
                    res.append(1.0 if m is None else m)
                elif self.mode == 'cont_multi':
                    m = _finite_max(self.cont_multi[:, i])
                    res.append(1.0 if m is None else m)
                else:
                    res.append(1.0)
            return res

        self.vmin_list = _resolve_vmin(vmin, self.C)
        self.vmax_list = _resolve_vmax(vmax, self.C)
        self.vmin_auto = _resolve_vmin(None, self.C)
        self.vmax_auto = _resolve_vmax(None, self.C)
        if render == 'density' and self.mode in ('single', 'ids', 'idx_lists'):
            self.vmax_auto = [float(max(1, m)) for m in self._density_count_max()]
        self.gamma_list = per_channel(gamma, self.C, 'gamma', 1.0)
        self.opacity_list = per_channel(opacity, self.C, 'opacity', 1.0)
        categorical = self.mode in ('single', 'ids', 'idx_lists')
        self.channel_controls = (['opacity' if categorical and render != 'density' else 'all'] * self.C)

        if channel_labels is not None:
            self.channel_names = _pad_list(channel_labels, self.C, "Channel")
        else:
            self.channel_names = (
                [str(v) for v in self.category_labels]
                if self.mode == 'ids'
                else [f"Channel {i}" for i in range(self.C)]
            )
        self.channel_dtypes = ["float"] * self.C
        self.channel_colors = [_gui_channel_color(c, self.blending) for c in self._label_colors()]

        z_t_in, y_t_in, x_t_in = _parse_zyx_tuple_or_dict(slabs_thickness, default_val=None)
        z_s_in, y_s_in, x_s_in = _parse_zyx_tuple_or_dict(slabs_position, default_val=None)
        for axis, n, pos, half, step, lo, hi in (
            ('x', X_dim, x_s_in, x_t_in, px, xmin, xmax),
            ('y', Y_dim, y_s_in, y_t_in, py, ymin, ymax),
            ('z', Z_dim, z_s_in, z_t_in, pz, zmin, zmax),
        ):
            h = half / step if half is not None else max(1, n // 64)
            c = pos / step - lo if pos is not None else int((hi - lo) / 2)
            self._init_slab(axis, c, h)

        self._set_range_display((self.zmin, self.ymin, self.xmin))

        hists = []
        if self.mode == 'cont_single':
            hists.append(compute_histogram(self.cont_single))
        elif self.mode == 'cont_multi':
            for c in range(self.C):
                hists.append(compute_histogram(self.cont_multi[:, c]))
        while len(hists) < self.C:
            hists.append({'counts': [], 'bin_edges': []})
        self.histograms_data = hists

        self._init_observers()
        self._apply_trait_kwargs(kwargs)

    @property
    def _blend(self):
        """Effective blending mode (alias of synced ``self.blending``)."""
        return self.blending

    def _apply_scatter_colors(self, blending_mode):
        colormap = self._colormap_input
        if colormap is None:
            defaults = _DEFAULT_INVERTED_CHANNEL_COLORS if blending_mode == 'minimum' else _DEFAULT_CHANNEL_COLORS
            default_cols = list(defaults[:1] if self.C == 1 else defaults)
            while len(default_cols) < self.C:
                default_cols += default_cols
            self.colors_use = default_cols[:max(1, self.C)]
        else:
            if isinstance(colormap, str) or (isinstance(colormap, tuple) and mcolors.is_color_like(colormap)):
                raw = [colormap]
            elif isinstance(colormap, (list, tuple)):
                raw = list(colormap)
            else:
                raw = [colormap]
            self.colors_use = [channel_spec(c) for c in raw]

        if self.mode == 'ids' and len(self.colors_use) == 1 and is_colormap(self.colors_use[0]):
            cmap = matplotlib.colormaps[self.colors_use[0]]
            self.colors_rgb = [cmap(i / max(1, self.C - 1))[:3] for i in range(self.C)]
        else:
            self.colors_rgb = [matplotlib.colors.to_rgb(resolve_color(c)) for c in self.colors_use]

    def _on_blending_changed(self, change):
        """Refresh default palette and background theme when blending changes live."""
        self._apply_scatter_colors(self.blending)
        if self._subplot_bg_input is None:
            self.subplot_bg = 'white' if self.blending == 'minimum' else 'black'
        self.channel_colors = [_gui_channel_color(c, self.blending) for c in self._label_colors()]

    # Widget index 0 is the data minimum of each axis (``_copy_params_lines``)
    def _slab_origin(self):
        return (self.zmin, self.ymin, self.xmin)

    def _label_colors(self):
        """Colour of each channel as drawn (used for the channel labels)."""
        return [matplotlib.colors.to_hex(self.colors_rgb[i % len(self.colors_rgb)]) for i in range(self.C)]

    def _composite_colors(self):
        """One colour or colormap name per channel, as the compositor receives them.

        With fewer entries than channels (e.g. integer ids coloured by one
        colormap name) the per-channel colours sampled in __init__ are used,
        as points mode does.
        """
        if len(self.colors_use) >= self.C:
            return list(self.colors_use[:self.C])
        return self._label_colors()

    def _panel_geometry(self, plane):
        rot_z, rot_y, rot_x = _parse_rotate_view(self.rotate_view)
        if self.render == 'density':
            # Histogram panels, displayed from 0 (= data minimum) in physical units
            bxs, bys, bzs = self._bin_phys
            if plane == 'xy':
                return _PanelRotation((self.BY, self.BX), rot_z, bys, bxs)
            if plane == 'zy':
                return _PanelRotation((self.BY, self.BZ), rot_x, bys, bzs)
            if plane == 'xz':
                return _PanelRotation((self.BZ, self.BX), rot_y, bzs, bxs)
            return None
        # Points, displayed at their physical coordinates and rotated about the
        # centre of the data box
        cx, cy, cz = self._box_centre_phys
        if plane == 'xy':
            return _PointRotation(rot_z, cx, cy)
        if plane == 'zy':
            return _PointRotation(rot_x, cz, cy)
        if plane == 'xz':
            return _PointRotation(rot_y, cx, cz)
        return None

    def _phys_to_index(self, plane, phys_x, phys_y):
        # Widget index i covers data coordinates [min + i - 0.5, min + i + 0.5).
        g = self._panel_geometry(plane)
        if g is None:
            return None
        u, v = g.inverse(phys_x, phys_y)
        if self.render == 'density':
            ox, oy, oz = 0.0, 0.0, 0.0
        else:
            bx0, by0, bz0 = self._box_lo
            ox, oy, oz = bx0 * self.sx, by0 * self.sy, bz0 * self.sz
        if plane == 'xy':
            return {'x': int(np.floor((u - ox) / self.sx)), 'y': int(np.floor((v - oy) / self.sy))}
        if plane == 'zy':
            return {'z': int(np.floor((u - oz) / self.sz)), 'y': int(np.floor((v - oy) / self.sy))}
        return {'x': int(np.floor((u - ox) / self.sx)), 'z': int(np.floor((v - oz) / self.sz))}

    def _density_count_max(self):
        """Largest bin count per categorical channel over the full-volume XY, XZ and ZY density panels."""
        if self.mode == 'single':
            groups = [np.arange(self.N)]
        elif self.mode == 'ids':
            groups = [np.nonzero(self.ch_ids == c)[0] for c in range(self.C)]
        else:
            groups = self.idx_lists
        bx, by, bz = self._bin_data
        bx0, by0, bz0 = self._box_lo

        def _idx(v, lo, w, n):
            return np.clip(np.floor((v - lo) / w).astype(np.intp), 0, n - 1)

        out = []
        for idxs in groups:
            idxs = np.asarray(idxs, dtype=np.intp)
            if idxs.size == 0:
                out.append(0)
                continue
            xi = _idx(self.X_arr[idxs], bx0, bx, self.BX)
            yi = _idx(self.Y_arr[idxs], by0, by, self.BY)
            zi = _idx(self.Z_arr[idxs], bz0, bz, self.BZ)
            out.append(max(int(np.bincount(yi * self.BX + xi).max()),
                           int(np.bincount(zi * self.BX + xi).max()),
                           int(np.bincount(yi * self.BZ + zi).max())))
        return out

    def _render(self):
        # A cleared box ("") is the channel's automatic value (R3-04)
        vmin_resolved = [self.vmin_auto[i] if v == "" else float(v) for i, v in enumerate(self.vmin_list)]
        vmax_resolved = [self.vmax_auto[i] if v == "" else float(v) for i, v in enumerate(self.vmax_list)]
        gamma_resolved = [float(g) for g in self.gamma_list]
        opacity_resolved = [float(o) for o in self.opacity_list]

        # Translate widget relative coordinates (0..Dim) to data coordinates (min..max).
        # The slab [x0, x1] is inclusive in widget indices; index i covers data
        # [xmin + i - 0.5, xmin + i + 0.5), so points are selected with
        # x0 - 0.5 <= X < x1 + 0.5, the band the crosshairs draw.
        x0 = max(self.xmin, self.xmin + self.x_start)
        x1 = min(self.xmax, self.xmin + self.x_end)
        y0 = max(self.ymin, self.ymin + self.y_start)
        y1 = min(self.ymax, self.ymin + self.y_end)
        z0 = max(self.zmin, self.zmin + self.z_start)
        z1 = min(self.zmax, self.zmin + self.z_end)

        x_lims = (x0, x1)
        y_lims = (y0, y1)
        z_lims = (z0, z1)

        clipped = False
        if x0 > self.xmin + self.x_start or x1 < self.xmin + self.x_end: clipped = True
        if y0 > self.ymin + self.y_start or y1 < self.ymin + self.y_end: clipped = True
        if z0 > self.zmin + self.z_start or z1 < self.zmin + self.z_end: clipped = True

        if clipped:
            self.warning_msg = "⚠️ Projection clipped to data boundaries"
        else:
            self.warning_msg = ""

        def _slab_masks(Xi, Yi, Zi):
            mZ = (Zi >= z_lims[0] - 0.5) & (Zi < z_lims[1] + 0.5)
            mY = (Yi >= y_lims[0] - 0.5) & (Yi < y_lims[1] + 0.5)
            mX = (Xi >= x_lims[0] - 0.5) & (Xi < x_lims[1] + 0.5)
            return mZ, mY, mX

        rot_z, rot_y, rot_x = _parse_rotate_view(self.rotate_view)
        channel_labels = self.channel_names if self.channel_labels_input is not None else None
        sx, sy, sz = self.sx, self.sy, self.sz
        Wx, Wy, Wz = self._box_size
        widths = (Wx * sx, Wy * sy, Wz * sz)
        bx0, by0, bz0 = self._box_lo

        # Density Mode Logic
        if self.render == 'density':
            bx, by, bz = self._bin_data

            def _bin2d(cols, rows, col_lo, col_w, n_c, row_lo, row_w, n_r, w=None):
                # Counts per bin, or the per-bin maximum of w (NaN where empty),
                # so a bin's colour encodes the value as it does in points mode.
                ci = np.clip(np.floor((cols - col_lo) / col_w).astype(np.intp), 0, n_c - 1)
                ri = np.clip(np.floor((rows - row_lo) / row_w).astype(np.intp), 0, n_r - 1)
                flat = ri * n_c + ci
                if w is None:
                    out = np.bincount(flat, minlength=n_r * n_c).astype(float)
                else:
                    ok = np.isfinite(w)
                    out = np.full(n_r * n_c, -np.inf)
                    np.maximum.at(out, flat[ok], w[ok])
                    out[np.isneginf(out)] = np.nan
                return out.reshape(n_r, n_c)

            def _planes(Xi, Yi, Zi, w=None):
                mZ, mY, mX = _slab_masks(Xi, Yi, Zi)
                wz = None if w is None else w[mZ]
                wy = None if w is None else w[mY]
                wx = None if w is None else w[mX]
                Hxy = _bin2d(Xi[mZ], Yi[mZ], bx0, bx, self.BX, by0, by, self.BY, wz)
                Hxz = _bin2d(Xi[mY], Zi[mY], bx0, bx, self.BX, bz0, bz, self.BZ, wy)
                Hzy = _bin2d(Zi[mX], Yi[mX], bz0, bz, self.BZ, by0, by, self.BY, wx)
                return Hxy, Hxz, Hzy

            xy_list, xz_list, zy_list = [], [], []

            if self.mode in ('single', 'ids', 'idx_lists'):
                if self.mode == 'single':
                    idx_lists_local = [np.arange(self.N)]
                elif self.mode == 'ids':
                    idx_lists_local = [np.nonzero(self.ch_ids == c)[0] for c in range(self.C)]
                else:
                    idx_lists_local = self.idx_lists

                for idxs in idx_lists_local:
                    Hxy, Hxz, Hzy = _planes(self.X_arr[idxs], self.Y_arr[idxs], self.Z_arr[idxs])
                    xy_list.append(Hxy); xz_list.append(Hxz); zy_list.append(Hzy)

            elif self.mode == 'cont_single':
                Hxy, Hxz, Hzy = _planes(self.X_arr, self.Y_arr, self.Z_arr, self.cont_single)
                xy_list = [Hxy]; xz_list = [Hxz]; zy_list = [Hzy]

            else: # cont_multi
                for c in range(self.C):
                    Hxy, Hxz, Hzy = _planes(self.X_arr, self.Y_arr, self.Z_arr, self.cont_multi[:, c])
                    xy_list.append(Hxy); xz_list.append(Hxz); zy_list.append(Hzy)

            # One colour (or colormap) per channel, composited with the
            # viewers' blending rule (D04: it used to be additive here even
            # with colormap names, unlike the slice viewer).
            xy_rgb, xz_rgb, zy_rgb = _composite_planes(
                xy_list, xz_list, zy_list,
                vmin=vmin_resolved, vmax=vmax_resolved, gamma=gamma_resolved,
                colormap=self._composite_colors(), opacity=opacity_resolved, blending=self._blend,
                soft_clip=True,
            )

            # Each histogram bin is drawn with its physical size, so panels,
            # scale bar, crosshairs and hover all share the data's units.
            # Opacity is already baked into the composite.
            bxs, bys, bzs = self._bin_phys
            fig = show_zyx(
                xy_rgb, xz_rgb, zy_rgb,
                pixel_sizes={'Z': bzs, 'Y': bys, 'X': bxs, 'unit': self._length_unit},
                pixel_sizes_given=self._pixel_sizes_given,
                figsize=self.figsize, colormap=None,
                vmin=None, vmax=None, gamma=1, opacity=None, subplot_bg=self.subplot_bg,
                rotate_view=self.rotate_view, channel_labels=channel_labels,
                channel_label_fontsize_pt=self.channel_label_fontsize_pt,
                channel_label_colors=self._label_colors(),
                blending=self.blending, scale_bar_show=self.scale_bar_show,
                scale_bar_fontsize_pt=_scale_bar_fontsize(self.scale_bar_fontsize_pt),
            )

            if self.blending != 'minimum':  # the white theme keeps its white canvas
                fig.patch.set_alpha(0.0) # transparent figure bg
                fig.patch.set_facecolor("none")
            # Subplot facecolor is handled by show_zyx if subplot_bg is passed

            if self.show_crosshair:
                _draw_slab_crosshairs(
                    {'xy': fig.axXY, 'zy': fig.axZY, 'xz': fig.axXZ},
                    {plane: self._panel_geometry(plane) for plane in ('xy', 'zy', 'xz')},
                    x_edges=((x_lims[0] - self.xmin) * sx, (x_lims[1] + 1 - self.xmin) * sx),
                    y_edges=((y_lims[0] - self.ymin) * sy, (y_lims[1] + 1 - self.ymin) * sy),
                    z_edges=((z_lims[0] - self.zmin) * sz, (z_lims[1] + 1 - self.zmin) * sz),
                    widths=widths,
                )

            return fig

        else:
            # Points mode: points sit at their physical coordinates and are
            # rotated about the centre of the data box, in the same sense as
            # the image panels.
            geoms = {plane: self._panel_geometry(plane) for plane in ('xy', 'zy', 'xz')}
            cx, cy, cz = self._box_centre_phys

            # Physical extents of the rotated panels
            w_x_xy, w_y_xy = _rotated_extent(widths[0], widths[1], rot_z)
            w_x_xz, w_z_xz = _rotated_extent(widths[0], widths[2], rot_y)
            w_z_zy, w_y_zy = _rotated_extent(widths[2], widths[1], rot_x)

            figW, figH = self.figsize
            white_theme = self.blending == 'minimum'
            fig = _create_ortho_figure(
                (max(w_x_xy, w_x_xz), w_z_zy),
                (max(w_y_xy, w_y_zy), w_z_xz),
                (figW, figH),
                channel_labels=channel_labels,
                channel_label_colors=self._label_colors() if channel_labels is not None else None,
                channel_label_fontsize_pt=self.channel_label_fontsize_pt,
                subplot_bg=self.subplot_bg,
                white_theme=white_theme,
                bar_as_image=False,
                fig_facecolor='white' if white_theme else 'none',
            )
            axXY, axZY, axXZ = fig.axXY, fig.axZY, fig.axXZ

            def _scatter_planes(Xi, Yi, Zi, opacity=1.0, **kw):
                # Per-channel opacity multiplies the marker alpha; 0 hides
                # the channel, as in the image viewers (R3-09 / R2-23).
                alpha = self.alpha * float(opacity)
                if alpha <= 0:
                    return
                mZ, mY, mX = _slab_masks(Xi, Yi, Zi)

                def _sub(m):
                    return {k: (v[m] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(Xi) else v) for k, v in kw.items()}

                if mZ.any():
                    u, v = geoms['xy'].forward(Xi[mZ] * sx, Yi[mZ] * sy)
                    axXY.scatter(u, v, s=self.point_size, alpha=alpha, linewidths=0, **_sub(mZ))
                if mY.any():
                    u, v = geoms['xz'].forward(Xi[mY] * sx, Zi[mY] * sz)
                    axXZ.scatter(u, v, s=self.point_size, alpha=alpha, linewidths=0, **_sub(mY))
                if mX.any():
                    u, v = geoms['zy'].forward(Zi[mX] * sz, Yi[mX] * sy)
                    axZY.scatter(u, v, s=self.point_size, alpha=alpha, linewidths=0, **_sub(mX))

            if self.mode == 'cont_single':
                vals = self.cont_single
                c_use = self.colors_use[0]
                if is_colormap(c_use):
                    cmap = matplotlib.colormaps[c_use]
                elif self._blend == 'minimum':
                    cmap = white_to(resolve_color(c_use))
                else:
                    cmap = black_to(resolve_color(c_use))

                vmin_c, vmax_c = vmin_resolved[0], vmax_resolved[0]
                if vmin_c > vmax_c:
                    # Normalize raises for vmin > vmax (same rule as the slice viewer)
                    vmax_c = vmin_c + 1.0
                    self._warn_inverted_ranges([0])
                # gamma after the linear window, as in the image viewers
                # (Changed, R2-23: points mode ignored gamma)
                g = gamma_resolved[0]
                norm = (matplotlib.colors.Normalize(vmin=vmin_c, vmax=vmax_c) if g == 1.0
                        else PowerNorm(gamma=g, vmin=vmin_c, vmax=vmax_c, clip=True))
                _scatter_planes(self.X_arr, self.Y_arr, self.Z_arr, opacity=opacity_resolved[0],
                                c=vals, cmap=cmap, norm=norm)

            elif self.mode == 'cont_multi':
                if any(o > 0 for o in opacity_resolved):
                    cols = blend_colors(self.cont_multi, self.colors_use, vmin=vmin_resolved, vmax=vmax_resolved,
                                        gamma=gamma_resolved, soft_clip=True, blending=self._blend,
                                        opacity=opacity_resolved)
                    _scatter_planes(self.X_arr, self.Y_arr, self.Z_arr, c=cols)

            else:
                if self.mode == 'single':
                    idx_lists_local = [np.arange(self.N)]
                elif self.mode == 'ids':
                    idx_lists_local = [np.nonzero(self.ch_ids == c)[0] for c in range(self.C)]
                else:
                    idx_lists_local = self.idx_lists

                for c, idxs in enumerate(idx_lists_local):
                    if idxs.size == 0: continue
                    col = [self.colors_rgb[c % len(self.colors_rgb)]]
                    _scatter_planes(self.X_arr[idxs], self.Y_arr[idxs], self.Z_arr[idxs],
                                    opacity=opacity_resolved[c] if c < len(opacity_resolved) else 1.0, c=col)

            # Axis limits: the rotated data box, centred on the rotation centre
            axXY.set_xlim([cx - w_x_xy / 2, cx + w_x_xy / 2])
            axXY.set_ylim([cy + w_y_xy / 2, cy - w_y_xy / 2])

            axXZ.set_xlim([cx - w_x_xz / 2, cx + w_x_xz / 2])
            axXZ.set_ylim([cz + w_z_xz / 2, cz - w_z_xz / 2])

            axZY.set_xlim([cz - w_z_zy / 2, cz + w_z_zy / 2])
            axZY.set_ylim([cy + w_y_zy / 2, cy - w_y_zy / 2])

            if self.show_crosshair:
                _draw_slab_crosshairs(
                    {'xy': axXY, 'zy': axZY, 'xz': axXZ}, geoms,
                    x_edges=((x_lims[0] - 0.5) * sx, (x_lims[1] + 0.5) * sx),
                    y_edges=((y_lims[0] - 0.5) * sy, (y_lims[1] + 0.5) * sy),
                    z_edges=((z_lims[0] - 0.5) * sz, (z_lims[1] + 0.5) * sz),
                    widths=widths,
                    origin=(bx0 * sx, by0 * sy, bz0 * sz),
                )

            # Scale bar (kept opaque), measured against the drawn XY width
            fig.patch.set_alpha(1.0)
            if self.scale_bar_show:
                _add_scale_bar(axXY, w_x_xy, self._pixel_sizes_given, (figW, figH), unit=self._length_unit,
                               color='black' if self._blend == 'minimum' else 'white',
                               fontsize_pt=_scale_bar_fontsize(self.scale_bar_fontsize_pt))
            return fig



@_viewer_doc
def show_zyx_max_scatter_interactive(
    points,
    channels=None,
    pixel_sizes=None,
    render=None,
    bins=512,
    point_size=4,
    alpha=0.6,
    colormap=None,
    opacity=None,
    gamma=1,
    vmin=None,
    vmax=None,
    figsize=None,
    figsize_scale=1.0,
    show_crosshair=True,
    sync_on_hover=True,
    scale_bar_show=True,
    scale_bar_fontsize_pt=None,
    subplot_bg=None,
    slabs_position=None,
    slabs_thickness=None,
    rotate_view=None,
    channel_labels=None,
    channel_label_fontsize_pt=None,
    blending=None,
    channel_mode='auto',
    display_dpi=100,
):
    """
    Interactive ortho-slab viewer of a 3D point cloud (anywidget): the
    points inside each slab, projected onto the XY, XZ and ZY panels.

    Returns a `TNIAScatterWidget`.

    Parameters
    ----------
    points : (N, 3) or (3, N) array, or a tuple/list of 3 arrays
        Coordinates in (Z, Y, X) order, in data units: one unit is one voxel,
        so physical position = coordinate x pixel size. Points with a
        non-finite coordinate are dropped (with a warning).
    channels : array or list, optional
        How points are coloured (see ``channel_mode``).
    channel_mode : 'auto', 'values', 'categories' or 'index_lists'
        How ``channels`` is read. 'auto' (default) infers it and raises
        ValueError when the input is ambiguous.
    render : 'points', 'density' or None
        Scatter markers, or 2D histograms of the slab (``bins``); None picks
        'points' below 10,000 points.
    bins : int or (int, int)
        Density bins along X and Y (Z gets bins of about the same physical size).
    point_size : float
        Marker area in points^2 (matplotlib ``s``).
    alpha : float
        Marker transparency in points mode.
    subplot_bg : colour, optional
        Panel background; black, or white with blending='minimum'.
    vmin, vmax : float or per-channel list (values of the channels)
        For continuous channels; vmin defaults to 0, or the data minimum when
        the channel goes below 0, and vmax to the largest finite value.
    """
    (pz, py, px), _, _ = _viewer_pixel_sizes(pixel_sizes, warn=False)

    if isinstance(points, (tuple, list)) and len(points) == 3:
        Z, Y, X = points[0], points[1], points[2]
        X = np.asarray(X)
        Y = np.asarray(Y)
        Z = np.asarray(Z)
    else:
        points = np.asarray(points)
        if points.ndim == 2 and points.shape[1] == 3:
            Z, Y, X = points[:, 0], points[:, 1], points[:, 2]
        elif points.ndim == 2 and points.shape[0] == 3:
            Z, Y, X = points[0], points[1], points[2]
        elif points.ndim == 1 and len(points) == 3:
            Z, Y, X = points[0], points[1], points[2]
            X = np.asarray(X)
            Y = np.asarray(Y)
            Z = np.asarray(Z)
        else:
            raise ValueError("points must be an array of shape (N, 3) representing (Z, Y, X) or a tuple/list of 3 arrays (Z, Y, X).")

    Xf, Yf, Zf, keep = _finite_mask(X, Y, Z, warn=False)
    if keep is not None:
        Xf, Yf, Zf = Xf[keep], Yf[keep], Zf[keep]

    if render is None:
        render = 'points' if len(Xf) < 10000 else 'density'

    if figsize is None and figsize_scale != 1.0:
        figsize = _scatter_auto_figsize(_int_bounds(Xf), _int_bounds(Yf), _int_bounds(Zf), (pz, py, px),
                                        rotate_view, channel_labels is not None, channel_label_fontsize_pt)
    if figsize is not None and figsize_scale != 1.0:
        figsize = (figsize[0] * figsize_scale, figsize[1] * figsize_scale)

    w = TNIAScatterWidget(
        X, Y, Z,
        channels=channels, pixel_sizes=pixel_sizes, render=render, bins=bins,
        point_size=point_size, alpha=alpha, colormap=colormap, opacity=opacity,
        gamma=gamma, vmin=vmin, vmax=vmax, figsize=figsize, show_crosshair=show_crosshair, sync_on_hover=sync_on_hover, scale_bar_show=scale_bar_show, scale_bar_fontsize_pt=scale_bar_fontsize_pt,
        subplot_bg=subplot_bg,
        slabs_position=slabs_position, slabs_thickness=slabs_thickness,
        rotate_view=rotate_view, channel_labels=channel_labels, channel_label_fontsize_pt=channel_label_fontsize_pt,
        blending=blending, channel_mode=channel_mode, display_dpi=display_dpi,
    )
    w.X_arr_phys = w.X_arr * px
    w.Y_arr_phys = w.Y_arr * py
    w.Z_arr_phys = w.Z_arr * pz
    w.x_min_phys = w.xmin * px
    w.x_max_phys = w.xmax * px
    w.y_min_phys = w.ymin * py
    w.y_max_phys = w.ymax * py
    w.z_min_phys = w.zmin * pz
    w.z_max_phys = w.zmax * pz
    return w

