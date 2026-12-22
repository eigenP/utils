# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "matplotlib",
#     "numpy",
#     "scipy",
# ]
# ///
"""Static orthogonal rendering, compositing, physical rotation, and histograms.

Internal module backing :mod:`eigenp_utils.tnia_plotting_anywidgets` and the
interactive ortho widgets. Also used by :mod:`eigenp_utils.label_annotator` to
unpack ``xarray.DataArray`` inputs without importing widget classes.
"""

import io
import logging
import os
import pathlib
import sys
import warnings

import matplotlib
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, to_rgb
from matplotlib.figure import Figure
import numpy as np
from scipy import ndimage as ndi

_log = logging.getLogger("eigenp_utils.tnia_plotting_anywidgets")

def _safe_float(v):
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        # Handle zero-dimensional numpy arrays like np.array(1.5)
        if hasattr(v, 'size') and v.size == 1 and hasattr(v, 'item'):
            return float(v.item())
        raise ValueError(f"Could not convert {v} to float")

def _parse_zyx_tuple_or_dict(val, default_val=None, warn=True):
    """
    Parse a (Z, Y, X) tuple/list or a {'Z', 'Y', 'X'} dict into three floats.

    Used for slab positions / thicknesses (0 is valid there, nothing is
    validated). Pixel sizes go through `_viewer_pixel_sizes` (the shared
    parser: units, validation, missing-Z rule).

    Missing or None entries (e.g. an uncalibrated axis from
    ``image_io.get_tiff_voxel_size``) become ``default_val``; a warning names
    the axis when a non-None default is substituted (unless ``warn`` is False,
    for callers that pass ``val`` on to a parser that will warn).
    """
    if val is None:
        return (default_val, default_val, default_val)
    if isinstance(val, dict):
        raw = (val.get('Z'), val.get('Y'), val.get('X'))
    else:
        try:
            raw = tuple(val)
        except TypeError:
            raw = ()
        if len(raw) != 3:
            raise ValueError(f"Expected dict with 'Z','Y','X' keys or a 3-element tuple/list, got {val}")

    out = []
    for axis, v in zip('ZYX', raw):
        if v is None:
            if default_val is not None and warn:
                warnings.warn(
                    f"No value for axis {axis} in {val!r}; using {default_val}.",
                    UserWarning, stacklevel=3,
                )
            out.append(default_val)
        else:
            out.append(_safe_float(v))
    return tuple(out)


try:
    from . import _conventions as _conv
except ImportError:  # run as a standalone script: load _conventions.py from next to this file
    import importlib.util as _ilu
    import sys as _sys

    _spec = _ilu.spec_from_file_location(
        "_eigenp_conventions", pathlib.Path(__file__).resolve().with_name("_conventions.py"))
    _conv = _ilu.module_from_spec(_spec)
    _sys.modules.setdefault("_eigenp_conventions", _conv)
    _spec.loader.exec_module(_conv)

PALETTE, PALETTE_MINIMUM, UM = _conv.PALETTE, _conv.PALETTE_MINIMUM, _conv.UM
channel_spec, channel_colormap, _conv_color_hex = _conv.channel_spec, _conv.channel_colormap, _conv.channel_color_hex
default_colors, default_display_range, per_channel = _conv.default_colors, _conv.default_display_range, _conv.per_channel
format_length, is_length_unit, is_pixel_unit, to_um = _conv.format_length, _conv.is_length_unit, _conv.is_pixel_unit, _conv.to_um
resolve_blending, resolve_pixel_sizes, sample_values = _conv.resolve_blending, _conv.resolve_pixel_sizes, _conv.sample_values
_robust_max, _check_blending = _conv._robust_max, _conv._check_blending


class _UncalibratedXYPixelSizes(dict):
    """Parsed pixel sizes whose X and Y fell back to 1.0 (a widget passes these on to keep a given Z step)."""


def _viewer_pixel_sizes(pixel_sizes, warn=True):
    """
    Pixel sizes of the ortho viewers: ``((pz, py, px), xy_calibrated, unit)``.

    Parsed by the package's shared parser (``_conventions.resolve_pixel_sizes``):
    a dict (keys case-insensitive, optional 'unit'), a (Z, Y, X) sequence, or
    None. Known length units are converted to µm, so ``unit`` is None (µm) or
    an unknown unit shown as given. A missing Z with known X and Y takes the
    finest of them (with a warning); other missing axes are drawn with size 1
    (pixel units) and warn, naming the axis. ``xy_calibrated`` is whether X and
    Y were given: only then is the scale bar labelled in physical units, else
    in pixels ('px'). A pixel unit ('pixel', 'px', ImageJ's uncalibrated
    unit) means uncalibrated: sizes 1 and a 'px' bar, without a warning.
    Scalars are rejected (the viewers take a Z, Y, X triple), as are
    non-finite and non-positive sizes.
    """
    if pixel_sizes is None:
        return (1.0, 1.0, 1.0), False, None
    if isinstance(pixel_sizes, _UncalibratedXYPixelSizes):
        return (float(pixel_sizes['Z']), float(pixel_sizes['Y']), float(pixel_sizes['X'])), False, None
    if not isinstance(pixel_sizes, dict) and np.ndim(pixel_sizes) == 0:
        raise ValueError(f"pixel_sizes must be a dict or a (Z, Y, X) sequence, got {pixel_sizes!r}")
    values, calibrated, unit = resolve_pixel_sizes(pixel_sizes, 3, warn=warn, stacklevel=3)
    missing = [a for a, v in zip('ZYX', values) if v is None]
    in_pixels = isinstance(pixel_sizes, dict) and any(
        str(k).upper() == 'UNIT' and is_pixel_unit(v) for k, v in pixel_sizes.items())
    if missing and warn and not in_pixels:
        warnings.warn(
            f"No value for axis {', '.join(missing)} in pixel_sizes; using 1.0 (pixel units).",
            UserWarning, stacklevel=3,
        )
    sizes = tuple(1.0 if v is None else float(v) for v in values)
    return sizes, bool(calibrated[1] and calibrated[2]), (None if unit == UM else unit)


def _xy_pixel_sizes_given(pixel_sizes):
    """Whether ``pixel_sizes`` gives the X and Y sizes, so the scale bar is labelled physically."""
    return _viewer_pixel_sizes(pixel_sizes, warn=False)[1]


def _length_unit(pixel_sizes):
    """The unit of the parsed sizes: None for µm (known units are converted), else an unknown unit."""
    return _viewer_pixel_sizes(pixel_sizes, warn=False)[2]



def _new_figure(**kwargs):
    """A ``matplotlib.figure.Figure`` with an Agg canvas, not registered with pyplot (D05)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(**kwargs)
    FigureCanvasAgg(fig)
    return fig


def _pyplot_fignums():
    """Numbers of the open pyplot figures, without importing pyplot (empty if it was never imported)."""
    plt = sys.modules.get('matplotlib.pyplot')
    return set(plt.get_fignums()) if plt is not None else set()


def _close_pyplot_figures(nums):
    plt = sys.modules.get('matplotlib.pyplot')
    for num in nums if plt is not None else ():
        plt.close(num)



class _PanelRotation:
    """
    Geometry of one rotated 2D panel, shared by the image resampling, the
    crosshairs and the click/hover inverse so all three agree exactly.

    A panel of ``shape`` (H, W) with pixel sizes ``(s_h, s_w)`` is displayed
    with pixel (r, c) centred at physical ``((c + 0.5) * s_w, (r + 0.5) * s_h)``.
    Rotation happens in physical space, counter-clockwise on screen (y down),
    about the centre of the panel. The rotated canvas has isotropic pixels of
    size ``p``; for isotropic input ``p`` equals the input pixel size and the
    result is identical to ``skimage.transform.rotate(resize=True)``.
    """

    def __init__(self, shape, angle_deg, s_h=1.0, s_w=1.0):
        H, W = int(shape[0]), int(shape[1])
        s_h, s_w = float(s_h), float(s_w)
        self.angle = float(angle_deg) if angle_deg else 0.0
        self.in_shape = (H, W)
        self.cx, self.cy = W * s_w / 2.0, H * s_h / 2.0
        if self.angle == 0.0:
            self.out_shape = (H, W)
            self.p_out = (s_h, s_w)
            return
        theta = np.deg2rad(self.angle)
        self.c, self.s = c, s = np.cos(theta), np.sin(theta)

        if s_h == s_w:
            # skimage's canvas: the rotated outermost pixel centres plus one pixel
            p = s_h
            hx, hy = (W - 1) / 2.0 * s_w, (H - 1) / 2.0 * s_h
            dx = np.array([-hx, -hx, hx, hx])
            dy = np.array([-hy, hy, hy, -hy])
            rx, ry = c * dx + s * dy, -s * dx + c * dy
            minx, miny = rx.min(), ry.min()
            self.out_shape = (int(np.around((ry.max() - miny) / p + 1)), int(np.around((rx.max() - minx) / p + 1)))
        else:
            # Anisotropic: resample onto the finer pixel size, capped at ~4x the
            # input pixel count, on a canvas holding the whole rotated physical box.
            ex = abs(c) * W * s_w + abs(s) * H * s_h
            ey = abs(s) * W * s_w + abs(c) * H * s_h
            p = max(min(s_h, s_w), np.sqrt(ex * ey / max(4 * H * W, 512 * 512)))
            out_w = max(1, int(np.ceil(ex / p - 1e-6)))
            out_h = max(1, int(np.ceil(ey / p - 1e-6)))
            self.out_shape = (out_h, out_w)
            minx, miny = -(out_w - 1) * p / 2.0, -(out_h - 1) * p / 2.0
        self.p_out = (p, p)
        # Output pixel (r, c) is centred at rotated offset (minx + c p, miny + r p)
        # from the panel centre, i.e. displayed at ((c + 0.5) p, (r + 0.5) p).
        self.offx, self.offy = 0.5 * p - minx, 0.5 * p - miny

        # Inverse map in (row, col) index order: input = M @ output + offset
        self.M = np.array([[c * p / s_h, s * p / s_h],
                           [-s * p / s_w, c * p / s_w]])
        self.offset = np.array([(s * minx + c * miny + self.cy) / s_h - 0.5,
                                (c * minx - s * miny + self.cx) / s_w - 0.5])

    def forward(self, x, y):
        """Unrotated physical (x, y) -> displayed physical (x, y)."""
        if self.angle == 0.0:
            return x, y
        dx, dy = np.asarray(x) - self.cx, np.asarray(y) - self.cy
        return (self.c * dx + self.s * dy + self.offx,
                -self.s * dx + self.c * dy + self.offy)

    def inverse(self, x, y):
        """Displayed physical (x, y) -> unrotated physical (x, y)."""
        if self.angle == 0.0:
            return x, y
        dx, dy = np.asarray(x) - self.offx, np.asarray(y) - self.offy
        return (self.c * dx - self.s * dy + self.cx,
                self.s * dx + self.c * dy + self.cy)

    def warp(self, image, order=3, cval=0.0):
        """Resample a 2D or channels-last image onto the rotated canvas.

        The corners outside the input are filled with ``cval``; ``cval=nan``
        marks them as missing (the viewers then show the panel background).
        """
        image = np.asarray(image)
        if self.angle == 0.0:
            return image
        if not np.issubdtype(image.dtype, np.floating):
            image = image.astype(np.float64)
        nan_fill = cval is not None and np.isnan(cval)
        if nan_fill:
            cval = 0.0

        def _warp(plane):
            finite = np.isfinite(plane)
            all_finite = finite.all()
            src = plane if all_finite else np.where(finite, plane, 0.0)
            out = ndi.affine_transform(src, self.M, offset=self.offset, output_shape=self.out_shape,
                                       order=order, mode='grid-constant', cval=cval)
            if order > 1 and src.size:
                lo, hi = (src.min(), src.max()) if nan_fill else (min(src.min(), cval), max(src.max(), cval))
                out = np.clip(out, lo, hi)
            if nan_fill:
                inside = ndi.affine_transform(np.ones(src.shape), self.M, offset=self.offset,
                                              output_shape=self.out_shape, order=1,
                                              mode='grid-constant', cval=0.0)
                out[inside < 0.5] = np.nan
            if not all_finite:
                # Keep non-finite pixels local instead of letting the spline
                # spread one NaN over the whole panel.
                bad = ndi.affine_transform((~finite).astype(np.float64), self.M, offset=self.offset,
                                           output_shape=self.out_shape, order=1,
                                           mode='grid-constant', cval=0.0)
                out[bad > 0.5] = np.nan
            return out

        if image.ndim == 2:
            return _warp(image)
        return np.stack([_warp(image[..., k]) for k in range(image.shape[-1])], axis=-1)


def _rotate_expand(image, angle_deg, order=3, pixel_size=None):
    """
    Rotate a 2D (H, W) or channels-last (H, W, C) image counter-clockwise by
    ``angle_deg`` about its centre, expanding the canvas to fit the result.

    Pure scipy replacement for
    ``skimage.transform.rotate(image, angle_deg, resize=True, order=order, preserve_range=True)``:
    same output shape, rotation centre ``((W - 1) / 2, (H - 1) / 2)``, zero fill
    and clipping of spline overshoot to the input range. Non-finite pixels stay
    local (NaN in the output) instead of spreading through the spline.

    ``pixel_size=(s_h, s_w)`` rotates in physical space instead; the output then
    has isotropic pixels (see ``_PanelRotation``).

    Kept as the skimage-equivalence test oracle (the viewers use
    ``_PanelRotation`` directly).
    """
    s_h, s_w = (1.0, 1.0) if pixel_size is None else pixel_size
    return _PanelRotation(np.shape(image)[:2], angle_deg, s_h, s_w).warp(image, order=order)


class _PointRotation:
    """Rotation of scatter points about (cx, cy); same interface as ``_PanelRotation``."""

    def __init__(self, angle_deg, cx, cy):
        self.angle, self.cx, self.cy = float(angle_deg or 0.0), cx, cy

    def forward(self, x, y):
        return _rotate_points_2d(x, y, self.angle, self.cx, self.cy)

    def inverse(self, x, y):
        return _rotate_points_2d(x, y, -self.angle, self.cx, self.cy)


def _rotate_points_2d(px, py, angle_deg, cx, cy):
    """Rotate points about (cx, cy) with the same on-screen sense as ``_rotate_expand``."""
    if angle_deg == 0:
        return px, py
    theta = np.radians(angle_deg)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    rx = cos_t * (px - cx) + sin_t * (py - cy) + cx
    ry = -sin_t * (px - cx) + cos_t * (py - cy) + cy
    return rx, ry


def _get_rotated_line(x0, y0, x1, y1, angle_deg, orig_dim_w, orig_dim_h, s_w, s_h):
    """
    Transforms a 2D line segment (x0,y0)->(x1,y1) in physical space through 2D rotation.

    Kept as a test oracle (``_PanelRotation.forward`` on two points); the
    viewers use ``_PanelRotation`` directly.
    """
    if angle_deg == 0.0 or angle_deg is None:
        return [x0, x1], [y0, y1]
    g = _PanelRotation((orig_dim_h, orig_dim_w), angle_deg, s_h, s_w)
    rx, ry = g.forward(np.array([x0, x1], dtype=float), np.array([y0, y1], dtype=float))
    return [float(rx[0]), float(rx[1])], [float(ry[0]), float(ry[1])]


def _parse_rotate_view(val):
    """rotate_view -> (rot_z, rot_y, rot_x) in degrees (XY, XZ and ZY panels)."""
    if val is None:
        return 0.0, 0.0, 0.0
    if isinstance(val, (int, float)):
        return float(val), 0.0, 0.0
    try:
        val_list = list(val)
        if len(val_list) == 3:
            return float(val_list[0]), float(val_list[1]), float(val_list[2])
    except TypeError:
        pass
    raise ValueError(f"rotate_view must be a float or a tuple of 3 floats (Z, Y, X), got {val}")


# The package palette (_conventions.PALETTE), shared with LabelAnnotator.
_DEFAULT_CHANNEL_COLORS = PALETTE
# With blending='minimum' each channel runs from white (low) to its colour (high),
# so the defaults are the complements of the additive defaults ("inks" on paper):
# the composite then looks like an inverted additive composite.
_DEFAULT_INVERTED_CHANNEL_COLORS = PALETTE_MINIMUM

# Channel compositing modes (napari names; 'add'/'max'/'min' accepted as aliases):
# _conventions.BLENDING_MODES, validated by _conventions._check_blending.
# Slab projections (napari's volume rendering modes, applied along the view axis).
_PROJECTIONS = ('mip', 'minip', 'average', 'attenuated_mip')


def _check_projection(projection, attenuation=0.05):
    """Canonical projection name ('mip' for None) after validating ``attenuation``."""
    p = 'mip' if projection is None else projection
    if p not in _PROJECTIONS:
        raise ValueError(f"projection must be one of {_PROJECTIONS} (or None), got {projection!r}")
    if not (np.isfinite(attenuation) and attenuation >= 0):
        raise ValueError(f"attenuation must be a finite number >= 0, got {attenuation!r}")
    return p


def _channel_colormaps(colormap, n, blending=None):
    """
    Normalise a per-channel colormap argument to a list of length ``n``.

    A single string or colour tuple applies to the first channel; missing
    entries are filled with the default channel colours not already used
    (the inverted defaults for ``blending='minimum'``).
    """
    return default_colors(colormap, n, blending)


def _channel_specs(colormap, n, blending=None):
    """`_channel_colormaps` as canonical strings (registered Colormap instances -> names, tuples -> hex)."""
    return [channel_spec(c) for c in _channel_colormaps(colormap, n, blending)]


#: Public name of `_conventions.is_colormap_name`: True if ``c`` is a string
#: naming a registered matplotlib colormap.
is_colormap = _conv.is_colormap_name

_GUI_MAX_LUMA = 0.45


def _gui_channel_color(c, blending=None):
    """
    Colour of a channel's row header, histogram and slider in the (white) GUI.

    The channel's colour (a colormap's end colour) is scaled towards black
    just enough to bring its luma down to 0.45 (contrast >= 4.5:1 on white),
    which keeps its hue: yellow becomes olive, lime a darker green, white a
    neutral grey (``#737373``). Colours already that dark (black, blue, red,
    navy, ...) are unchanged, so they stay distinct. ``blending`` is accepted
    for compatibility; every mode uses the same rule.

    Changed (2026-12): the GUI is always white again. Under the dark theme
    of D14 / R3-10 (2026-11) colours were instead lifted towards white to a
    luma of at least 0.45; before D14 they were darkened to 75%, and under
    'minimum' blending every dark ink became the same '#9e9e9e'.
    """
    col = resolve_color(c)
    try:
        rgb = np.asarray(mcolors.to_rgb(col), dtype=float)
    except (ValueError, TypeError):
        return col
    luma = float(rgb @ [0.2126, 0.7152, 0.0722])
    if luma > _GUI_MAX_LUMA:
        rgb = rgb * (_GUI_MAX_LUMA / luma)  # luma is linear in rgb: exactly 0.45
    return mcolors.to_hex(np.clip(rgb, 0.0, 1.0))


def get_gui_channel_color(c):
    """
    Darkens a given color to improve contrast for GUI elements like channel labels and histograms.
    Converts color to RGB, multiplies by 0.75, and returns a hex string.
    """
    try:
        rgb = mcolors.to_rgb(resolve_color(c))
        darkened_rgb = tuple(val * 0.75 for val in rgb)
        return mcolors.to_hex(darkened_rgb)
    except (ValueError, TypeError):
        return resolve_color(c)

def resolve_color(c):
    """
    Attempts to resolve a string to a valid matplotlib color.
    If it is a valid colormap name, it returns the final color (at 1.0) of that colormap.

    Colormap names win over CSS colour names ('gray' gives white; 'pink'
    warns). A registered Colormap instance (e.g. ``eigenp_utils.i_blue``)
    gives its end colour; an unregistered one raises TypeError. Other strings
    and colour tuples are returned unchanged.

    Changed (D03, 2026-11): registered Colormap instances are accepted (they
    used to raise TypeError).
    """
    if isinstance(c, mcolors.Colormap):
        c = channel_spec(c)  # registered -> its name; unregistered -> TypeError

    if not isinstance(c, str):
        return c

    if is_colormap(c):
        return _conv_color_hex(c)  # end colour; warns for 'pink'

    try:
        # Check if it's already a valid color name or hex
        to_rgb(c)
        return c
    except ValueError:
        pass

    return c

def _join_docs(doc, extra):
    """A docstring followed by a shared section, both dedented (consistent on every Python version)."""
    import inspect
    return inspect.cleandoc(doc or '') + '\n\n' + inspect.cleandoc(extra) + '\n'


def _static_doc(func):
    """Append the input forms and display keywords shared by the static wrappers to a docstring."""
    func.__doc__ = _join_docs(func.__doc__, _STATIC_DOC)
    return func


_STATIC_DOC = """
    Input (every static wrapper): a ZYX (or YX) array, a list or tuple of
    them (one per channel), an ndarray with a channel axis named by
    ``channel_axis`` (e.g. ``channel_axis=0`` for CZYX; a 4D array without it
    raises ValueError rather than guessing between CZYX and TZYX), or an
    ``xarray.DataArray`` with C/Z/Y/X dims (other dims of size 1), whose
    ``C`` coordinate, ``color`` coordinate and calibrated coordinates give
    the default ``channel_labels``, ``colormap`` and ``pixel_sizes``.

    Display keyword arguments, shared by every static wrapper (see
    `show_zyx`): ``pixel_sizes`` ((Z, Y, X) or dict, converted to µm),
    ``figsize`` (inches; None, the default, sizes the figure from the
    physical extents to fit a 10-inch box), ``colormap`` (per channel), ``vmin`` / ``vmax`` /
    ``gamma`` / ``opacity`` (scalar or per channel; None takes the default
    display range of the whole volume), ``blending``, ``rotate_view``
    (degrees), ``channel_labels``, ``channel_label_fontsize_pt``,
    ``scale_bar_show``, ``scale_bar_fontsize_pt``, ``subplot_bg``,
    ``use_plt``.
    Projecting wrappers also take ``projection`` / ``attenuation``.

    Changed (D12, 2026-11): every static wrapper takes the same display
    keywords and input forms (DataArrays, tuples, ``channel_axis``, 2D
    images); they used to differ per wrapper and reject DataArrays.
    ``figsize`` defaults to None (automatic from the physical extents; it
    was a fixed 10 x 10, mostly empty for elongated volumes), and the
    automatic font size of labels and scale bar is 3% of the figure width
    (two formulas used 3.5% and 3% of the height).
"""


# Copyright tnia 2021 - BSD License
@_static_doc
def show_zyx_slice(image_to_show, x, y, z, pixel_sizes=None, figsize=None, colormap=None, vmin = None, vmax=None, gamma = 1, use_plt=False, opacity=None, scale_bar_show=True, scale_bar_fontsize_pt=None,
                   *, blending=None, rotate_view=None, channel_labels=None, channel_label_fontsize_pt=None,
                   subplot_bg=None, channel_axis=None):
    """ extracts xy, xz, and zy slices at x, y, z of a 3D image and plots them

    Args:
        image_to_show: image to plot (see the input forms below)
        x (int): x index of the ZY slice
        y (int): y index of the XZ slice
        z (int): z index of the XY slice
        vmin, vmax (float, optional): display range; a bound left as None
            takes the default display range of the whole volume
            (`_conventions.default_display_range`: 0 or the negative data
            minimum, and the robust 99.99th percentile).

    Changed (D02, 2026-11): the default range is computed on the volume (it
    used to be the min/max of the three slices). Changed (D05, 2026-11):
    ``use_plt`` defaults to False (a plain Figure, not registered with pyplot).
    """
    im, colormap, channel_labels, pixel_sizes = _ortho_input(
        image_to_show, colormap, channel_labels, pixel_sizes, channel_axis)

    def _slices(v):
        return v[z, :, :], v[:, y, :], np.flip(np.rot90(v[:, :, x], 1), 0)

    if isinstance(im, list):
        planes = [_slices(v) for v in im]
        slice_xy, slice_xz, slice_zy = ([p[k] for p in planes] for k in range(3))
        vmin, vmax = _channels_display_range(im, vmin, vmax)
    else:
        slice_xy, slice_xz, slice_zy = _slices(im)
        vmin, vmax = _volume_display_range(im, vmin, vmax)

    return show_zyx(slice_xy, slice_xz, slice_zy, pixel_sizes=pixel_sizes, figsize=figsize, colormap=colormap,
                    vmax=vmax, vmin=vmin, gamma=gamma, use_plt=use_plt, opacity=opacity, subplot_bg=subplot_bg,
                    rotate_view=rotate_view, channel_labels=channel_labels,
                    channel_label_fontsize_pt=channel_label_fontsize_pt, blending=blending,
                    scale_bar_show=scale_bar_show, scale_bar_fontsize_pt=scale_bar_fontsize_pt)


# Copyright tnia 2021 - BSD License
@_static_doc
def show_zyx_max(image_to_show, pixel_sizes=None, figsize=None, colormap=None, vmin = None, vmax=None, gamma = 1, opacity = None, blending=None, projection=None, attenuation=0.05, scale_bar_show=True, scale_bar_fontsize_pt=None,
                 *, rotate_view=None, channel_labels=None, channel_label_fontsize_pt=None, subplot_bg=None,
                 use_plt=False, channel_axis=None):
    """ plots max xy, xz, and zy projections of a 3D image (the whole volume)

    Args:
        image_to_show: image to plot (see the input forms below)
        projection, attenuation: see `show_zyx_projection_slabs`.
    """
    return show_zyx_projection_slabs(
        image_to_show, None, None, None, pixel_sizes=pixel_sizes, figsize=figsize, projector=None,
        colormap=colormap, vmax=vmax, vmin=vmin, gamma=gamma, opacity=opacity, blending=blending,
        projection=projection, attenuation=attenuation, scale_bar_show=scale_bar_show,
        scale_bar_fontsize_pt=scale_bar_fontsize_pt, rotate_view=rotate_view, channel_labels=channel_labels,
        channel_label_fontsize_pt=channel_label_fontsize_pt, subplot_bg=subplot_bg, use_plt=use_plt,
        channel_axis=channel_axis)


@_static_doc
def show_zyx_projection(image_to_show, pixel_sizes=None, figsize=None, projector=None, colormap=None, vmin = None, vmax=None, gamma = 1, opacity = None, blending=None, projection=None, attenuation=0.05, scale_bar_show=True, scale_bar_fontsize_pt=None,
                        *, rotate_view=None, channel_labels=None, channel_label_fontsize_pt=None, subplot_bg=None,
                        use_plt=False, channel_axis=None):
    """ generates xy, xz, and zy projections of a 3D image (the whole volume) and plots them

    Args:
        image_to_show: image to plot (see the input forms below)
        projector: function ``f(volume, axis)`` to project with; None (default)
            is the maximum ignoring NaN voxels, like ``projection='mip'``.
        projection, attenuation: see `show_zyx_projection_slabs`.
    """
    return show_zyx_projection_slabs(
        image_to_show, None, None, None, pixel_sizes=pixel_sizes, figsize=figsize, projector=projector,
        colormap=colormap, vmax=vmax, vmin=vmin, gamma=gamma, opacity=opacity, blending=blending,
        projection=projection, attenuation=attenuation, scale_bar_show=scale_bar_show,
        scale_bar_fontsize_pt=scale_bar_fontsize_pt, rotate_view=rotate_view, channel_labels=channel_labels,
        channel_label_fontsize_pt=channel_label_fontsize_pt, subplot_bg=subplot_bg, use_plt=use_plt,
        channel_axis=channel_axis)

# Copyright tnia 2021 - BSD License
def _draw_channel_label_bar(axLabels, fontsize_pt, as_image=False, x_ref=None):
    """Grey bar under the channel labels, exactly as wide as the XY panel.

    ``axLabels`` has the same x-position and width as the XY axes, so the bar
    spans axes x in [0, 1]. (A plotted line overshoots both ends by half its
    width because of matplotlib's default 'projecting' cap style.)

    The bar must also go through the same pixel rounding as what fills the XY
    panel: Agg places an image at ``x0 + ceil(width)`` but snaps a patch to the
    nearest pixel edges. ``as_image=True`` draws the bar as a 1x1 image (for
    panels filled by ``imshow``); otherwise it is a snapped rectangle (for
    panels whose frame is the axes background patch, e.g. the scatter viewer).

    ``x_ref`` (the XY axes) supplies the bar's x transform. Its final,
    aspect-adjusted position can differ from ``axLabels`` in the last bits, and
    when the panel edge falls on a half pixel (0.05 in at 150 dpi) that flips
    the rounding by a whole pixel on some platforms (Pyodide). Going through
    ``x_ref.transAxes`` gives x coordinates bit-identical to the panel's.
    """
    from matplotlib.transforms import blended_transform_factory
    x_ax = axLabels if x_ref is None else x_ref
    trans = blended_transform_factory(x_ax.transAxes, axLabels.transAxes)
    # An image bar spans the XY data limits through the XY data transform,
    # read at draw time, so both of its edges match an imshow panel whose
    # extent equals the limits bit for bit.
    data_trans = blended_transform_factory(x_ax.transData, axLabels.transAxes)
    thickness_in = max(1.0, fontsize_pt * 0.15) / 72.0
    ax_h_in = axLabels.get_position().height * axLabels.figure.get_figheight()
    h = thickness_in / ax_h_in  # thickness in axes fraction, centred on y = 0
    grey = (0.85, 0.85, 0.85)
    if as_image:
        from matplotlib.image import AxesImage

        class _BarImage(AxesImage):
            def get_extent(self):
                x0, x1 = x_ax.get_xlim()
                self._extent = (x0, x1, -h / 2.0, h / 2.0)
                return self._extent

            def get_window_extent(self, renderer=None):
                self.get_extent()
                return super().get_window_extent(renderer)

        im = _BarImage(axLabels, interpolation='nearest')
        im.get_extent()
        im.set_data(np.array([[grey]], dtype=float))
        im.set_transform(data_trans)
        im.set_clip_on(False)
        axLabels.add_artist(im)
    else:
        from matplotlib.patches import Rectangle
        axLabels.add_patch(Rectangle(
            (0.0, -h / 2.0), 1.0, h, transform=trans,
            facecolor=grey, edgecolor='none', linewidth=0,
            clip_on=False, snap=True,
        ))


_GAP_IN = 1.0 / 16.0   # gap between the ortho panels (inches)
_MARGIN_IN = 0.05      # figure margin (inches)


def _auto_fontsize_pt(fig_w_in):
    """
    The one automatic font size (pt) of channel labels and scale-bar labels:
    3% of the figure width (2.16 pt per inch), clipped to [8, 24] (R1-23).
    Width, not height, so thin volumes (short auto figures) keep readable text.
    """
    return float(max(8.0, min(24.0, float(fig_w_in) * 72 * 0.03)))


def _label_row_in(fontsize_pt):
    """Height (inches) of the channel-label row for a font size."""
    return 0.10 + fontsize_pt / 72.0


def _rotated_extent(w, h, angle_deg):
    """Bounding box (width, height) of a w x h panel rotated by ``angle_deg``."""
    if not angle_deg:
        return float(w), float(h)
    t = np.radians(angle_deg)
    c, s = abs(np.cos(t)), abs(np.sin(t))
    return float(w * c + h * s), float(w * s + h * c)


def _ortho_extents(wx, wy, wz, rotate_view=None):
    """Physical (column widths, row heights) of the ortho layout for extents X, Y, Z (after rotation)."""
    rz, ry, rx = _parse_rotate_view(rotate_view)
    xy = _rotated_extent(wx, wy, rz)
    xz = _rotated_extent(wx, wz, ry)
    zy = _rotated_extent(wz, wy, rx)
    return (max(xy[0], xz[0]), zy[0]), (max(xy[1], zy[1]), xz[1])


def _auto_figsize(cols, rows, has_labels, box=(10.0, 10.0), gap_in=_GAP_IN, label_fontsize_pt=None):
    """
    Automatic figure size (inches) for the ortho layout: the largest figure
    inside ``box`` whose panels keep their physical aspect and fill it, with
    the gaps, margins and (``has_labels``) the channel-label row (D12, R2-22).
    ``cols`` / ``rows`` are the physical (col1, col2) widths and (row1, row2)
    heights, e.g. from `_ortho_extents`.
    """
    W = max(float(cols[0]) + float(cols[1]), 1e-12)
    H = max(float(rows[0]) + float(rows[1]), 1e-12)
    fig_w = float(box[0])
    for _ in range(4):  # the label row depends on the font size, which depends on the width
        fs = label_fontsize_pt if label_fontsize_pt is not None else _auto_fontsize_pt(fig_w)
        extra_w = gap_in + 2.0 * _MARGIN_IN
        extra_h = (2 if has_labels else 1) * gap_in + 2.0 * _MARGIN_IN + (_label_row_in(fs) if has_labels else 0.0)
        scale = max(1e-6, min((box[0] - extra_w) / W, (box[1] - extra_h) / H))
        fig_w, fig_h = W * scale + extra_w, H * scale + extra_h
    return (float(fig_w), float(fig_h))


def _create_ortho_figure(
    col_widths,
    row_heights,
    figsize,
    *,
    channel_labels=None,
    channel_label_colors=None,
    channel_label_fontsize_pt=None,
    gap_in=_GAP_IN,
    subplot_bg="black",
    white_theme=False,
    use_plt=False,
    bar_as_image=True,
    fig_facecolor=None,
):
    """Create the 2x2 orthogonal panel figure with optional channel label row.

    Shared by :func:`show_zyx` (``bar_as_image=True``) and
    :class:`TNIAScatterWidget` points mode (``bar_as_image=False``).

    Returns a Matplotlib ``Figure`` with named axes attributes ``axXY``,
    ``axZY``, ``axXZ``, ``axBar``, and ``axLabels`` (or ``None``).
    """
    if use_plt:
        import matplotlib.pyplot as plt  # only on request: library figures stay out of pyplot (D05)
        fig = plt.figure(figsize=figsize, constrained_layout=False)
    else:
        fig = _new_figure(figsize=figsize, constrained_layout=False)

    fig_w, fig_h = figsize
    col1_w, col2_w = col_widths
    row1_h, row2_h = row_heights

    if channel_label_fontsize_pt is None:
        channel_label_fontsize_pt = _auto_fontsize_pt(fig_w)

    has_labels = channel_labels is not None
    label_row_h_in = _label_row_in(channel_label_fontsize_pt) if has_labels else 0.0

    margin_in = _MARGIN_IN
    avail_w_in = fig_w - gap_in - 2.0 * margin_in
    num_v_gaps = 2 if has_labels else 1
    avail_h_in = fig_h - num_v_gaps * gap_in - 2.0 * margin_in - label_row_h_in
    total_unscaled_h = row1_h + row2_h

    scale = min(avail_w_in / max(col1_w + col2_w, 1e-6), avail_h_in / max(total_unscaled_h, 1e-6))

    w1_in = col1_w * scale
    w2_in = col2_w * scale
    h1_in = row1_h * scale
    h2_in = row2_h * scale

    block_w_in = w1_in + gap_in + w2_in
    block_h_in = h1_in + gap_in + h2_in + (label_row_h_in + gap_in if has_labels else 0.0)

    left_margin_in = (fig_w - block_w_in) / 2.0
    bottom_margin_in = (fig_h - block_h_in) / 2.0

    x_col1 = left_margin_in / fig_w
    w1_frac = w1_in / fig_w
    gap_w_frac = gap_in / fig_w
    w2_frac = w2_in / fig_w
    x_col2 = x_col1 + w1_frac + gap_w_frac

    y_row2 = bottom_margin_in / fig_h
    h2_frac = h2_in / fig_h
    gap_h_frac = gap_in / fig_h
    h1_frac = h1_in / fig_h
    label_row_frac = label_row_h_in / fig_h
    y_row1 = y_row2 + h2_frac + gap_h_frac

    ax_labels = None
    if has_labels:
        y_labels = y_row1 + h1_frac + gap_h_frac
        ax_labels = fig.add_axes([x_col1, y_labels, w1_frac, label_row_frac])
        ax_xy = fig.add_axes([x_col1, y_row1, w1_frac, h1_frac])
        ax_zy = fig.add_axes([x_col2, y_row1, w2_frac, h1_frac])
        ax_xz = fig.add_axes([x_col1, y_row2, w1_frac, h2_frac])
        ax_bar = fig.add_axes([x_col2, y_row2, w2_frac, h2_frac])

        ax_labels.patch.set_visible(False)
        ax_labels.set_xticks([])
        ax_labels.set_yticks([])
        for spine in ax_labels.spines.values():
            spine.set_visible(False)

        _draw_channel_label_bar(ax_labels, channel_label_fontsize_pt, as_image=bar_as_image, x_ref=ax_xy)

        n_labels = len(channel_labels)
        if n_labels > 0:
            color_list = list(channel_label_colors) if channel_label_colors else ['black']
            if len(color_list) < n_labels:
                color_list = color_list * (n_labels // len(color_list) + 1)

            from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea

            text_areas = [
                TextArea(
                    label,
                    textprops=dict(
                        color=get_gui_channel_color(color_list[i]),
                        fontsize=channel_label_fontsize_pt,
                        fontweight='bold',
                    ),
                )
                for i, label in enumerate(channel_labels)
            ]
            packer = HPacker(children=text_areas, align="center", pad=0, sep=10)
            anchored_box = AnchoredOffsetbox(
                loc='lower center',
                child=packer,
                pad=0.0,
                frameon=False,
                borderpad=0.0,
                bbox_to_anchor=(0.5, 0.2),
                bbox_transform=ax_labels.transAxes,
            )
            ax_labels.add_artist(anchored_box)
    else:
        ax_xy = fig.add_axes([x_col1, y_row1, w1_frac, h1_frac])
        ax_zy = fig.add_axes([x_col2, y_row1, w2_frac, h1_frac])
        ax_xz = fig.add_axes([x_col1, y_row2, w1_frac, h2_frac])
        ax_bar = fig.add_axes([x_col2, y_row2, w2_frac, h2_frac])

    for ax in (ax_xy, ax_zy, ax_xz, ax_bar):
        if ax is not ax_bar and subplot_bg is not None:
            ax.set_facecolor(subplot_bg)
        else:
            ax.patch.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    if fig_facecolor is not None:
        fig.patch.set_facecolor(fig_facecolor)
    elif white_theme:
        fig.patch.set_facecolor('white')  # gaps between panels belong to the white canvas
    else:
        fig.patch.set_alpha(0.0)  # transparent figure background

    fig.axXY = ax_xy
    fig.axZY = ax_zy
    fig.axXZ = ax_xz
    fig.axBar = ax_bar
    fig.axLabels = ax_labels
    return fig


def _resolve_label_colors(orig_colormap, channel_label_colors):
    """Resolve display colour strings for the ortho panel's channel label row."""
    def _color_str(c):
        if isinstance(c, mcolors.Colormap):
            return mcolors.to_hex(c(1.0)[:3])
        return resolve_color(c)

    if channel_label_colors is not None:
        return [_color_str(c) for c in channel_label_colors]
    if orig_colormap is None:
        return ['black']
    if isinstance(orig_colormap, (str, mcolors.Colormap)) or (
        isinstance(orig_colormap, tuple) and mcolors.is_color_like(orig_colormap)
    ):
        return [_color_str(orig_colormap)]
    return [_color_str(c) for c in orig_colormap] or ['black']


def show_zyx(xy, xz, zy, pixel_sizes=None, figsize=None, colormap=None, vmin=None, vmax=None, gamma=1, use_plt=False, opacity=None, subplot_bg=None, rotate_view=None, channel_labels=None, channel_label_fontsize_pt=None, gap_in=1.0/16.0, channel_label_colors=None, pixel_sizes_given=None, blending=None, scale_bar_show=True, scale_bar_fontsize_pt=None):
    """ shows pre-computed xy, xz and zy of a 3D image in a plot

    Args:
        xy (2d numpy array): xy projection
        xz (2d numpy array): xz projection
        zy (2d numpy array): zy projection
        figsize ((width, height) in inches, optional): None (default) fits
            the physical extents of the (rotated) panels, the gaps and the
            label row in a 10-inch box. Changed (D12, 2026-11): it was a
            fixed (10, 10).
        pixel_sizes (dict or (Z, Y, X) sequence, optional): converted to µm
            (a dict's 'unit'); a missing Z with known X/Y takes the finest of
            them; without X and Y sizes the scale bar is labelled in pixels.
        colormap: colour or colormap name (or registered Colormap) per channel;
            None gives grey for a single channel and the package palette
            ('white', 'lime', 'magenta', ...) for a list.
        vmin, vmax (float, optional): display range. A bound left as None is
            the default display range (`_conventions.default_display_range`:
            0, or the data minimum if negative, and the robust 99.99th
            percentile) computed once over all three panels, so the panels
            share one intensity scale. The volume viewers (`show_zyx_max`,
            the widgets) pass the range of the source volume instead.
        rotate_view (float or (Z, Y, X) tuple, optional): rotates the XY, XZ and
            ZY panels counter-clockwise (degrees) in physical space; rotated
            panels are resampled onto isotropic pixels.
        channel_label_colors (list, optional): label colours, overriding the
            ones derived from ``colormap`` (for pre-composited RGB input).
        pixel_sizes_given (bool, optional): whether the scale bar shows physical
            units; defaults to whether ``pixel_sizes`` gives the X and Y sizes
            (not None).
        blending (str, optional): how channels are composited (napari's names):
            'additive', 'maximum', 'screen' or 'minimum'. None (default) selects
            'additive' for plain colours and dark-start colormaps, and 'minimum'
            when every colormap channel starts at white (the I-series, 'Blues',
            ...). A mix of white- and dark-start colormaps warns and uses
            'additive'. 'minimum' keeps the per-RGB minimum of the channels,
            each drawn from white (low) to its colour (high), or with an
            inverted colormap such as 'Blues' or 'Greys': it gives a
            multichannel image on a white background, and the panels, rotation
            padding and scale bar switch to a white theme. For a single channel
            or pre-composited RGB input only the white theme (and white->colour
            colormap) applies.
        scale_bar_show (bool, optional): draw the scale bar on the XY panel
            (default True). Its label sits centred right above the bar.
        scale_bar_fontsize_pt (float, optional): label font size in points; the
            bar's line width follows it. None sizes it from the figure height;
            0 hides the label but keeps the bar (at the auto width).
            ``scale_bar_show`` toggles the bar.
        subplot_bg (colour, optional): panel background. None (default) is
            the theme background: black, or white for ``blending='minimum'``.
            NaN pixels, rotation corners and faded (opacity < 1) channels
            show it.
        use_plt (bool, optional): create the figure with ``pyplot.figure``
            (registered with pyplot, shown by ``plt.show()``). Default False:
            a plain ``matplotlib.figure.Figure``, which Jupyter and marimo
            display when it is returned.
    Returns:
        matplotlib Figure with named axes ``axXY``, ``axZY``, ``axXZ``, ``axBar``.

    Changed (2026-12): ``blending=None`` defaults to 'additive' for dark-start
    colormaps as well as plain colours (it previously chose 'maximum' when any
    channel was a colormap name); the deprecated ``colors=`` kwarg is removed.

    Changed (D05, 2026-11): ``use_plt`` defaults to False (the object-oriented
    interface; figures no longer pile up in pyplot), and the figure is no
    longer drawn before it is returned. Changed (WP2, 2026-11): the panels
    default to the theme background (they kept rcParams' white axes colour,
    so single-channel NaN pixels and opacity looked like saturated signal);
    NaN pixels take that colour, and the corners added by ``rotate_view`` to a
    single-channel panel are background, not the colour of value 0.
    """
    blending = _check_blending(blending)
    if isinstance(xy, list):
        # One colour per channel, then the blending=None rule (D04)
        colormap, blending = _resolve_channels(colormap, len(xy), blending)
    white_theme = blending == 'minimum'
    if subplot_bg is None:
        # The theme background, never rcParams' (white) axes colour: NaN
        # pixels and opacity show it, so it must not look like signal (R1-03).
        subplot_bg = 'white' if white_theme else 'black'
    # Value used for the corners that rotation adds to a panel: the panel
    # background of a composite, missing (NaN, drawn as the background) for a
    # single channel (R1-10).
    pad_value = 0.0

    (pz, py, px), xy_given, length_unit = _viewer_pixel_sizes(pixel_sizes)
    both_given = xy_given if pixel_sizes_given is None else bool(pixel_sizes_given)

    # Preserve original colormap reference before resetting colormap=None for RGB arrays
    orig_colormap = colormap

    if isinstance(xy, list):
        xy, xz, zy = _composite_planes(
            xy, xz, zy, vmin=vmin, vmax=vmax, gamma=gamma, colormap=colormap, opacity=opacity,
            blending=blending,
        )

        colormap = None
        vmin, vmax, gamma = None, None, 1
        opacity = None
        if white_theme:
            pad_value = 1.0
    else:
        if isinstance(opacity, list):
            # Opacity of a pre-composited RGB(A) image is already baked in;
            # applying channel 0's value would fade every channel.
            opacity = None if np.ndim(xy) == 3 else opacity[0]
        if isinstance(vmin, list):
            vmin = vmin[0]
        if isinstance(vmax, list):
            vmax = vmax[0]
        if isinstance(gamma, list):
            gamma = gamma[0]

        if np.ndim(xy) == 2 and (vmin is None or vmax is None):
            # One intensity scale for all three panels (computed before
            # rotation, which pads the canvas with zeros). The volume viewers
            # pass the range of the source volume; here only the panels exist.
            vmin, vmax = _volume_display_range(_panel_values(xy, xz, zy), vmin, vmax)

        if isinstance(colormap, list) and len(colormap) == 1:
            colormap = colormap[0]

        # A plain colour is drawn black -> colour (white -> colour for minimum blending)
        to_cmap = white_to if white_theme else black_to
        if colormap is None and np.ndim(xy) == 2:
            # Grey ('white' ramp) like a one-channel list and the widgets (D03)
            colormap = PALETTE_MINIMUM[0] if white_theme else PALETTE[0]
            orig_colormap = colormap
        if colormap is not None:
            c = channel_spec(colormap)  # a registered Colormap instance -> its name
            orig_colormap = c
            colormap = matplotlib.colormaps[c] if is_colormap(c) else to_cmap(resolve_color(c))
            # NaN pixels take the panel background (matplotlib's 'bad' colour
            # is transparent, which showed whatever lay behind the panel)
            colormap = colormap.with_extremes(bad=subplot_bg)

        if np.ndim(xy) == 3:
            pad_value = 1.0 if white_theme else 0.0
        else:
            pad_value = np.nan

    rot_z, rot_y, rot_x = _parse_rotate_view(rotate_view)

    # Physical extent of each panel: (row pixel size, column pixel size).
    # Rotation happens in physical space, so a rotated panel has isotropic pixels.
    g_xy = _PanelRotation(np.shape(xy)[:2], rot_z, py, px)
    g_xz = _PanelRotation(np.shape(xz)[:2], rot_y, pz, px)
    g_zy = _PanelRotation(np.shape(zy)[:2], rot_x, py, pz)

    def _warp(g, panel):
        panel = np.asarray(panel)
        if g.angle != 0.0 and panel.ndim == 3 and np.issubdtype(panel.dtype, np.integer):
            # imshow reads integer RGB(A) on a 0..255 scale but the resampled
            # (float) panel on a 0..1 scale
            panel = panel.astype(np.float32) / 255.0
        return g.warp(panel, cval=pad_value)

    xy, xz, zy = _warp(g_xy, xy), _warp(g_xz, xz), _warp(g_zy, zy)
    (sxy_h, sxy_w), (sxz_h, sxz_w), (szy_h, szy_w) = g_xy.p_out, g_xz.p_out, g_zy.p_out

    xy_w, xy_h = xy.shape[1] * sxy_w, xy.shape[0] * sxy_h
    xz_w, xz_h = xz.shape[1] * sxz_w, xz.shape[0] * sxz_h
    zy_w, zy_h = zy.shape[1] * szy_w, zy.shape[0] * szy_h
    col_widths = (max(xy_w, xz_w), zy_w)
    row_heights = (max(xy_h, zy_h), xz_h)

    if figsize is None:
        # From the physical extents of the (rotated) panels (D12)
        figsize = _auto_figsize(
            col_widths, row_heights, channel_labels is not None,
            gap_in=gap_in, label_fontsize_pt=channel_label_fontsize_pt,
        )

    label_colors = _resolve_label_colors(orig_colormap, channel_label_colors) if channel_labels is not None else None
    fig = _create_ortho_figure(
        col_widths,
        row_heights,
        figsize,
        channel_labels=channel_labels,
        channel_label_colors=label_colors,
        channel_label_fontsize_pt=channel_label_fontsize_pt,
        gap_in=gap_in,
        subplot_bg=subplot_bg,
        white_theme=white_theme,
        use_plt=use_plt,
        bar_as_image=True,
    )
    axXY, axZY, axXZ = fig.axXY, fig.axZY, fig.axXZ

    if gamma == 1:
        axXY.imshow(xy, cmap=colormap, vmin=vmin, vmax=vmax, extent=[0, xy_w, xy_h, 0], interpolation='nearest', alpha=opacity)
        axZY.imshow(zy, cmap=colormap, vmin=vmin, vmax=vmax, extent=[0, zy_w, zy_h, 0], interpolation='nearest', alpha=opacity)
        axXZ.imshow(xz, cmap=colormap, vmin=vmin, vmax=vmax, extent=[0, xz_w, xz_h, 0], interpolation='nearest', alpha=opacity)
    else:
        norm = PowerNorm(gamma=gamma, vmin=vmin, vmax=vmax, clip=True)
        axXY.imshow(xy, cmap=colormap, norm=norm, extent=[0, xy_w, xy_h, 0], interpolation='nearest', alpha=opacity)
        axZY.imshow(zy, cmap=colormap, norm=norm, extent=[0, zy_w, zy_h, 0], interpolation='nearest', alpha=opacity)
        axXZ.imshow(xz, cmap=colormap, norm=norm, extent=[0, xz_w, xz_h, 0], interpolation='nearest', alpha=opacity)

    axXY.set_xlim([0, xy_w]); axXY.set_ylim([xy_h, 0])
    axZY.set_xlim([0, zy_w]); axZY.set_ylim([zy_h, 0])
    axXZ.set_xlim([0, xz_w]); axXZ.set_ylim([xz_h, 0])

    if scale_bar_show:
        _add_scale_bar(axXY, xy_w, both_given, figsize, unit=length_unit,
                       color='black' if white_theme else 'white', fontsize_pt=scale_bar_fontsize_pt)

    # imshow's equal aspect may shrink a panel box; apply it now so transData
    # (used for the widgets' axis_bounds) is final without a full draw.
    for ax in (axXY, axZY, axXZ):
        ax.apply_aspect()
    return fig

def _scale_bar_fontsize(v):
    """Scale-bar font size from a kwarg or the GUI box: None/'' -> auto, else a float >= 0."""
    if v is None or (isinstance(v, str) and v.strip() == ""):
        return None
    v = float(v)
    if not np.isfinite(v) or v < 0:
        raise ValueError(f"scale_bar_fontsize_pt must be >= 0 (0 hides the label), got {v}")
    return v


def _format_bar_value(v):
    """Scale-bar number: an integer when whole (20, 500), else 3 significant digits."""
    r = round(v)
    if r != 0 and abs(v - r) <= 1e-6 * abs(v):
        return str(int(r))
    return f"{v:.3g}"


def _add_scale_bar(ax_line, ax_physical_width_um, pixel_sizes_given, figsize, unit=None, color='white', fontsize_pt=None):
    """
    Draw the scale bar and its label on ``ax_line`` (the XY panel).

    Changed (D01, 2026-11): the label picks nm / µm / mm by the bar's length
    ('500 nm', '20 µm', '2 mm'; it used to be µm only), and without X/Y
    pixel sizes it reads 'N px' (it used to read '`pixel_sizes`'). Sizes in
    a pixel unit ('pixel', 'px') count as uncalibrated and also give 'N px'
    (they used to be shown as an unknown unit, '50 pixel').
    """
    # ``fontsize_pt`` None picks a size from the figure height; 0 hides the
    # label only (the bar keeps its auto-size width; ``scale_bar_show``
    # toggles the bar). The bar's line width follows the font size.
    fontsize_pt = _scale_bar_fontsize(fontsize_pt)
    show_label = fontsize_pt != 0
    if not show_label:
        fontsize_pt = None
    # ``ax_physical_width_um`` is in the units of the pixel sizes: ``unit``
    # (µm when None; the viewers convert known units to µm when parsing, a
    # known unit passed here is converted too). The label picks nm / µm / mm
    # by the bar's length (_conventions.format_length); an unknown unit is
    # shown as given. Without X/Y pixel sizes the width is in pixels ('px').
    unit_label = None
    if not pixel_sizes_given:
        unit_label = 'px'
    elif unit is not None:
        if is_length_unit(unit):
            ax_physical_width_um = to_um(ax_physical_width_um, unit)
        else:
            unit_label = unit

    # a small utility to pick the largest "nice" number ≤ target
    target = ax_physical_width_um * 0.2

    def nice_length(x):
        # get exponent
        if x <= 0: return 1
        exp = np.floor(np.log10(x))
        # candidates: 1, 2, 5 times 10^exp
        for m in [5, 2, 1]:
            val = m * 10**exp
            if val <= x:
                return val
        # if nothing smaller (very small x), just return x itself
        return x

    bar_um = nice_length(target)
    # Convert back to fraction of the full width of the current axes
    bar_frac = bar_um / ax_physical_width_um if ax_physical_width_um > 0 else 0

    # pick fontsize and line width to scale with figure size
    if fontsize_pt is None:
        fontsize_pt = _auto_fontsize_pt(figsize[0] if figsize is not None else 10)
    linewidth = max(1, fontsize_pt * 0.2 / (72 * 0.03))  # = 0.2 pt per inch of figure width at the auto size

    ### Draw
    # Put the line at the bottom right of ax_line
    x1 = 0.95
    x0 = x1 - bar_frac
    y_line = 0.05

    # A thin 30%-opacity black outline keeps bar and label visible over
    # pixels of their own colour (e.g. a white bar over saturated signal).
    from matplotlib import patheffects
    outline_pt = max(0.75, fontsize_pt * 0.06)

    def _outline(width):
        return [patheffects.withStroke(linewidth=width + 2 * outline_pt, foreground='black', alpha=0.3)]

    ax_line.hlines(y_line, x0, x1, transform=ax_line.transAxes, linewidth=linewidth, color=color, clip_on=False,
                   path_effects=_outline(linewidth))

    if not show_label:
        return

    if unit_label is None:
        value, unit_label = format_length(bar_um)
    else:
        value = bar_um
    text_label = f"{_format_bar_value(value)} {unit_label}"

    # Label centred right above the bar, in the bar's colour. The gap is in
    # points (half the line width plus a fraction of the font), so it does not
    # depend on the panel size.
    ax_line.annotate(
        text_label, xy=((x0 + x1) / 2, y_line), xycoords='axes fraction',
        xytext=(0, linewidth / 2 + 0.2 * fontsize_pt), textcoords='offset points',
        ha='center', va='bottom', color=color, fontsize=fontsize_pt, annotation_clip=False,
        path_effects=_outline(0),
    )

### New function
def _slab_slice(rng, n, name):
    """
    ``[start, stop)`` index range (rounded; a range of zero width widens to
    one plane) -> slice clamped to ``[0, n)``. None is the whole axis.
    Out-of-range bounds are clipped with a warning (negative values count
    from 0, not from the end); a range with nothing left raises ValueError.
    """
    if rng is None:
        return slice(None)
    lo, hi = (int(np.round(float(v))) for v in rng)
    if hi <= lo:
        hi = lo + 1
    clo, chi = max(0, lo), min(n, hi)
    if chi <= clo:
        raise ValueError(f"{name} range [{lo}, {hi}) lies outside the image (size {n} along {name.upper()}).")
    if (clo, chi) != (lo, hi):
        warnings.warn(f"{name} range [{lo}, {hi}) clipped to the image: [{clo}, {chi}).", UserWarning, stacklevel=3)
    return slice(clo, chi)


@_static_doc
def show_zyx_max_slabs(image_to_show, x=None, y=None, z=None, pixel_sizes=None, figsize=None, colormap=None, vmin=None, vmax=None, gamma=1, opacity=None, rotate_view=None, channel_labels=None, channel_label_fontsize_pt=None, blending=None, projection=None, attenuation=0.05, scale_bar_show=True, scale_bar_fontsize_pt=None,
                       *, subplot_bg=None, use_plt=False, channel_axis=None):
    """ plots max xy, xz, and zy projections of a 3D image SLABS (slice intervals)

    Author: PanosOik https://github.com/PanosOik

    Args:
        image_to_show: image to plot (see the input forms below)
        x, y, z: half-open index ranges ``[start, stop)`` of the slabs
            (voxel indices, rounded; a zero-width range widens to one
            plane). None (default) is the whole axis, i.e. the full
            projection. Bounds outside the image are clipped with a
            warning; a range entirely outside raises ValueError.
        projection, attenuation: see `show_zyx_projection_slabs`.

    Changed (D12, 2026-11): x, y and z default to None, the whole axis (the
    defaults were [0, 1], the first plane of each axis), and out-of-range
    bounds are clipped with a warning (they raised an opaque 'zero-size
    array' error).
    """
    im, colormap, channel_labels, pixel_sizes = _ortho_input(
        image_to_show, colormap, channel_labels, pixel_sizes, channel_axis)
    Zn, Yn, Xn = np.shape(im[0] if isinstance(im, list) else im)
    return show_zyx_projection_slabs(
        im, _slab_slice(x, Xn, 'x'), _slab_slice(y, Yn, 'y'), _slab_slice(z, Zn, 'z'),
        pixel_sizes=pixel_sizes, figsize=figsize, projector=None, colormap=colormap, vmax=vmax, vmin=vmin,
        gamma=gamma, opacity=opacity, rotate_view=rotate_view, channel_labels=channel_labels,
        channel_label_fontsize_pt=channel_label_fontsize_pt, blending=blending, projection=projection,
        attenuation=attenuation, scale_bar_show=scale_bar_show, scale_bar_fontsize_pt=scale_bar_fontsize_pt,
        subplot_bg=subplot_bg, use_plt=use_plt)


@_static_doc
def show_zyx_projection_slabs(image_to_show, x_slices, y_slices, z_slices, pixel_sizes=None, figsize=None, projector=None, colormap=None, vmin = None, vmax=None, gamma = 1, opacity = None, rotate_view=None, channel_labels=None, channel_label_fontsize_pt=None, blending=None, projection=None, attenuation=0.05, scale_bar_show=True, scale_bar_fontsize_pt=None,
                              *, subplot_bg=None, use_plt=False, channel_axis=None):
    """ generates xy, xz, and zy projections of slabs of a 3D image and plots them

    Author: PanosOik https://github.com/PanosOik

    Args:
        image_to_show: image to plot (see the input forms below)
        x_slices, y_slices, z_slices: index slices (or None for the whole
            axis) of the slabs projected onto the ZY, XZ and XY panels.
        projector: function ``f(volume, axis)`` to project with (used when
            ``projection`` is None); None (default) is the maximum ignoring NaN
            voxels, like ``projection='mip'``.
        projection (str, optional): how each slab is projected along the view
            axis (napari's rendering names): 'mip' (maximum, the default),
            'minip' (minimum), 'average', or 'attenuated_mip'. None uses
            ``projector``. NaN voxels are ignored (a ray of only NaN stays NaN).
        attenuation (float, optional): for 'attenuated_mip', the attenuation per
            voxel along the ray (napari's default 0.05). Rays enter each slab at
            its lowest index (z = start for XY, y = start for XZ, x = start for
            ZY); samples are normalised with the display range (vmin/vmax, or
            the channel's default range), so bright structures hide dimmer ones
            behind them.

    A vmin/vmax left as None (per channel) is the default display range of
    the whole source volume (`_conventions.default_display_range`), the same
    range the widgets use; 'attenuated_mip' is normalised with it too.

    Changed (D02, 2026-11): the default range used to be the min/max of the
    projected panels (single channel) or 0 / the panels' max (channel list),
    so a single hot pixel darkened the whole figure.
    """
    image_to_show, colormap, channel_labels, pixel_sizes = _ortho_input(
        image_to_show, colormap, channel_labels, pixel_sizes, channel_axis)
    x_slices, y_slices, z_slices = (slice(None) if v is None else v for v in (x_slices, y_slices, z_slices))
    if projection is not None:
        projection = _check_projection(projection, attenuation)

    # The default display range comes from the source volume (D02), not from
    # the projected panels, on which a single hot pixel covers far more than
    # 0.01% of the pixels. The same range normalises 'attenuated_mip'.
    if isinstance(image_to_show, list):
        vmin, vmax = _channels_display_range(image_to_show, vmin, vmax)
    else:
        vmin, vmax = _volume_display_range(image_to_show, vmin, vmax)

    def _projector(img, i):
        if projection is None:
            return _nan_max_projection if projector is None else projector
        lo = hi = None
        if projection == 'attenuated_mip':
            # Samples are normalised with the channel's display range
            lo = float(vmin[i] if isinstance(vmin, list) else vmin)
            hi = float(vmax[i] if isinstance(vmax, list) else vmax)
            if not hi > lo:
                hi = lo + 1.0
        return _projector_for(projection, attenuation, lo, hi)

    def _project(img, i):
        # Slicing creates a view. Some projectors might make copies. np.max over an axis
        # might allocate a temporary buffer if the memory is not contiguous in that axis.
        proj = _projector(img, i)
        return (proj(img[:, y_slices, :], axis=1),
                np.flip(np.rot90(proj(img[:, :, x_slices], axis=2), 1), 0),
                proj(img[z_slices, :, :], axis=0))

    if isinstance(image_to_show, list):
        projections = [_project(img, i) for i, img in enumerate(image_to_show)]
        projection_y = [p[0] for p in projections]
        projection_x = [p[1] for p in projections]
        projection_z = [p[2] for p in projections]
    else:
        projection_y, projection_x, projection_z = _project(image_to_show, 0)

    return show_zyx(projection_z, projection_y, projection_x, pixel_sizes=pixel_sizes, figsize=figsize,
                    colormap=colormap, vmax=vmax, vmin=vmin, gamma=gamma, opacity=opacity,
                    rotate_view=rotate_view, channel_labels=channel_labels,
                    channel_label_fontsize_pt=channel_label_fontsize_pt, blending=blending,
                    scale_bar_show=scale_bar_show, scale_bar_fontsize_pt=scale_bar_fontsize_pt,
                    subplot_bg=subplot_bg, use_plt=use_plt)


def _finite_min(*arrays):
    """Smallest finite value over several arrays (None if there is none)."""
    best = None
    for a in arrays:
        a = np.asarray(a)
        if a.size == 0:
            continue
        if np.issubdtype(a.dtype, np.floating):
            a = a[np.isfinite(a)]
            if a.size == 0:
                continue
        m = float(a.min())
        best = m if best is None else min(best, m)
    return best


def _check_gammas(gammas):
    for g in gammas:
        if g is not None and not float(g) > 0:
            raise ValueError(f"gamma must be > 0, got {g}")


def _per_channel(val, n, default, name):
    """``_conventions.per_channel`` with this module's argument order."""
    return per_channel(val, n, name, default)


def _panel_values(*arrays):
    """The values of several panels as one flat array (for a range over all of them)."""
    return np.concatenate([np.ravel(np.asarray(a)) for a in arrays])


def _volume_display_range(volume, vmin, vmax):
    """``(vmin, vmax)`` of one channel, bounds left as None taken from `default_display_range(volume)`.

    A list (one entry per channel, as the widgets pass) contributes its first
    entry. When only vmin is given and it is not below the default vmax, vmax
    becomes vmin + 1 (matplotlib's norms reject vmin > vmax).
    """
    if isinstance(vmin, (list, tuple)):
        vmin = vmin[0] if len(vmin) else None
    if isinstance(vmax, (list, tuple)):
        vmax = vmax[0] if len(vmax) else None
    if vmin is None or vmax is None:
        lo, hi = default_display_range(volume)
        if vmin is None:
            vmin = lo
        if vmax is None:
            vmax = hi if hi > float(vmin) else float(vmin) + 1.0
    return vmin, vmax


def _channels_display_range(channels, vmin, vmax):
    """Per-channel ``(vmin list, vmax list)``, None entries from each channel's whole volume."""
    n = len(channels)
    vmins = per_channel(vmin, n, 'vmin')
    vmaxs = per_channel(vmax, n, 'vmax')
    for i, ch in enumerate(channels):
        vmins[i], vmaxs[i] = _volume_display_range(ch, vmins[i], vmaxs[i])
    return vmins, vmaxs


def _resolve_channels(colormap, n, blending=None):
    """
    Channel colours (canonical strings) and the blending mode for ``n`` composited channels.

    Missing colours take the unused palette colours; ``blending=None`` follows
    `_conventions.resolve_blending` (additive for plain colours and dark-start
    colormaps, minimum when every colormap starts at white). When the rule
    picks 'minimum', missing colours come from the minimum palette.
    """
    explicit = _check_blending(blending)
    specs = _channel_specs(colormap, n, explicit)
    mode = resolve_blending(specs, explicit, stacklevel=3)
    if mode == 'minimum' and explicit is None:
        specs = _channel_specs(colormap, n, mode)
    return specs, mode


def _finite_max(*arrays):
    """Largest finite value over several arrays (None if there is none)."""
    best = None
    for a in arrays:
        a = np.asarray(a)
        if a.size == 0:
            continue
        if np.issubdtype(a.dtype, np.floating):
            a = a[np.isfinite(a)]
            if a.size == 0:
                continue
        m = float(a.max())
        best = m if best is None else max(best, m)
    return best


def _norm_window(a, lo, hi, g, eps=1e-12):
    """Linear normalisation of ``a`` to [0, 1] over ``[lo, hi]`` (NaN/inf -> 0), then gamma."""
    out = (np.asarray(a).astype(np.float32, copy=False) - lo) / max(hi - lo, eps)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
    out = np.clip(out, 0.0, 1.0, out=out)
    if g != 1:
        out = np.power(out, g, out=out)
    return out


def _composite(views, colormap, vmin=None, vmax=None, gamma=1, opacity=None, blending=None,
               soft_clip=True, eps=1e-12, default_range=None):
    """
    The package's one channel compositor (D04): per-channel windows, colours and blending.

    Parameters
    ----------
    views : list of lists of arrays
        ``views[k][i]`` is channel ``i`` in view ``k`` (e.g. the XY, XZ and ZY
        panels, or the (N,) values of a point cloud). Any shapes.
    colormap : per-channel colours or colormap names (padded with the palette).
    vmin, vmax, gamma, opacity : scalar or per-channel list (short lists are
        padded with the default; None entries take it).
    blending : 'additive', 'maximum', 'screen', 'minimum' (aliases accepted)
        or None for the package rule (`_conventions.resolve_blending`).
    default_range : callable ``i -> (vmin, vmax)`` for channel ``i``; default:
        `_conventions.default_display_range` over the channel's values in all
        views.

    Each channel is normalised to [0, 1] in its window (NaN and inf count as
    no signal), gamma-corrected, then coloured: a colormap name through its
    8-bit LUT (``bytes=True``), a plain colour as the exact ramp black ->
    colour (white -> colour for 'minimum'). Opacity scales a channel (fades it
    towards white for 'minimum'). 'additive' compresses highlights above 1
    when ``soft_clip``.

    Returns a list with one float32 RGB array (``shape + (3,)``) per view.
    """
    n = len(views[0])
    if any(len(v) != n for v in views):
        raise ValueError("every view must have the same number of channels")
    colors, blend = _resolve_channels(colormap, n, blending)

    gammas = _per_channel(gamma, n, 1, 'gamma')
    _check_gammas(gammas)
    opacities = _per_channel(opacity, n, 1.0, 'opacity')
    vmins = _per_channel(vmin, n, None, 'vmin')
    vmaxs = _per_channel(vmax, n, None, 'vmax')

    for i in range(n):
        if vmins[i] is None or vmaxs[i] is None:
            lo, hi = (default_range(i) if default_range is not None
                      else default_display_range(_panel_values(*(v[i] for v in views))))
            if vmins[i] is None:
                vmins[i] = lo
            if vmaxs[i] is None:
                vmaxs[i] = hi
        vmins[i], vmaxs[i] = float(vmins[i]), float(vmaxs[i])
        # Sanitize: ensure vmax > vmin
        if not np.isfinite(vmins[i]):
            vmins[i] = 0.0
        if not np.isfinite(vmaxs[i]) or vmaxs[i] <= vmins[i] + eps:
            vmaxs[i] = vmins[i] + 1.0  # avoid zero range

    shapes = [np.shape(v[0]) for v in views]
    start = 1.0 if blend in ('screen', 'minimum') else 0.0
    acc = [np.full(s + (3,), start, dtype=np.float32) for s in shapes]

    for i in range(n):
        c = colors[i]
        g, o, lo, hi = gammas[i], opacities[i], vmins[i], vmaxs[i]
        cmap = matplotlib.colormaps[c] if is_colormap(c) else None
        col = None if cmap is not None else np.asarray(to_rgb(resolve_color(c)), dtype=np.float32)
        for k, view in enumerate(views):
            norm = _norm_window(view[i], lo, hi, g, eps)
            if cmap is not None:
                rgb = cmap(norm, bytes=True)[..., :3].astype(np.float32) / 255.0
                if blend == 'minimum':
                    # opacity fades the channel towards white (the minimum's neutral value)
                    acc[k] = np.minimum(acc[k], 1.0 - o * (1.0 - rgb))
                    continue
                rgb *= o
            elif blend == 'minimum':
                # white -> colour, faded towards white by the opacity
                c_inv = (o * (1.0 - col)).astype(np.float32)
                acc[k] = np.minimum(acc[k], 1.0 - norm[..., None] * c_inv)
                continue
            else:
                rgb = norm[..., None] * (col * o).astype(np.float32)
            if blend == 'screen':
                acc[k] *= (1.0 - rgb)
            elif blend == 'maximum':
                acc[k] = np.maximum(acc[k], rgb)
            else:  # additive
                acc[k] += rgb

    out = []
    for a in acc:
        if blend == 'screen':
            a = 1.0 - a
        elif blend == 'additive':
            if soft_clip:
                # compress highlights smoothly instead of hard clipping
                a /= np.maximum(1.0, a.max(axis=-1, keepdims=True))
            a = np.clip(a, 0.0, 1.0)
        out.append(a)
    return out


def _composite_planes(xy_list, xz_list, zy_list, vmin=None, vmax=None, gamma=1, colormap=None,
                      opacity=None, blending=None, soft_clip=True, eps=1e-12):
    """`_composite` of the XY, XZ and ZY panels -> ``(xy_rgb, xz_rgb, zy_rgb)``."""
    assert isinstance(xy_list, list) and isinstance(xz_list, list) and isinstance(zy_list, list)
    n = len(xy_list)
    assert len(xz_list) == n and len(zy_list) == n, "xy/xz/zy must have same number of channels"
    return tuple(_composite([xy_list, xz_list, zy_list], colormap, vmin, vmax, gamma, opacity,
                            blending, soft_clip, eps))


def create_multichannel_rgb(
    xy_list, xz_list, zy_list,
    vmin=None, vmax=None, gamma=1, colormap=None, opacity=None,
    blend='additive',   # 'additive' | 'maximum' | 'screen' | 'minimum'
    soft_clip=True,     # only used for additive blending
    eps=1e-12,
    blending=None,
):
    """
    Compose multi-channel XY/XZ/ZY into RGB with per-channel normalization.

    Parameters
    ----------
    xy_list, xz_list, zy_list : list[np.ndarray]
        One 2D array per channel for each orientation.
    vmin, vmax : float | list[float] | None
        Per-channel input range. If None, the channel's default display range
        over its XY/XZ/ZY panels (`_conventions.default_display_range`): vmin
        is 0, or the data minimum when the channel has negative values; vmax
        is the robust 99.99th percentile (the maximum for sparse signal).
        Scalars are broadcast to all channels. (For vmin, vmax, gamma and
        opacity, a list shorter than the number of channels is padded with
        the default; a longer one raises ValueError.)
    gamma : float | list[float]
        Power gamma applied AFTER linear [0,1] normalization (1 = linear).
    colormap : str | tuple | Colormap | list of them
        One colour or colormap name (or registered Colormap) per channel.
        Missing entries take the unused default colours 'white', 'lime',
        'magenta', 'yellow', 'cyan', 'red', 'blue' ('black', 'magenta',
        'lime', 'blue', 'red', 'cyan', 'yellow' with ``blend='minimum'``).
    opacity : float | list[float] | None
        Opacity multiplier per channel (1 = full opacity).
    blend, blending : str
        How channels combine: 'additive' (default; alias 'add'), 'maximum'
        (alias 'max'), 'screen', or 'minimum' (alias 'min'). With 'minimum'
        each channel is drawn from white (low) to its colour (high) and the
        per-RGB minimum is kept, giving a multichannel image on a white
        background; opacity fades a channel towards white. ``blending`` (the
        viewers' name) wins over ``blend``; ``blend=None`` applies the
        viewers' rule (see `show_zyx`).
    soft_clip : bool
        For additive blending, compress values >1 instead of hard clipping.

    Plain colours are exact float ramps and colormap names use their 8-bit
    LUT; this is the same compositor as `create_multichannel_rgb_cmap` and
    `blend_colors`.

    Changed (2026-12): the deprecated ``colors=`` parameter is removed.
    """
    return _composite_planes(xy_list, xz_list, zy_list, vmin=vmin, vmax=vmax, gamma=gamma,
                             colormap=colormap, opacity=opacity,
                             blending=blending if blending is not None else blend,
                             soft_clip=soft_clip, eps=eps)


def create_multichannel_rgb_cmap(xy_list, xz_list, zy_list, vmin=None, vmax=None, gamma=1, colormap=None, opacity=None, blend='additive', soft_clip=True, eps=1e-12, blending=None):
    """
    Thin alias of :func:`create_multichannel_rgb` (same compositor and defaults).

    Colormap names are applied as given; plain colours become black->colour
    ramps (white->colour for ``blend='minimum'``, so that inverted colormaps
    such as 'Blues' or 'Greys' and plain colours compose on a white background).

    Changed (2026-12): ``blend`` now defaults to 'additive' (was 'max') to match
    the package default; the deprecated ``colors=`` parameter is removed.
    """
    return _composite_planes(xy_list, xz_list, zy_list, vmin=vmin, vmax=vmax, gamma=gamma,
                             colormap=colormap, opacity=opacity,
                             blending=blending if blending is not None else blend,
                             soft_clip=soft_clip, eps=eps)

def black_to(color):
    """Return a black→color LinearSegmentedColormap."""
    rgb = to_rgb(color)
    return LinearSegmentedColormap.from_list(f"black_to_{color}", [(0,0,0), rgb])


def white_to(color):
    """Return a white→color LinearSegmentedColormap (an inverted colormap, for minimum blending)."""
    rgb = to_rgb(color)
    return LinearSegmentedColormap.from_list(f"white_to_{color}", [(1, 1, 1), rgb])


def _attenuated_mip(volume, axis, lo, hi, attenuation):
    """
    Attenuated maximum intensity projection along ``axis`` (napari's ``attenuated_mip``).

    Rays enter the volume at index 0 of ``axis``. Each sample is normalised to
    [0, 1] with the display range (lo, hi) and scaled by
    ``exp(-attenuation * (cumulative normalised intensity - 1))``, so bright
    structures hide what lies behind them; the brightest scaled sample is kept.
    ``attenuation`` is per voxel along the ray (0 gives the plain MIP of the
    clipped data). The result is returned in data units (``lo + m * (hi - lo)``)
    so the usual display range, gamma and colormap apply to it.
    """
    span = max(float(hi) - float(lo), 1e-12)
    v = (np.asarray(volume, dtype=np.float32) - np.float32(lo)) / np.float32(span)
    v = np.clip(np.nan_to_num(v, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    scaled = v * np.exp(-np.float32(attenuation) * (np.cumsum(v, axis=axis) - 1.0))
    m = np.clip(scaled.max(axis=axis), 0.0, 1.0)
    return float(lo) + m * span


def _is_float_ndarray(vol):
    """True for a float ndarray (other inputs, which hold no NaN, use the plain NumPy reductions)."""
    return isinstance(vol, np.ndarray) and np.issubdtype(vol.dtype, np.floating)


# np.fmax/np.fmin.reduce equal np.max/np.min bit for bit on NaN-free data and
# run as fast, so the default MIP needs no extra pass to look for NaN.
def _nan_max_projection(vol, axis):
    """Maximum along ``axis`` ignoring NaN voxels; NaN only where the whole ray is NaN (no warning)."""
    return np.fmax.reduce(vol, axis=axis) if _is_float_ndarray(vol) else np.max(vol, axis=axis)


def _nan_min_projection(vol, axis):
    """Minimum along ``axis`` ignoring NaN voxels; NaN only where the whole ray is NaN (no warning)."""
    return np.fmin.reduce(vol, axis=axis) if _is_float_ndarray(vol) else np.min(vol, axis=axis)


def _nan_mean_projection(vol, axis):
    """Mean along ``axis`` of the non-NaN voxels; NaN only where the whole ray is NaN (no warning)."""
    out = np.mean(vol, axis=axis)
    if not _is_float_ndarray(vol) or not np.isnan(out).any():
        return out  # a NaN voxel makes its ray's mean NaN, so only then is the mean redone
    nan = np.isnan(vol)
    count = vol.shape[axis] - nan.sum(axis=axis)
    # accumulate float16 in float32, as np.mean does
    total = np.where(nan, 0, vol).sum(axis=axis, dtype=np.float32 if vol.dtype == np.float16 else None)
    out = np.full(total.shape, np.nan, dtype=vol.dtype)
    np.divide(total, count, out=out, where=count > 0)
    return out


def _projector_for(projection, attenuation, lo=None, hi=None):
    """A ``f(volume, axis)`` projector for a canonical projection name (NaN voxels are ignored)."""
    if projection == 'mip':
        return _nan_max_projection
    if projection == 'minip':
        return _nan_min_projection
    if projection == 'average':
        return _nan_mean_projection
    return lambda vol, axis: _attenuated_mip(vol, axis, lo, hi, attenuation)


def blend_colors(intensities, base_colors, vmin=None, vmax=None, gamma=1, soft_clip=True, blending=None,
                 opacity=None):
    """
    Blend multiple channels of intensities into RGB.

    intensities : (N, C) array
        Values per point per channel. NaN means no signal in that channel.
    base_colors : list of str or rgb tuples
        Colors (or colormap names) per channel; missing entries take the
        unused palette colours.
    vmin, vmax : float or list of float, optional
        Per-channel range; a one-entry list applies to every channel, a
        shorter list is padded with None, and a list longer than C raises
        ValueError. None (per channel) is the channel's min / max ignoring NaN.
    gamma : float or list of float
        Per-channel gamma; a list shorter than C is padded with 1 (a longer
        one raises ValueError).
    blending : str, optional
        'additive' (``soft_clip`` applies), 'maximum', 'screen' or 'minimum'
        (each channel from white to its colour, per-RGB minimum). None follows
        the viewers' rule: additive for colours and dark-start colormaps,
        minimum when every colormap starts at white.
    opacity : float or list of float, optional
        Per-channel weight 0..1 of each channel's colour, as in the image
        viewers (0 removes the channel; None is 1 for every channel). New
        (R2-23, 2026-11): used by the scatter viewer's points mode.

    Notes:
        - The same compositor as the image viewers (`create_multichannel_rgb`):
          colormap names go through their 8-bit LUT, plain colours are exact
          ramps, NaN values add no colour.
        - To prevent ``TypeError: unhashable type: 'list'`` from Matplotlib's
          ``imshow``, functions explicitly unset ``colormap`` after mapping
          channels into a pre-rendered RGB array.
        - The default colormap for interactive plotters (slice, scatter, annotator) when no colormap is provided
          is ``['white']`` for single-channel data, and cycles through ``['white', 'lime', 'magenta', 'yellow', 'cyan', 'red', 'blue']``
          for multi-channel data.

    Changed (2026-12): ``blending=None`` defaults to 'additive' for dark-start
    colormaps as well as plain colours (it previously selected 'maximum' when a
    channel was a colormap name).
    """
    intensities = np.asarray(intensities)
    N, C = intensities.shape

    def _broadcast(v):
        # a one-entry list applies to every channel (as before); else per channel
        v = v.tolist() if isinstance(v, np.ndarray) else v
        if isinstance(v, (list, tuple)) and len(v) == 1:
            return v[0]
        return v

    columns = [intensities[:, c].astype(float) for c in range(C)]

    def _data_range(c):
        valid = columns[c][~np.isnan(columns[c])]
        return (float(valid.min()), float(valid.max())) if valid.size else (0.0, 1.0)

    gamma = gamma.tolist() if isinstance(gamma, np.ndarray) else gamma
    opacity = opacity.tolist() if isinstance(opacity, np.ndarray) else opacity
    (colors,) = _composite([columns], list(base_colors), _broadcast(vmin), _broadcast(vmax),
                           gamma, opacity, blending, soft_clip, 1e-9, default_range=_data_range)
    return colors



def compute_histogram(arr, bins=128, max_samples=1_000_000, value_range=None):
    """
    Computes a 1D histogram for array values.

    To enhance the visibility of sparse/heavy-tailed intensity distributions in interactive
    widgets, the returned bin counts are transformed into log frequencies (using log1p).
    If the array size exceeds `max_samples`, it subsamples the array to improve performance
    without noticeably degrading the visual overlay.

    `value_range` ``(lo, hi)`` fixes the outer bin edges (see
    `infer_histogram_range`); by default uint8/uint16/bool channels span their
    dtype range and other channels their data range.

    Changed (D02, 2026-11): the subsample is the package's fixed-seed random
    sample (`_conventions.sample_values`); it was strided, which aliases with
    image rows or columns and could drop whole value populations.
    """
    arr = np.asarray(arr)
    if arr.size == 0:
        return {'counts': [], 'bin_edges': []}

    scale = 1.0
    if arr.size > max_samples:
        scale = arr.size / max_samples
    arr_clean = sample_values(arr, max_samples)  # finite values; bool -> uint8
    if arr_clean.size == 0:
        return {'counts': [], 'bin_edges': []}

    # Determine absolute range based on dtype
    range_val = None if value_range is None else (float(value_range[0]), float(value_range[1]))
    if range_val is not None:
        if arr.dtype == bool:
            arr_clean = arr_clean.astype(np.uint8)
    elif arr.dtype == np.uint8:
        range_val = (0, 255)
    elif arr.dtype == np.uint16:
        range_val = (0, 65535)
    elif arr.dtype == bool:
        range_val = (0, 1)
        # np.histogram would do this conversion itself, but warns about it.
        arr_clean = arr_clean.astype(np.uint8)

    if range_val is not None:
        counts, bin_edges = np.histogram(arr_clean, bins=bins, range=range_val)
    else:
        counts, bin_edges = np.histogram(arr_clean, bins=bins)

    if scale > 1:
        # Scale back up to match original magnitude
        counts = counts * scale

    # Use log frequencies to enhance visibility of tails in widgets
    counts = np.log1p(counts)

    return {'counts': counts.tolist(), 'bin_edges': bin_edges.tolist()}


# Bit depths of common detectors (8-bit cameras, 10/12/14/16-bit sCMOS/CCD/EMCCD)
# and of wider containers. Inferred depths snap up to the next of these.
_COMMON_BIT_DEPTHS = (8, 10, 12, 14, 16, 24, 32, 64)


def _snap_bit_depth(needed, cap=64):
    for b in _COMMON_BIT_DEPTHS:
        if b >= needed:
            return min(b, cap)
    return cap


def _bit_depth_range(bits, signed):
    """Inclusive integer range of a `bits`-bit signed/unsigned type."""
    if signed:
        return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    return 0, 2 ** bits - 1


def _is_integer_valued(arr, max_samples=100_000):
    """True if the finite values (a fixed-seed random sample of them) of a float array are all integers."""
    flat = sample_values(arr, max_samples)
    return flat.size > 0 and bool(np.all(flat == np.round(flat)))


def infer_bit_depth(arr):
    """
    Smallest common detector bit depth (8, 10, 12, 14, 16, 24, 32, 64) that
    holds every value of an integer-valued image.

    The depth is inferred from the data, not the container: 12-bit camera data
    stored as uint16 (max <= 4095) gives 12, a dim 16-bit acquisition whose
    maximum happens to stay below 4096 also gives 12 (the data cannot tell the
    two apart; pass ``bit_depth`` to the viewer to enforce one). Negative values
    count the sign bit (int16 data in [-2048, 2047] gives 12, signed). Float
    images whose finite values are all integers (e.g. camera counts converted
    to float32) are treated the same way. The result never exceeds the integer
    dtype's own width.

    Returns
    -------
    (bits, signed) : (int, bool), or None for bool, empty or non-integer data.
    """
    arr = np.asarray(arr)
    if arr.size == 0 or arr.dtype == bool:
        return None
    if np.issubdtype(arr.dtype, np.integer):
        lo, hi = int(arr.min()), int(arr.max())
        # Non-negative data in a signed dtype use at most its magnitude bits
        # (int8 [0, 100] -> 0..127, not 0..255)
        cap = arr.dtype.itemsize * 8 - (1 if np.issubdtype(arr.dtype, np.signedinteger) and lo >= 0 else 0)
    elif np.issubdtype(arr.dtype, np.floating):
        lo, hi = _finite_min(arr), _finite_max(arr)
        if lo is None or max(abs(lo), abs(hi)) >= 2.0 ** 53 or not _is_integer_valued(arr):
            return None
        cap = 64
        lo, hi = int(lo), int(hi)
    else:
        return None
    signed = lo < 0
    # Magnitude bits; a signed type of b bits holds [-2**(b-1), 2**(b-1) - 1].
    needed = max(hi, -lo - 1 if signed else 0).bit_length() + int(signed)
    return _snap_bit_depth(max(needed, 1), cap), signed


def infer_histogram_range(arr, bit_depth=None):
    """
    Value range ``(lo, hi)`` the channel histogram should span, and the bit
    depth it corresponds to.

    bit_depth : None | 'auto' | int | 'dtype' | 'data'
        None / 'auto' (default): floats in [0, 1] (or [-1, 1]) span that
        normalised range; other integer-valued data span the full range of
        their inferred bit depth (`infer_bit_depth`), e.g. 0..4095 for 12-bit
        data in a uint16 array; remaining floats span their data range.
        int: enforce that bit depth (signed if the data go below 0).
        'dtype': the full range of the integer dtype (uint16 -> 0..65535),
        the data range for floats. 'data': the data range.

    Returns
    -------
    (value_range, bits) : value_range is ``(lo, hi)`` for `compute_histogram`
        (integer levels are centred in their bins, so the edges sit half a
        level outside the range), or None to let `compute_histogram` choose;
        bits is the bit depth used, or None.
    """
    arr = np.asarray(arr)
    if bit_depth is None:
        bit_depth = 'auto'
    if arr.dtype == bool:
        return (-0.5, 1.5), 1

    def _levels(bits, signed):
        lo, hi = _bit_depth_range(bits, signed)
        return (lo - 0.5, hi + 0.5), bits

    if isinstance(bit_depth, str):
        mode = bit_depth.lower()
        if mode == 'data':
            lo, hi = _finite_min(arr), _finite_max(arr)
            if lo is None:
                return None, None
            if np.issubdtype(arr.dtype, np.integer):
                return (lo - 0.5, hi + 0.5), None
            return (None, None) if lo == hi else ((lo, hi), None)
        if mode == 'dtype':
            if np.issubdtype(arr.dtype, np.integer):
                info = np.iinfo(arr.dtype)
                return (info.min - 0.5, info.max + 0.5), info.bits
            return None, None
        if mode != 'auto':
            raise ValueError(f"bit_depth must be None, 'auto', 'dtype', 'data' or an int, got {bit_depth!r}")
        if np.issubdtype(arr.dtype, np.floating):
            # Normalised floats (incl. 0/1 masks) keep their [0, 1] / [-1, 1] range
            lo, hi = _finite_min(arr), _finite_max(arr)
            if lo is not None and hi <= 1.0:
                if lo >= 0.0:
                    return (0.0, 1.0), None
                if lo >= -1.0:
                    return (-1.0, 1.0), None
        inferred = infer_bit_depth(arr)
        if inferred is not None:
            return _levels(*inferred)
        return None, None

    if isinstance(bit_depth, (bool, np.bool_)) or not isinstance(bit_depth, (int, np.integer)):
        raise ValueError(f"bit_depth must be None, 'auto', 'dtype', 'data' or an int, got {bit_depth!r}")
    bits = int(bit_depth)
    if not 1 <= bits <= 64:
        raise ValueError(f"bit_depth must be between 1 and 64, got {bits}")
    lo = _finite_min(arr) if arr.size else None
    return _levels(bits, lo is not None and lo < 0)

def _draw_slab_crosshairs(axes, geoms, x_edges, y_edges, z_edges, widths, origin=(0.0, 0.0, 0.0)):
    """
    Draw the slab boundaries on the three ortho panels.

    ``*_edges`` are the (low, high) slab edges and ``widths`` the full
    (x, y, z) extents, all in unrotated physical units measured from
    ``origin``. ``geoms`` maps each plane to the forward transform of its
    panel (a ``_PanelRotation`` or any object with ``forward(x, y)``).
    """
    wx, wy, wz = widths
    ox, oy, oz = origin

    def line(plane, a0, b0, a1, b1):
        xs, ys = geoms[plane].forward(np.array([a0, a1], dtype=float), np.array([b0, b1], dtype=float))
        axes[plane].plot(xs, ys, color='r', ls=':', alpha=0.3)

    for e in x_edges:
        line('xy', e, oy, e, oy + wy)
        line('xz', e, oz, e, oz + wz)
    for e in y_edges:
        line('xy', ox, e, ox + wx, e)
        line('zy', oz, e, oz + wz, e)
    for e in z_edges:
        line('zy', e, oy, e, oy + wy)
        line('xz', ox, e, ox + wx, e)


def _unique_path(filename, default):
    """
    Absolute path for a new export: ``~`` and ``$VAR`` expanded, and a
    numbered suffix (``name_1.svg``, ``name_2.svg``, ...) when the file
    exists, so an export never overwrites a file (D15).
    """
    path = os.path.abspath(os.path.expanduser(os.path.expandvars(filename or default)))
    if not os.path.exists(path):
        return path
    stem, ext = os.path.splitext(path)
    k = 1
    while os.path.exists(f"{stem}_{k}{ext}"):
        k += 1
    return f"{stem}_{k}{ext}"


# File extension -> matplotlib format; text stays editable in SVG / PDF
_EXPORT_RC = {'svg': {'svg.fonttype': 'none'}, 'pdf': {'pdf.fonttype': 42}}


def _export_figure(widget, render, filename, default="figure.svg"):
    """
    Save ``render()`` to ``filename`` for a widget's save button (D15).

    The format follows the extension (svg, pdf, png or any other format
    matplotlib writes; no extension adds '.svg'), at 300 dpi with a tight
    bounding box, with editable text in SVG and PDF. An existing file is
    never overwritten (`_unique_path`). The outcome goes to the widget's
    ``status_msg`` ('saved <absolute path>' or 'error: ...'); a failure also
    warns, a success is logged.
    """
    name = filename or default
    # Cleared first, so a repeated outcome (the same error twice) still
    # reaches the front end, which shows 'saving…' until status_msg changes.
    widget.status_msg = ""
    try:
        fig = render()
        if not fig:
            raise RuntimeError("nothing to save")
        if not os.path.splitext(name)[1]:
            name = name + '.svg'
        fmt = os.path.splitext(name)[1][1:].lower()
        if fmt not in fig.canvas.get_supported_filetypes():
            raise ValueError(f"unsupported file extension '.{fmt}' (use .svg, .pdf or .png)")
        path = _unique_path(name, default)
        with matplotlib.rc_context(_EXPORT_RC.get(fmt, {})):
            fig.savefig(path, format=fmt, dpi=300, bbox_inches='tight')
    except Exception as e:
        warnings.warn(f"Error saving {name}: {e}", UserWarning, stacklevel=3)
        widget.status_msg = f"error: could not save {name}: {e}"
        return None
    _log.info("Saved to %s", path)
    widget.status_msg = f"saved {path}"
    return path



def _channel_colors_from_coord(values, stacklevel=3):
    """Channel colours from a ``color`` coordinate (names, hex or RGB tuples), or None.

    Entries that are neither a colour nor a colormap name (e.g. '' or NaN for
    channels without a colour) take the default palette colour, with a
    warning when the entry is not empty. Changed (D03, 2026-11): RGB tuples
    are used (they were silently ignored, as was the whole coordinate when
    one entry was unusable).
    """
    specs = []
    for v in list(values):
        try:
            specs.append(channel_spec(v))
        except (TypeError, ValueError):
            if not (v is None or (isinstance(v, str) and not v) or (isinstance(v, float) and np.isnan(v))):
                warnings.warn(f"channel colour {v!r} is not a colour or colormap name; using the default.",
                              UserWarning, stacklevel=stacklevel)
            specs.append(None)
    if all(s is None for s in specs):
        return None
    defaults = [c for c in PALETTE if c not in specs] or PALETTE
    fill = iter(defaults * (len(specs) // len(defaults) + 1))
    return [s if s is not None else next(fill) for s in specs]


def _viewer_input_from_xarray(im, colormap, channel_labels, pixel_sizes):
    """Unpack an xarray.DataArray (e.g. STCZYX from ``image_io``) for the ortho viewers.

    Dims other than C, Z, Y, X must have size 1 (select first, e.g.
    ``da.isel(S=0, T=0)``). Channel labels default to the ``C`` coordinate,
    colours to a ``color`` coordinate along ``C`` (``image_io.set_channel_info``),
    and pixel sizes to the calibrated coordinates (``get_stczyx_pixel_sizes``).
    Explicit arguments always win. Non-xarray inputs are returned unchanged.
    """
    if not (hasattr(im, "dims") and hasattr(im, "isel") and hasattr(im, "coords")):
        return im, colormap, channel_labels, pixel_sizes
    da = im
    for d in list(da.dims):
        if d not in ("C", "Z", "Y", "X"):
            if da.sizes[d] != 1:
                raise ValueError(
                    f"dimension {d!r} has size {da.sizes[d]}; select one index first, e.g. da.isel({d}=0)"
                )
            da = da.isel({d: 0})
    if not {"Y", "X"} <= set(da.dims):
        raise ValueError(f"DataArray needs Y and X dimensions, got {tuple(da.dims)}")
    if pixel_sizes is None:
        from .image_io import get_stczyx_pixel_sizes
        ps = get_stczyx_pixel_sizes(da)
        if any(ps.get(a) is not None for a in ("Z", "Y", "X")):
            pixel_sizes = {a: ps[a] for a in ("Z", "Y", "X") if ps.get(a) is not None}
            if ps.get("unit"):
                pixel_sizes["unit"] = ps["unit"]
    spatial = [d for d in ("Z", "Y", "X") if d in da.dims]
    if "C" not in da.dims:
        return np.asarray(da.transpose(*spatial).values), colormap, channel_labels, pixel_sizes
    da = da.transpose("C", *spatial)
    if channel_labels is None and "C" in da.coords:
        channel_labels = [str(c) for c in da.coords["C"].values]
    if colormap is None and "color" in da.coords and da.coords["color"].dims == ("C",):
        colormap = _channel_colors_from_coord(da.coords["color"].values, stacklevel=4)
    channels = [np.asarray(da.isel(C=i).values) for i in range(da.sizes["C"])]
    return channels, colormap, channel_labels, pixel_sizes



def _ortho_input(im, colormap=None, channel_labels=None, pixel_sizes=None, channel_axis=None):
    """
    One input normaliser for every ortho viewer (D12).

    Returns ``(image, colormap, channel_labels, pixel_sizes)`` where image is
    a 3D (Z, Y, X) array or a list of them (channels):

    - an ``xarray.DataArray`` goes through `_viewer_input_from_xarray`
      (channel labels, colours and pixel sizes from its coordinates;
      explicit arguments win);
    - a tuple of channels becomes a list;
    - an ndarray with ``channel_axis`` is split along that axis; a 4D
      ndarray without it raises ValueError (CZYX or TZYX cannot be told
      apart, so the channel axis is never guessed);
    - 2D (YX) images get a Z axis of length 1.
    """
    if hasattr(im, "dims") and hasattr(im, "isel") and hasattr(im, "coords"):
        im, colormap, channel_labels, pixel_sizes = _viewer_input_from_xarray(
            im, colormap, channel_labels, pixel_sizes)
    elif isinstance(im, tuple):
        im = list(im)
    if not isinstance(im, list):
        im = np.asarray(im)
        if channel_axis is not None:
            im = [np.asarray(c) for c in np.moveaxis(im, channel_axis, 0)]
        elif im.ndim > 3:
            raise ValueError(
                f"got a {im.ndim}D array {im.shape}: pass channel_axis= to split channels "
                "(e.g. channel_axis=0 for CZYX), or a list of 3D arrays.")
    if isinstance(im, list):
        im = [np.asarray(c) for c in im]
        if any(c.ndim not in (2, 3) for c in im):
            raise ValueError(f"each channel must be a 2D or 3D array, got shapes {[c.shape for c in im]}")
        im = [c[np.newaxis] if c.ndim == 2 else c for c in im]
    elif im.ndim == 2:
        im = im[np.newaxis]
    elif im.ndim != 3:
        raise ValueError(f"expected a 2D or 3D image, got shape {im.shape}")
    return im, colormap, channel_labels, pixel_sizes



def _pad_list(value, n, default):
    """Normalise a scalar, None, or sequence into a list of length ``n``."""
    if value is None:
        return [default] * n
    if isinstance(value, (list, tuple)):
        if len(value) >= n:
            return list(value[:n])
        return list(value) + [default] * (n - len(value))
    return [value] * n
