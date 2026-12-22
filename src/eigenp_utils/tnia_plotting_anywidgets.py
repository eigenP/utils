# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "anywidget",
#     "matplotlib",
#     "numpy",
#     "scipy",
#     "traitlets",
# ]
# ///
"""Static and interactive orthogonal/scatter viewers (Matplotlib and AnyWidget).

This module is the public façade over four cohesive internal modules:

- ``_ortho_render.py`` — pixel-size/input normalization, physical panel rotation
  (``_PanelRotation`` / ``_PointRotation``), channel compositing
  (``_composite``, ``create_multichannel_rgb``, ``blend_colors``), slab
  projectors (including ``_attenuated_mip``), histograms/bit-depth inference,
  shared Matplotlib layout (``_create_ortho_figure``), scale bar, crosshairs,
  figure export, and static viewers (``show_zyx*``).
- ``_ortho_widgets.py`` — ``TNIAWidgetBase``, ``TNIASliceWidget``,
  ``TNIAAnnotatorWidget``, and their factory functions.
- ``_ortho_scatter.py`` — scatter channel classification, ``TNIAScatterWidget``,
  and ``show_zyx_max_scatter_interactive``.
- ``_iso_scatter.py`` — ``IsoScatterWidget`` and ``show_iso_scatter``.

Design & Invariants
-------------------
- **Layout & sizing**: Ortho viewers place panels via ``_create_ortho_figure``
  (``fig.add_axes`` from physical extents, ``gap_in = 1/16`` in; ``figsize=None``
  fits a 10 in box for static views and 8 in for widgets). Named figure attrs:
  ``fig.axXY``, ``fig.axZY``, ``fig.axXZ``, ``fig.axBar``, ``fig.axLabels``.
- **Compositing & blending (2026-12)**: ``blending=None`` defaults to
  ``'additive'`` for plain colours and dark-start colormaps, and ``'minimum'``
  (white canvas, inverted default palette) when every colormap starts at white.
  A mix of white- and dark-start colormaps warns and uses ``'additive'``.
  ``create_multichannel_rgb`` and ``create_multichannel_rgb_cmap`` both default
  to ``blend='additive'``. ``blending`` is a synced GUI dropdown on all ortho
  viewers; switching to/from ``'minimum'`` re-resolves default channel slots
  (preserving explicit colours and the annotator's ``Annotations`` channel).
- **Projection & attenuation (2026-12)**: ``projection`` (``'mip'``,
  ``'attenuated_mip'``, ``'average'``, ``'minip'``) and ``attenuation``
  (finite ``>= 0``, napari default ``0.05``) are synced traits and GUI controls
  on ``TNIASliceWidget`` and ``TNIAAnnotatorWidget``; the attenuation slider
  appears only when ``projection == 'attenuated_mip'``.
- **Slabs & retired 0.1.0 API (2026-12)**: Inclusive ``x_start..z_end`` is the
  sole slab state; legacy ``x_s..z_t`` traits, ``_syncing_traits``,
  ``colors=``, ``sxy``/``sz``, ``x_s..z_t`` kwargs, and ``tnia_plotting_3d``
  are removed.
- **Interactive performance & backpressure (2026-12)**: Python rendering stays
  stateless and encodes interactive preview PNGs with
  ``pil_kwargs={'compress_level': 1}`` (exports keep 300 dpi default). Every
  interactive ``_render_wrapper`` call increments ``render_seq`` in a
  ``finally:`` block (even on deduplication or error). Both
  ``tnia_plotting_anywidgets.js`` and ``iso_scatter.js`` gate slider drags and
  key repeats through a latest-wins ``createRenderGate`` so at most one render
  is in flight at a time.
- **Chrome & standalone assets**: Always white/light (``color-scheme: light``).
  Load JS/CSS via ``Path(__file__).parent`` so modules run standalone with
  PEP 723 metadata.
"""

import pathlib


def _load_sibling(name, alias):
    """Load a sibling internal module when run outside the package (PEP 723)."""
    import importlib.util
    import sys

    if alias in sys.modules:
        return sys.modules[alias]
    path = pathlib.Path(__file__).resolve().with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


try:
    from . import (
        _iso_scatter as _is,
        _ortho_render as _or,
        _ortho_scatter as _os,
        _ortho_widgets as _ow,
    )
except ImportError:
    _or = _load_sibling("_ortho_render", "_eigenp_ortho_render")
    _ow = _load_sibling("_ortho_widgets", "_eigenp_ortho_widgets")
    _os = _load_sibling("_ortho_scatter", "_eigenp_ortho_scatter")
    _is = _load_sibling("_iso_scatter", "_eigenp_iso_scatter")

# Static rendering, compositing, rotation, and histogram helpers
_attenuated_mip = _or._attenuated_mip
_channel_colormaps = _or._channel_colormaps
_channel_colors_from_coord = _or._channel_colors_from_coord
_create_ortho_figure = _or._create_ortho_figure
_get_rotated_line = _or._get_rotated_line
_gui_channel_color = _or._gui_channel_color
_is_integer_valued = _or._is_integer_valued
_nan_mean_projection = _or._nan_mean_projection
_ortho_input = _or._ortho_input
_PanelRotation = _or._PanelRotation
_parse_zyx_tuple_or_dict = _or._parse_zyx_tuple_or_dict
_PointRotation = _or._PointRotation
_projector_for = _or._projector_for
_resolve_channels = _or._resolve_channels
_robust_max = _or._robust_max
_rotate_expand = _or._rotate_expand
_viewer_input_from_xarray = _or._viewer_input_from_xarray
black_to = _or.black_to
blend_colors = _or.blend_colors
compute_histogram = _or.compute_histogram
create_multichannel_rgb = _or.create_multichannel_rgb
create_multichannel_rgb_cmap = _or.create_multichannel_rgb_cmap
get_gui_channel_color = _or.get_gui_channel_color
infer_bit_depth = _or.infer_bit_depth
infer_histogram_range = _or.infer_histogram_range
is_colormap = _or.is_colormap
resolve_color = _or.resolve_color
show_zyx = _or.show_zyx
show_zyx_max = _or.show_zyx_max
show_zyx_max_slabs = _or.show_zyx_max_slabs
show_zyx_projection = _or.show_zyx_projection
show_zyx_projection_slabs = _or.show_zyx_projection_slabs
show_zyx_slice = _or.show_zyx_slice
white_to = _or.white_to

# Interactive image and annotator widgets
_prepare_viewer_args = _ow._prepare_viewer_args
TNIAAnnotatorWidget = _ow.TNIAAnnotatorWidget
TNIASliceWidget = _ow.TNIASliceWidget
TNIAWidgetBase = _ow.TNIAWidgetBase
show_zyx_max_slice_interactive = _ow.show_zyx_max_slice_interactive
show_zyx_max_slice_interactive_point_annotator = _ow.show_zyx_max_slice_interactive_point_annotator

# Interactive ortho scatter widget
_classify_scatter_channels = _os._classify_scatter_channels
TNIAScatterWidget = _os.TNIAScatterWidget
show_zyx_max_scatter_interactive = _os.show_zyx_max_scatter_interactive

# Interactive isometric scatter widget
IsoScatterWidget = _is.IsoScatterWidget
show_iso_scatter = _is.show_iso_scatter

__all__ = [
    "is_colormap",
    "resolve_color",
    "get_gui_channel_color",
    "black_to",
    "white_to",
    "blend_colors",
    "compute_histogram",
    "infer_bit_depth",
    "infer_histogram_range",
    "show_zyx",
    "show_zyx_slice",
    "show_zyx_max",
    "show_zyx_projection",
    "show_zyx_max_slabs",
    "show_zyx_projection_slabs",
    "create_multichannel_rgb",
    "create_multichannel_rgb_cmap",
    "TNIAWidgetBase",
    "TNIASliceWidget",
    "TNIAAnnotatorWidget",
    "TNIAScatterWidget",
    "IsoScatterWidget",
    "show_zyx_max_slice_interactive",
    "show_zyx_max_slice_interactive_point_annotator",
    "show_zyx_max_scatter_interactive",
    "show_iso_scatter",
]
