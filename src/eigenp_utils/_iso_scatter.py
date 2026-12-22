# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "anywidget",
#     "matplotlib",
#     "numpy",
#     "traitlets",
# ]
# ///
"""Interactive isometric 3D scatter viewer widget.

Internal module backing :mod:`eigenp_utils.tnia_plotting_anywidgets`.
"""

import base64
import io
import pathlib
import warnings

import anywidget
import matplotlib
from matplotlib import gridspec
import numpy as np
import traitlets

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

try:
    from . import _ortho_scatter as _os
except ImportError:  # standalone PEP 723 run: load sibling module
    import importlib.util as _ilu
    import sys as _sys
    _sib_name = '_eigenp_ortho_scatter'
    if _sib_name in _sys.modules:
        _os = _sys.modules[_sib_name]
    else:
        _spec = _ilu.spec_from_file_location(
            _sib_name, pathlib.Path(__file__).resolve().with_name('_ortho_scatter.py'))
        _os = _ilu.module_from_spec(_spec)
        _sys.modules[_sib_name] = _os
        _spec.loader.exec_module(_os)

_export_figure = _or._export_figure
_new_figure = _or._new_figure
_viewer_pixel_sizes = _or._viewer_pixel_sizes

_MAX_AUTO_CATEGORIES = _os._MAX_AUTO_CATEGORIES
_finite_points = _os._finite_points

class IsoScatterWidget(anywidget.AnyWidget):
    _esm = _ASSET_DIR.joinpath("iso_scatter.js").read_text(encoding="utf-8")
    # The light viewer theme shared with the ortho viewers
    _css = _ASSET_DIR.joinpath("tnia_plotting_anywidgets.css").read_text(encoding="utf-8")

    image_data = traitlets.Unicode().tag(sync=True)
    # Monotonic acknowledgement echoed after every interactive render for
    # latest-wins JS slider backpressure.
    render_seq = traitlets.Int(0).tag(sync=True)
    elev = traitlets.Float(30).tag(sync=True)
    azim = traitlets.Float(-60).tag(sync=True)
    save_filename = traitlets.Unicode("iso_scatter.svg").tag(sync=True)
    save_trigger = traitlets.Int(0).tag(sync=True)
    # Outcome of the last export, shown in the widget (D15)
    status_msg = traitlets.Unicode("").tag(sync=True)

    def __init__(self, X, Y, Z, color=None, figsize=(10, 8),
                 point_size=5, alpha=0.6, cmap='viridis', max_points=10000,
                 title=None, pixel_sizes=None, channel_labels=None, seed=0):
        """
        Isometric scatter widget of X, Y, Z coordinates (see `show_iso_scatter`).

        Changed (2026-12): retired ``sxy``/``sz`` kwargs are removed (use
        ``pixel_sizes``); ``render_seq`` is echoed after every interactive
        render for latest-wins slider backpressure; points are pre-centred once
        at init.
        """
        super().__init__()

        # Store ORIGINAL Data
        self.X_orig = np.asarray(X)
        self.Y_orig = np.asarray(Y)
        self.Z_orig = np.asarray(Z)

        # Determine color mode and convert to numpy array immediately
        self.is_continuous = False
        self.is_categorical = False

        # A single colour (color='red', the matplotlib idiom) colours every point
        self.fixed_color = None
        if color is not None and np.ndim(color) == 0 and matplotlib.colors.is_color_like(color):
            self.fixed_color = color
            color = None

        self.color = np.asarray(color) if color is not None else None

        # Points with a non-finite coordinate cannot be placed (and would make
        # the centroid and radius NaN); drop them with their colour values.
        self.X_orig, self.Y_orig, self.Z_orig, self.color = _finite_points(
            self.X_orig, self.Y_orig, self.Z_orig, self.color)

        # Handle empty data
        if len(self.X_orig) == 0:
            self.cx, self.cy, self.cz = 0, 0, 0
            self._centered_points = np.empty((0, 3), dtype=float)
            self.max_radius = 1.0
            (pz, py, px), _, _ = _viewer_pixel_sizes(pixel_sizes)
            self.sx = px
            self.sy = py
            self.sz = pz
            self.figsize = figsize
            self.point_size = point_size
            self.alpha = alpha
            self.cmap = cmap
            self.title = title
            self.legend_names = None
            self.observe(self._render_wrapper, names=['elev', 'azim'])
            self.observe(self._save_svg, names='save_trigger')
            self._render_wrapper(None)
            return

        # Subsample if needed
        if len(self.X_orig) > max_points:
            warnings.warn(f"IsoScatter: showing a random subset of {max_points} of {len(self.X_orig)} points "
                          f"(max_points={max_points}); raise max_points to show more.",
                          UserWarning, stacklevel=2)
            idx = np.random.default_rng(seed).choice(len(self.X_orig), max_points, replace=False)
            self.X_orig = self.X_orig[idx]
            self.Y_orig = self.Y_orig[idx]
            self.Z_orig = self.Z_orig[idx]
            if self.color is not None:
                self.color = self.color[idx]

        (pz, py, px), _, _ = _viewer_pixel_sizes(pixel_sizes)
        self.sx = px
        self.sy = py
        self.sz = pz
        self.channel_labels_input = channel_labels
        self.figsize = figsize
        self.point_size = point_size
        self.alpha = alpha
        self.cmap = cmap
        self.title = title

        # Calculate centroid and pre-centre points once for fast rotation renders.
        self.cx = (self.X_orig.min() + self.X_orig.max()) / 2
        self.cy = (self.Y_orig.min() + self.Y_orig.max()) / 2
        self.cz = (self.Z_orig.min() + self.Z_orig.max()) / 2

        dx = (self.X_orig - self.cx) * self.sx
        dy = (self.Y_orig - self.cy) * self.sy
        dz = (self.Z_orig - self.cz) * self.sz
        self._centered_points = np.stack([dx, dy, dz], axis=1)
        dists = np.sqrt(dx**2 + dy**2 + dz**2)
        self.max_radius = dists.max() * 1.05  # 5% buffer
        if not self.max_radius > 0:
            self.max_radius = max(self.sx, self.sy, self.sz)

        # Analyze color types (after subsampling)
        if self.color is not None:
            n_unique = len(np.unique(self.color)) if self.color.dtype.kind in 'iub' else 0
            if n_unique > _MAX_AUTO_CATEGORIES:
                warnings.warn(f"IsoScatter: color has {n_unique} distinct integer values (more than "
                              f"{_MAX_AUTO_CATEGORIES}); drawing it as continuous values. Pass float values "
                              f"to silence this.", UserWarning, stacklevel=2)
                self.color = self.color.astype(float)
            if np.issubdtype(self.color.dtype, np.floating):
                self.is_continuous = True
            else:
                self.is_categorical = True
                self.unique_cats = np.unique(self.color)
                n_cats = len(self.unique_cats)
                base_cmap = matplotlib.colormaps['tab20' if n_cats > 10 else 'tab10']
                self.cat_color_map = {cat: base_cmap(i % base_cmap.N) for i, cat in enumerate(self.unique_cats)}
                self.c_mapped = [self.cat_color_map[c] for c in self.color]
        self.legend_names = self._legend_names(channel_labels)

        self.observe(self._render_wrapper, names=['elev', 'azim'])
        self.observe(self._save_svg, names='save_trigger')

        self._render_wrapper(None)

    def _legend_names(self, channel_labels):
        """Legend entry names per category, or the colorbar label (``channel_labels``, D16)."""
        if self.is_continuous:
            if channel_labels is None:
                return 'Value'
            if not isinstance(channel_labels, str):
                raise ValueError("channel_labels for continuous colours must be one string (the colorbar label)")
            return channel_labels
        if not self.is_categorical:
            return None
        cats = list(self.unique_cats)
        if channel_labels is None:
            return {cat: str(cat) for cat in cats}
        if isinstance(channel_labels, dict):
            return {cat: str(channel_labels.get(cat, cat)) for cat in cats}
        if isinstance(channel_labels, str) or len(channel_labels) != len(cats):
            raise ValueError(f"channel_labels must be a dict {{label: name}} or a sequence of {len(cats)} names "
                             f"(one per category, in sorted label order {cats})")
        return {cat: str(name) for cat, name in zip(cats, channel_labels)}

    def _render_wrapper(self, change):
        # The figure is a plain matplotlib Figure (never registered with
        # pyplot), so a failed encode leaks nothing.
        interactive = change is not None
        try:
            fig = self._render()
            if fig:
                buf = io.BytesIO()
                fig.savefig(buf, format='png', bbox_inches='tight', dpi=100, pil_kwargs={'compress_level': 1})
                self.image_data = base64.b64encode(buf.getvalue()).decode('utf-8')
        finally:
            if interactive:
                self.render_seq += 1

    def _save_svg(self, change):
        """The figure to ``save_filename`` (see `_export_figure`); outcome in ``status_msg``."""
        _export_figure(self, self._render, self.save_filename)

    def _get_rotation_matrix(self, elev_deg, azim_deg):
        # Convert to radians
        elev = np.radians(elev_deg)
        azim = np.radians(azim_deg)

        # Rotation around Z (Azimuth)
        Rz = np.array([
            [np.cos(azim), -np.sin(azim), 0],
            [np.sin(azim),  np.cos(azim), 0],
            [0,             0,            1]
        ])

        # Rotation around X (Elevation) - or Y?
        # Usually Elevation is tilting up/down.
        # If Z is up, X is right, Y is forward (or similar).
        # Rotation around X tilts Y and Z.
        Rx = np.array([
            [1, 0,             0],
            [0, np.cos(elev), -np.sin(elev)],
            [0, np.sin(elev),  np.cos(elev)]
        ])

        # Combined Rotation
        return Rx @ Rz

    def _render(self):
        fig = _new_figure(figsize=self.figsize, facecolor='white', layout='tight')

        # Layout: 3 Rows, 2 Columns
        # Row 0 (Span 2): 3D Scatter
        # Row 1 (0): Side View (Y-Z)
        # Row 1 (1): Front View (X-Z)
        # Row 2 (0): Top View (X-Y)
        # Row 2 (1): Legend
        gs = gridspec.GridSpec(3, 2, width_ratios=[1, 1], height_ratios=[1.5, 1, 1], figure=fig)

        # Handle Empty Data
        if self.X_orig.size == 0:
            fig.text(0.5, 0.5, "No Data", ha='center', va='center')
            return fig

        # 1. Apply Rotation to pre-centred physical coordinates
        R = self._get_rotation_matrix(self.elev, self.azim)
        points_rot = self._centered_points @ R.T  # N x 3

        Xs, Ys, Zs = points_rot[:, 0], points_rot[:, 1], points_rot[:, 2]

        # Common scatter args
        scatter_kwargs = {
            's': self.point_size,
            'alpha': self.alpha,
        }

        if self.is_continuous:
            scatter_kwargs['c'] = self.color
            scatter_kwargs['cmap'] = self.cmap
        elif self.is_categorical:
            scatter_kwargs['c'] = self.c_mapped
        else:
            scatter_kwargs['c'] = 'gray' if self.fixed_color is None else self.fixed_color

        # Global Limits
        lim = self.max_radius
        # Limits: [-lim, lim]

        # --- 3D Plot (Row 0, Span 2) ---
        ax3d = fig.add_subplot(gs[0, :], projection='3d')
        p3d = ax3d.scatter(Xs, Ys, Zs, **scatter_kwargs)

        # Fix Camera
        ax3d.view_init(elev=20, azim=-45)

        ax3d.set_xlim([-lim, lim])
        ax3d.set_ylim([-lim, lim])
        ax3d.set_zlim([-lim, lim])
        ax3d.set_box_aspect((1, 1, 1))
        ax3d.set_xlabel('X')
        ax3d.set_ylabel('Y')
        ax3d.set_zlabel('Z')

        # --- Side Projection (Row 1, Left) ---
        # Z vs Y (Y on horizontal, Z on vertical)
        ax_yz = fig.add_subplot(gs[1, 0])
        ax_yz.scatter(Ys, Zs, **scatter_kwargs)
        ax_yz.set_aspect('equal')
        ax_yz.set_xlim([-lim, lim])
        ax_yz.set_ylim([-lim, lim])
        ax_yz.set_xlabel('Y')
        ax_yz.set_ylabel('Z')
        ax_yz.set_title("Side View (Y-Z)")
        ax_yz.grid(True, linestyle=':', alpha=0.6)

        # --- Front Projection (Row 1, Right) ---
        # Z vs X (X on horizontal, Z on vertical)
        ax_xz = fig.add_subplot(gs[1, 1])
        ax_xz.scatter(Xs, Zs, **scatter_kwargs)
        ax_xz.set_aspect('equal')
        ax_xz.set_xlim([-lim, lim])
        ax_xz.set_ylim([-lim, lim])
        ax_xz.set_xlabel('X')
        ax_xz.set_ylabel('Z')
        ax_xz.set_title("Front View (X-Z)")
        ax_xz.grid(True, linestyle=':', alpha=0.6)

        # --- Top Projection (Row 2, Left) ---
        # Y vs X (X horizontal, Y vertical)
        ax_yx = fig.add_subplot(gs[2, 0])
        ax_yx.scatter(Xs, Ys, **scatter_kwargs)
        ax_yx.set_aspect('equal')
        ax_yx.set_xlim([-lim, lim])
        ax_yx.set_ylim([-lim, lim])
        ax_yx.set_xlabel('X')
        ax_yx.set_ylabel('Y')
        ax_yx.set_title("Top View (X-Y)")
        ax_yx.grid(True, linestyle=':', alpha=0.6)

        # --- Legend (Row 2, Right) ---
        ax_leg = fig.add_subplot(gs[2, 1])
        ax_leg.axis('off')

        if self.is_continuous:
            # Safely add colorbar only if collection exists
            if hasattr(p3d, 'cmap'):
                cbar = fig.colorbar(p3d, ax=ax_leg, fraction=0.8, pad=0.05, aspect=20)
                cbar.set_label(self.legend_names)
        elif self.is_categorical:
            handles = [
                matplotlib.lines.Line2D([0], [0], marker='o', color='w',
                                        markerfacecolor=self.cat_color_map[cat],
                                        markersize=10, label=self.legend_names[cat])
                for cat in self.unique_cats
            ]
            ax_leg.legend(handles=handles, loc='center', title="Categories", frameon=False)

        if self.title:
            fig.suptitle(self.title, fontsize=16)

        return fig

def show_iso_scatter(
    X, Y, Z,
    color=None,
    figsize=(10, 8),
    point_size=5,
    alpha=0.6,
    cmap='viridis',
    max_points=10000,
    title=None,
    pixel_sizes=None,
    seed=0,
    channel_labels=None,
):
    """
    Displays an interactive isometric scatter plot widget.

    Parameters
    ----------
    X, Y, Z : array-like
        Coordinates of points. Points with a non-finite coordinate are
        dropped (with a warning), together with their ``color`` values.
    color : array-like or color, optional
        One value per point: floats are mapped through ``cmap`` (continuous);
        integers (up to 64 distinct values), bools and strings are categories
        (one colour per distinct label, with a legend); integers with more
        distinct values are drawn as continuous, with a UserWarning. Or a
        single matplotlib colour (e.g. ``'red'``) for every point.
    pixel_sizes : tuple or dict, optional
        (Z, Y, X) pixel sizes, or a dict with 'Z', 'Y', 'X' keys.
    figsize : tuple
        Size of the rendered figure.
    point_size : int
        Size of scatter points.
    alpha : float
        Transparency of points.
    cmap : str
        Colormap for continuous data.
    max_points : int
        Maximum number of points to render (random subsampling, with a
        UserWarning, if exceeded).
    title : str, optional
        Plot title.
    seed : int or None
        Seed of the subsampling (default 0, reproducible; None for a fresh draw).
    channel_labels : dict, sequence or str, optional
        Legend names of the categories: ``{label: name}`` or one name per
        category in sorted label order. For continuous colours, one string:
        the colorbar label (default 'Value').

    Changed (2026-12): retired ``sxy``/``sz`` kwargs are removed (use
    ``pixel_sizes``); elevation/azimuth sliders use latest-wins backpressure.
    """
    return IsoScatterWidget(
        X, Y, Z,
        color=color,
        figsize=figsize,
        point_size=point_size,
        alpha=alpha,
        cmap=cmap,
        max_points=max_points,
        title=title,
        pixel_sizes=pixel_sizes,
        seed=seed,
        channel_labels=channel_labels,
    )
