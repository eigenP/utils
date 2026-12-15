"""Reference renders of the ortho viewers with µm-calibrated pixel sizes (D01 negative control).

``render_um_reference()`` draws the same small volumes through ``show_zyx_max``
(single channel and two channels) and ``TNIASliceWidget`` with explicit display
settings, so that only the pixel-size handling can change the output. The
fixture ``tnia_um_reference.npz`` next to this file holds what this function
returns on the base commit af8d252 (before the shared conventions module).
To regenerate it, run the script with the base commit's package first on the path,
from the repository root (it overwrites the fixture):

    git worktree add --detach /tmp/af8d252 af8d252
    PYTHONPATH=/tmp/af8d252/src python tests/_tnia_um_reference.py
    git worktree remove /tmp/af8d252

The rendered image is recorded as the SHA-256 of its decoded RGBA pixels
(``*_rgba_sha256``, with ``*_rgba_shape``), not of the PNG file, and the render
is pinned to Matplotlib's built-in rcParams with DejaVu Sans
(``_PINNED_RC``). Both guard against the machine rather than the code:

* a ``matplotlibrc`` (``$MATPLOTLIBRC``, ``~/.config/matplotlib``) or a style left
  active by another test changes the pixels; ``text.hinting: no_hinting``, for
  one, changes every glyph edge, and an installed Inter font listed in
  ``font.family`` changes the glyphs themselves;
* the PNG bytes also depend on the deflate implementation Pillow was built with
  (stock zlib and zlib-ng give different streams for the same pixels), whereas the
  decoded pixels do not.

The pixels still depend on Matplotlib's rasteriser and on the FreeType it
renders text with, so the fixture records both versions and the test compares
the pixel hashes only when they match (2026-12: fixture from matplotlib
3.11.2 / FreeType 2.14.3, the PyPI wheel).
"""

import hashlib
import io
import pathlib

import matplotlib
import numpy as np

FIXTURE = pathlib.Path(__file__).with_name("tnia_um_reference.npz")

# Applied on top of Matplotlib's built-in defaults (``style.context("default")``),
# so neither the machine's matplotlibrc nor its installed fonts reach the render.
_PINNED_RC = {"font.family": ["DejaVu Sans"]}
_DPI = 40


def renderer_versions():
    """(matplotlib version, FreeType version): what the pixel hashes depend on."""
    from matplotlib import ft2font
    return matplotlib.__version__, ft2font.__freetype_version__


def rgba_record(fig, prefix):
    """Shape and SHA-256 of the figure's decoded RGBA pixels at the reference dpi.

    The figure goes through the PNG writer as before (so the hashes describe the
    pixels of the PNG the fixture used to hash) and is decoded again: the hash
    no longer depends on how the PNG's deflate stream was compressed.
    """
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=_DPI)
    buf.seek(0)
    rgba = np.asarray(Image.open(buf).convert("RGBA"))
    return {
        f"{prefix}_rgba_shape": np.asarray(rgba.shape),
        f"{prefix}_rgba_sha256": np.array(hashlib.sha256(np.ascontiguousarray(rgba).tobytes()).hexdigest()),
    }


def _volume():
    rng = np.random.default_rng(42)
    vol = rng.integers(0, 1000, (6, 20, 30)).astype(np.uint16)
    vol[3, 5:9, 10:16] = 3000
    return vol


def _figure_record(fig, prefix):
    """Panel arrays, extents, axes positions and the scale-bar label of a figure."""
    out = {}
    for name in ("axXY", "axXZ", "axZY"):
        ax = getattr(fig, name)
        im = ax.images[0]
        out[f"{prefix}_{name}_array"] = np.asarray(im.get_array(), dtype=float)
        out[f"{prefix}_{name}_extent"] = np.asarray(im.get_extent(), dtype=float)
        out[f"{prefix}_{name}_position"] = np.asarray(ax.get_position().bounds, dtype=float)
        if im.get_array().ndim == 2:
            out[f"{prefix}_{name}_clim"] = np.asarray(im.get_clim(), dtype=float)
    out[f"{prefix}_label"] = np.array([t.get_text() for t in fig.axXY.texts])
    out.update(rgba_record(fig, prefix))
    return out


def render_um_reference():
    """Dict of reference arrays (see module docstring), rendered under ``_PINNED_RC``."""
    import matplotlib.style
    with matplotlib.style.context("default"), matplotlib.rc_context(_PINNED_RC):
        return _render()


def _render():
    import matplotlib.pyplot as plt
    from eigenp_utils.tnia_plotting_anywidgets import TNIASliceWidget, show_zyx_max

    vol = _volume()
    ps = {"Z": 2.0, "Y": 0.5, "X": 0.5, "unit": "µm"}
    mpl_version, freetype_version = renderer_versions()
    rec = {"matplotlib_version": np.array(mpl_version), "freetype_version": np.array(freetype_version)}

    fig = show_zyx_max(vol, pixel_sizes=ps, figsize=(4, 4), colormap="gray", vmin=0, vmax=3000)
    rec.update(_figure_record(fig, "single"))
    plt.close(fig)

    other = (vol[:, ::-1, :] // 2).copy()
    fig = show_zyx_max([vol, other], pixel_sizes=(2.0, 0.5, 0.5), figsize=(4, 4),
                       colormap=["magenta", "lime"], vmin=[0, 0], vmax=[3000, 1500])
    rec.update(_figure_record(fig, "multi"))
    plt.close(fig)

    # The channel-label font is pinned to the base commit's automatic size for
    # a 4-inch figure (4 * 72 * 0.035 pt): R1-23 later changed the automatic
    # size, which is not what this pixel-size control is about.
    w = TNIASliceWidget(vol, pixel_sizes=ps, figsize=(4, 4), colormap="white", vmin=0, vmax=2500,
                        channel_label_fontsize_pt=4 * 72 * 0.035)
    fig = w._render()
    rec.update(_figure_record(fig, "widget"))
    plt.close(fig)
    return rec


if __name__ == "__main__":
    np.savez_compressed(FIXTURE, **render_um_reference())
    print(f"wrote {FIXTURE}")
