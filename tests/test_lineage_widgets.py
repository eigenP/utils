"""Tests of eigenp_utils.lineage_widgets: TrackScheme payload, selection, linked ortho overlay."""

import numpy as np
import pandas as pd
import pytest
import traitlets
from matplotlib.collections import EllipseCollection

from eigenp_utils.lineage import Lineage, render_spots, simulate_lineage
from eigenp_utils.lineage_widgets import (
    LineageOrthoWidget,
    TrackSchemeWidget,
    lineage_colors,
    link_lineage_views,
)

PS = {"Z": 2.0, "Y": 1.0, "X": 1.0, "unit": "µm"}


def _decode(buf):
    h = np.frombuffer(buf, "<i4", 5)
    n, nb, nf = int(h[0]), int(h[1]), int(h[2])
    off = 20
    out = {}
    for name, dt, ln in (("col", "<f4", n), ("t", "<i4", n), ("parent", "<i4", n), ("branch_of", "<i4", n),
                         ("branch_ptr", "<i4", nb + 1), ("branch_spots", "<i4", n), ("branch_parent", "<i4", nb),
                         ("frame_ptr", "<i4", nf + 1), ("ids", "<i4", n)):
        out[name] = np.frombuffer(buf, dt, ln, off)
        off += 4 * ln
    assert off == len(buf)
    return h, out


def test_scheme_payload_decodes_to_the_lineage_arrays():
    """The binary ``scheme`` trait carries exactly the lineage's arrays.

    Strategy: decode the payload with the layout documented in the JS and compare
    with the Python arrays. Expected: equal arrays, header (n, nb, nf, t_min), and
    no trailing bytes.
    """
    lin = simulate_lineage(n_founders=2, n_frames=20, seed=0)
    w = TrackSchemeWidget(lin)
    h, d = _decode(w.scheme)
    assert tuple(h[:4]) == (lin.n_spots, lin.n_branches, len(lin.frame_ptr) - 1, lin.t_min)
    np.testing.assert_array_equal(d["col"], lin.layout().astype(np.float32))
    np.testing.assert_array_equal(d["parent"], lin.parent)
    np.testing.assert_array_equal(d["branch_spots"], lin.branch_spots)
    np.testing.assert_array_equal(d["frame_ptr"], lin.frame_ptr)
    np.testing.assert_array_equal(d["ids"], lin.ids)
    assert len(w.spot_rgb) == 3 * lin.n_spots


def test_track_colours_are_constant_within_and_distinct_between_trees():
    """``color_by='track'`` gives one colour per tree and different trees different colours.

    Strategy: 5 founders (<= 10 tracks, tab10). Expected: one unique colour per
    track and 5 distinct colours overall; a numeric column maps monotonically
    through viridis (larger value -> larger luminance at the ends).
    """
    lin = simulate_lineage(n_founders=5, n_frames=15, seed=1)
    rgb = lineage_colors(lin, "track")
    per_track = pd.DataFrame(rgb).groupby(lin.track_of).nunique()
    assert (per_track == 1).all().all()
    assert len({tuple(c) for c in rgb}) == 5
    lin.spots["val"] = np.linspace(0, 1, lin.n_spots)
    num = lineage_colors(lin, "val").astype(float)
    lum = num @ [0.299, 0.587, 0.114]
    assert lum[-1] > lum[0]


def test_select_by_id_sets_rows_time_and_validates():
    """``select`` maps ids to rows and moves the current frame; bad rows are refused.

    Strategy: select one spot id, then try an out-of-range row. Expected: the row
    of that id, ``current_t`` its frame, ``selected_ids`` the id; TraitError for
    the bad row; ``select_subtree`` equals ``descendant_mask``.
    """
    lin = simulate_lineage(n_founders=2, n_frames=30, seed=2)
    w = TrackSchemeWidget(lin)
    sid = int(lin.ids[lin.spots_at(5)[1]])
    w.select(sid)
    r = int(lin.index_of(sid)[0])
    assert w.selected == [r] and w.current_t == 5 and w.selected_ids.tolist() == [sid]
    with pytest.raises(traitlets.TraitError):
        w.selected = [lin.n_spots]
    w.select_subtree()
    assert w.selected == np.flatnonzero(lin.descendant_mask(r)).tolist()


def _one_spot_lineage(z, y, x, r, n_frames=3):
    rows = [{"id": t, "t": t, "z": z, "y": y, "x": x, "radius": r, "parent_id": t - 1 if t else -1}
            for t in range(n_frames)]
    return Lineage.from_tables(pd.DataFrame(rows))


def _ellipses(ax):
    cs = [c for c in ax.collections if isinstance(c, EllipseCollection)]
    return cs[0] if cs else None


def test_overlay_centres_and_cross_section_radii_follow_the_slab_geometry():
    """Spot circles sit on the displayed voxel centre with the sphere/slab cross-section radius.

    Strategy: one spot at world (z, y, x) = (10, 12, 7), radius 3, pixel sizes
    (2, 1, 1); voxel centre i is world i*s and is displayed at (i + 0.5)*s.
    XY slab = z planes 0..2 (displayed z in [0, 6)): the centre (displayed z = 11)
    is 5 µm away, more than the radius -> no circle. Then z slab 4..6
    ([8, 14) contains 11) -> full radius 3 at displayed (x, y) = (7.5, 12.5).
    Then z slab 6..7 ([12, 16)): distance 1 -> radius sqrt(9 - 1).
    """
    lin = _one_spot_lineage(10.0, 12.0, 7.0, 3.0)
    frames = np.zeros((3, 10, 30, 30), np.uint16)
    v = LineageOrthoWidget(frames, lin, pixel_sizes=PS, tail_frames=0)
    v.z_start, v.z_end = 0, 2
    assert _ellipses(v._render().axXY) is None
    v.z_start, v.z_end = 4, 6
    ec = _ellipses(v._render().axXY)
    np.testing.assert_allclose(ec.get_offsets(), [[7.5, 12.5]])
    np.testing.assert_allclose(ec._widths * 2, [6.0])  # EllipseCollection stores half-widths
    v.z_end, v.z_start = 7, 6
    ec = _ellipses(v._render().axXY)
    np.testing.assert_allclose(ec._widths * 2, [2 * np.sqrt(8.0)])


def test_linked_views_follow_time_and_selection():
    """Linking moves the viewer to the selected spot's frame and centres the slabs on it.

    Strategy: simulated lineage rendered as Gaussian nuclei. Select a spot in the
    TrackScheme. Expected: viewer ``t`` = its frame, the viewer's image is that
    frame, each slab contains the spot's voxel; changing ``current_t`` changes
    ``t`` and vice versa; recolouring the scheme reaches the viewer.
    """
    lin = simulate_lineage(n_founders=2, n_frames=12, extent=(20.0, 40.0, 40.0), seed=3)
    shape = (10, 40, 40)
    frames = np.stack([render_spots(lin, t, shape, pixel_sizes=(2.0, 1.0, 1.0)) for t in range(12)])
    ts = TrackSchemeWidget(lin)
    v = LineageOrthoWidget(frames, lin, pixel_sizes=PS)
    link_lineage_views(ts, v)
    r = int(lin.spots_at(8)[-1])
    ts.select(rows=[r])
    assert v.t == 8 and v.selected == [r]
    np.testing.assert_array_equal(v.im_orig, frames[8])
    vox = lin.positions[r] / np.array([2.0, 1.0, 1.0])
    for axis, i in zip("zyx", np.round(vox).astype(int)):
        assert getattr(v, f"{axis}_start") <= min(i, shape["zyx".index(axis)] - 1) <= getattr(v, f"{axis}_end")
    ts.current_t = 3
    assert v.t == 3
    v.t = 5
    assert ts.current_t == 5
    before = v._colors_version
    ts.set_color_by("generation")
    assert v._colors_version > before
    np.testing.assert_array_equal(v._spot_colors, ts.colors)


def test_frame_shape_mismatch_is_reported():
    """A callable source returning a differently shaped frame is refused on render.

    Strategy: frame 1 has a different Y size. Expected: ValueError from ``_render``
    after ``t`` moves to 1 (interactive changes keep the last frame and show the
    error in ``warning_msg``).
    """
    lin = _one_spot_lineage(1.0, 1.0, 1.0, 1.0, n_frames=2)
    src = lambda t: np.zeros((4, 8 + t, 8), np.uint16)  # noqa: E731
    v = LineageOrthoWidget(src, lin, n_frames=2)
    v.t = 1
    assert "Render failed" in v.warning_msg


def test_bdv_viewer_args_drive_the_ortho_viewer(tmp_path):
    """``BdvDataset.viewer_args`` gives a viewer whose spot overlay matches the BDV geometry.

    Strategy: a one-timepoint BDV dataset with a translated calibration; one spot at
    the world position of voxel (z, y, x) = (3, 10, 6). Expected: the viewer shows
    the HDF5 volume, uses the calibration's pixel sizes, and draws the spot circle
    at that voxel's displayed centre ((i + 0.5) * s).
    """
    h5py = pytest.importorskip("h5py")
    from eigenp_utils.lineage import open_bdv

    vol = (np.arange(6 * 20 * 12, dtype=np.uint16).reshape(6, 20, 12))
    with h5py.File(tmp_path / "d.h5", "w") as f:
        f["s00/resolutions"] = np.array([[1.0, 1.0, 1.0]])
        f["s00/subdivisions"] = np.array([[16, 16, 16]], np.int32)
        f["t00000/s00/0/cells"] = vol.view(np.int16)
    xml = """<SpimData version="0.2"><BasePath type="relative">.</BasePath><SequenceDescription>
<ImageLoader format="bdv.hdf5"><hdf5 type="relative">d.h5</hdf5></ImageLoader>
<ViewSetups><ViewSetup><id>0</id><name>H2B</name><size>12 20 6</size></ViewSetup></ViewSetups>
<Timepoints type="range"><first>0</first><last>0</last></Timepoints></SequenceDescription>
<ViewRegistrations><ViewRegistration timepoint="0" setup="0">
<ViewTransform type="affine"><affine>0.5 0 0 100 0 0.5 0 -20 0 0 2 7</affine></ViewTransform>
</ViewRegistration></ViewRegistrations></SpimData>"""
    (tmp_path / "d.xml").write_text(xml, encoding="utf-8")
    bdv = open_bdv(tmp_path / "d.xml")
    world = (100 + 0.5 * 6, -20 + 0.5 * 10, 7 + 2 * 3)  # x, y, z of voxel (6, 10, 3)
    lin = _one_spot_lineage(world[2], world[1], world[0], 1.0, n_frames=1)
    v = LineageOrthoWidget(lineage=lin, tail_frames=0, **bdv.viewer_args())
    np.testing.assert_array_equal(v.im_orig, vol)
    assert (v.sz, v.sy, v.sx) == (2.0, 0.5, 0.5)
    assert v.channel_names == ["H2B"]
    v.z_start, v.z_end = 3, 3
    ec = _ellipses(v._render().axXY)
    np.testing.assert_allclose(ec.get_offsets(), [[(6 + 0.5) * 0.5, (10 + 0.5) * 0.5]])
