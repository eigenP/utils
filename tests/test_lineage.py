"""Tests of eigenp_utils.lineage: the flat-array lineage model, layout, and file I/O."""

import warnings
import zipfile

import numpy as np
import pandas as pd
import pytest

from eigenp_utils.lineage import (
    Lineage,
    open_bdv,
    read_mastodon_project_xml,
    read_trackmate_xml,
    render_spots,
    simulate_lineage,
    write_trackmate_xml,
)


def _binary_tree():
    """Root branch t=0..2 -> two daughters t=3..5 -> four granddaughters t=6..7.

    Ids are 10 * cell + t so a spot's cell is id // 10; cells 1 (root), 2, 3, 4..7
    (heap numbering: children of cell c are 2c and 2c + 1).
    """
    rows = []
    for cell, (t0, t1) in {1: (0, 2), 2: (3, 5), 3: (3, 5), 4: (6, 7), 5: (6, 7), 6: (6, 7), 7: (6, 7)}.items():
        for t in range(t0, t1 + 1):
            if t > t0:
                pid = 10 * cell + t - 1
            elif cell > 1:
                pid = 10 * (cell // 2) + t - 1
            else:
                pid = -1
            rows.append({"id": 10 * cell + t, "t": t, "x": float(cell), "y": 0.0, "z": 0.0, "parent_id": pid})
    return Lineage.from_tables(pd.DataFrame(rows))


def test_binary_tree_branches_generations_and_layout_are_exact():
    """A hand-built binary lineage has the analytically known branch table and layout.

    Strategy: 7 cells in heap numbering. Expected: 7 branches; durations 3, 3, 3, 2,
    2, 2, 2 frames; generations 0, 1, 1, 2, 2, 2, 2; leaves 4..7 take columns
    0..3 in depth-first order; cell 2 sits at 0.5, cell 3 at 2.5, the root at 1.5;
    fates: dividing cells 'divides', leaves 'ends_at_last_frame'.
    """
    lin = _binary_tree()
    assert (lin.n_spots, lin.n_links, lin.n_branches, lin.n_tracks) == (17, 16, 7, 1)
    br = lin.branches().assign(cell=lambda d: d.first_id // 10).set_index("cell").sort_index()
    assert br["duration"].tolist() == [3, 3, 3, 2, 2, 2, 2]
    assert br["generation"].tolist() == [0, 1, 1, 2, 2, 2, 2]
    assert br["fate"].tolist() == ["divides"] * 3 + ["ends_at_last_frame"] * 4
    col = pd.Series(lin.layout(), index=lin.ids // 10).groupby(level=0).first()
    assert col.to_dict() == {1: 1.5, 2: 0.5, 3: 2.5, 4: 0.0, 5: 1.0, 6: 2.0, 7: 3.0}


def test_simulated_lineage_satisfies_forest_and_branch_invariants():
    """Structural invariants of the array representation hold on a random lineage.

    Strategy: simulate 5 founders over 60 frames with deaths. Expected: parents are
    strictly earlier; rows are sorted by t; the CSR children are exactly the rows
    whose parent is the spot; #branches = #roots + sum of children of spots with
    != 1 child; inside each branch consecutive spots are parent -> child; every
    branch's spots share one track (root); track_of is the root reached by
    walking parents.
    """
    lin = simulate_lineage(n_founders=5, n_frames=60, death_rate=0.01, seed=4)
    t = lin.spots["t"].to_numpy()
    has = lin.parent >= 0
    assert np.all(np.diff(t) >= 0)
    assert np.all(t[lin.parent[has]] < t[has])
    for i in range(0, lin.n_spots, 37):
        assert sorted(lin.children(i).tolist()) == np.flatnonzero(lin.parent == i).tolist()
    nc = lin.n_children
    assert lin.n_branches == lin.n_tracks + int(nc[nc != 1].sum())
    for b in range(lin.n_branches):
        sp = lin.branch_spots[lin.branch_ptr[b]:lin.branch_ptr[b + 1]]
        assert np.all(lin.parent[sp[1:]] == sp[:-1])
        assert len(set(lin.track_of[sp])) == 1
    for i in range(0, lin.n_spots, 53):
        assert lin.track_of[i] == lin.ancestors(i)[-1]


def test_layout_gives_sibling_subtrees_disjoint_column_ranges():
    """TrackScheme layout never interleaves subtrees and separates trees by the gap.

    Strategy: for every dividing branch of a random lineage collect each child's
    subtree column range. Expected: ranges of consecutive children are disjoint
    and ordered; the parent column is the midpoint of the first and last child;
    leaf branches occupy distinct integer columns; consecutive trees are at least
    1 + tree_gap columns apart.
    """
    lin = simulate_lineage(n_founders=4, n_frames=70, seed=7)
    col = lin.layout(tree_gap=2.0)
    bcol = col[lin.branch_first]
    sub_cols = {}
    for b in range(lin.n_branches):
        m = lin.descendant_mask(lin.branch_first[b])
        sub_cols[b] = (col[m].min(), col[m].max())
    for b in range(lin.n_branches):
        kids = np.flatnonzero(lin.branch_parent == b)
        kids = kids[np.argsort(lin.branch_first[kids])]
        if len(kids) == 0:
            continue
        assert bcol[b] == pytest.approx(0.5 * (bcol[kids[0]] + bcol[kids[-1]]))
        for a, c in zip(kids[:-1], kids[1:]):
            assert sub_cols[a][1] < sub_cols[c][0]
    leaves = np.flatnonzero(np.bincount(lin.branch_parent[lin.branch_parent >= 0], minlength=lin.n_branches) == 0)
    lc = np.sort(bcol[leaves])
    assert np.all(lc == np.round(lc)) and len(np.unique(lc)) == len(lc)
    spans = sorted(sub_cols[lin.branch_of[r]] for r in lin.roots)
    for (lo0, hi0), (lo1, hi1) in zip(spans[:-1], spans[1:]):
        assert lo1 - hi0 >= 3.0


def test_descendant_mask_matches_breadth_first_search():
    """The frame-ordered propagation equals a BFS over the CSR children.

    Strategy: for a few seed spots compare ``descendant_mask`` with an explicit
    queue walk. Expected: identical masks.
    """
    lin = simulate_lineage(n_founders=3, n_frames=50, seed=1)
    for seed in (0, 5, int(lin.spots_at(20)[0])):
        mask = np.zeros(lin.n_spots, bool)
        q = [seed]
        while q:
            i = q.pop()
            mask[i] = True
            q.extend(lin.children(i).tolist())
        np.testing.assert_array_equal(lin.descendant_mask(seed), mask)


def test_link_cleanup_flips_backward_and_drops_same_frame_merge_and_unknown():
    """Links are oriented forward; invalid ones are dropped with a warning each.

    Strategy: spots a(t0), b(t1), c(t1), d(t2). Links: b->a (backward), b->c (same
    frame), a->d and c->d (merge into d; c is later so it wins), a->99 (unknown).
    Expected: parent(b) = a, parent(d) = c, c is a root, and ``dropped_links``
    lists the same-frame, merge and unknown links with their reasons.
    """
    spots = pd.DataFrame({"id": [1, 2, 3, 4], "t": [0, 1, 1, 2], "x": 0.0, "y": 0.0})
    links = pd.DataFrame({"source": [2, 2, 1, 3, 1], "target": [1, 3, 4, 4, 99]})
    with pytest.warns(UserWarning) as rec:
        lin = Lineage.from_tables(spots, links)
    assert len(rec) == 3
    pid = lin.to_table().set_index("id")["parent_id"].to_dict()
    assert pid == {1: -1, 2: 1, 3: -1, 4: 3}
    assert sorted(lin.dropped_links["reason"]) == ["merge", "same frame", "unknown spot"]


def test_from_tables_accepts_trackmate_and_mastodon_reader_column_names():
    """Column aliases map TrackMate- and Mastodon-style names onto the model.

    Strategy: the same two-spot track given as ``ID/FRAME/POSITION_*`` +
    ``SPOT_SOURCE_ID/SPOT_TARGET_ID``, and as ``id/t/x/y/z/bsrs`` +
    ``source_id/target_id``. Expected: identical positions and links; the radius
    from ``bsrs`` is its square root.
    """
    tm = Lineage.from_tables(
        pd.DataFrame({"ID": [5, 6], "FRAME": [0, 1], "POSITION_X": [1.0, 2.0], "POSITION_Y": [3.0, 4.0],
                      "POSITION_Z": [0.5, 0.5], "RADIUS": [2.0, 2.0]}),
        pd.DataFrame({"SPOT_SOURCE_ID": [5], "SPOT_TARGET_ID": [6]}))
    ms = Lineage.from_tables(
        pd.DataFrame({"id": [5, 6], "t": [0, 1], "x": [1.0, 2.0], "y": [3.0, 4.0], "z": [0.5, 0.5], "bsrs": [4.0, 4.0]}),
        pd.DataFrame({"id": [0], "source_id": [5], "target_id": [6]}))
    np.testing.assert_array_equal(tm.positions, ms.positions)
    np.testing.assert_array_equal(tm.parent, ms.parent)
    np.testing.assert_allclose(ms.spots["radius"], 2.0)


def test_trackmate_xml_round_trip_preserves_spots_links_and_features(tmp_path):
    """write_trackmate_xml -> read_trackmate_xml is the identity on the lineage.

    Strategy: write a simulated lineage with one extra numeric feature and read it
    back. Expected: same ids, frames, positions, radii, parent ids and feature
    values; units and the image file survive in ``meta``.
    """
    lin = simulate_lineage(n_founders=2, n_frames=25, seed=2)
    lin.spots["INTENSITY"] = np.arange(lin.n_spots, dtype=float) * 0.5
    p = write_trackmate_xml(lin, tmp_path / "t.xml", image_file=tmp_path / "data.xml", features=["INTENSITY"])
    back = read_trackmate_xml(p)
    a, b = lin.to_table(), back.to_table()
    for c in ("id", "t", "parent_id", "track"):
        np.testing.assert_array_equal(a[c], b[c])
    for c in ("x", "y", "z", "radius", "INTENSITY"):
        np.testing.assert_allclose(a[c], b[c])
    assert back.meta["image_file"] == str(tmp_path / "data.xml")
    assert back.space_unit == lin.space_unit


def test_read_trackmate_xml_handles_2d_files_and_records_filtered_tracks(tmp_path):
    """A hand-written 2D TrackMate file (no POSITION_Z) reads with z = 0.

    Strategy: three spots, one division, ``FilteredTracks`` listing track 0.
    Expected: z == 0, spot 1 has two children, and ``meta['filtered_tracks']``
    is ``['0']``.
    """
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<TrackMate version="7.0.0"><Model spatialunits="micron" timeunits="sec">
<AllSpots nspots="3">
 <SpotsInFrame frame="0"><Spot ID="1" name="a" FRAME="0" POSITION_X="1" POSITION_Y="2" RADIUS="1.5" QUALITY="3"/></SpotsInFrame>
 <SpotsInFrame frame="1"><Spot ID="2" name="b" FRAME="1" POSITION_X="0" POSITION_Y="2" RADIUS="1.5" QUALITY="3"/>
  <Spot ID="3" name="c" FRAME="1" POSITION_X="2" POSITION_Y="2" RADIUS="1.5" QUALITY="3"/></SpotsInFrame>
</AllSpots>
<AllTracks><Track name="T0" TRACK_ID="0"><Edge SPOT_SOURCE_ID="1" SPOT_TARGET_ID="2"/><Edge SPOT_SOURCE_ID="1" SPOT_TARGET_ID="3"/></Track></AllTracks>
<FilteredTracks><TrackID TRACK_ID="0"/></FilteredTracks>
</Model></TrackMate>"""
    p = tmp_path / "tm.xml"
    p.write_text(xml, encoding="utf-8")
    lin = read_trackmate_xml(p)
    assert np.all(lin.spots["z"] == 0)
    assert lin.n_children[lin.index_of(1)[0]] == 2
    assert lin.meta["filtered_tracks"] == ["0"]
    assert lin.space_unit == "micron"
    assert lin.spots["name"].tolist() == ["a", "b", "c"]


def test_mastodon_project_xml_gives_image_path_and_units(tmp_path):
    """project.xml inside a .mastodon zip yields the SpimData file and units.

    Strategy: zip a minimal project.xml with a relative SpimDataFile. Expected: the
    image path resolved against the project folder, and the units.
    """
    proj = ('<MamutProject version="0.3"><SpimDataFile>data/embryo.xml</SpimDataFile>'
            '<SpaceUnits>µm</SpaceUnits><TimeUnits>min</TimeUnits></MamutProject>')
    path = tmp_path / "p.mastodon"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("project.xml", proj.encode("utf-8"))
    meta = read_mastodon_project_xml(path)
    assert meta["image_file"] == str(tmp_path / "data" / "embryo.xml")
    assert (meta["space_unit"], meta["time_unit"]) == ("µm", "min")


def _write_bdv(tmp_path, vol_u16, affines, extra_levels=()):
    """Write a one-timepoint, one-setup BDV XML/HDF5 dataset; ``extra_levels`` are
    ``(factors_xyz, volume)`` pairs stored as levels 1, 2, ..."""
    h5py = pytest.importorskip("h5py")
    Z, Y, X = vol_u16.shape
    with h5py.File(tmp_path / "d.h5", "w") as f:
        f["s00/resolutions"] = np.array([[1.0, 1.0, 1.0]] + [list(fac) for fac, _ in extra_levels])
        f["s00/subdivisions"] = np.array([[16, 16, 16]] * (1 + len(extra_levels)), np.int32)
        f["t00000/s00/0/cells"] = vol_u16.view(np.int16)
        for k, (_, v) in enumerate(extra_levels, start=1):
            f[f"t00000/s00/{k}/cells"] = v.view(np.int16)
    vt = "".join(f"<ViewTransform type=\"affine\"><affine>{' '.join(map(str, a[:3].ravel()))}</affine></ViewTransform>"
                 for a in affines)
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<SpimData version="0.2"><BasePath type="relative">.</BasePath>
<SequenceDescription><ImageLoader format="bdv.hdf5"><hdf5 type="relative">d.h5</hdf5></ImageLoader>
<ViewSetups><ViewSetup><id>0</id><name>nuclei</name><size>{X} {Y} {Z}</size>
<voxelSize><unit>µm</unit><size>0.5 0.5 2.0</size></voxelSize></ViewSetup></ViewSetups>
<Timepoints type="range"><first>0</first><last>0</last></Timepoints></SequenceDescription>
<ViewRegistrations><ViewRegistration timepoint="0" setup="0">{vt}</ViewRegistration></ViewRegistrations>
</SpimData>"""
    (tmp_path / "d.xml").write_text(xml, encoding="utf-8")
    return tmp_path / "d.xml"


def test_bdv_reads_uint16_stored_as_int16_and_inverts_the_registration(tmp_path):
    """BDV HDF5 reads return the original uint16 values and voxel <-> world is exact.

    Strategy: store a uint16 volume with values above 32767 (BDV's int16 storage)
    and a registration of a translation listed before a calibration
    (world = T @ C @ voxel). Expected: ``read`` returns the original values and
    dtype; ``pixel_sizes`` are the calibration (0.5, 0.5, 2.0 in x, y, z);
    ``world_to_voxel`` maps T @ C @ v back to v.
    """
    vol = (np.arange(4 * 5 * 6, dtype=np.uint16).reshape(4, 5, 6) * 700)
    C = np.diag([0.5, 0.5, 2.0, 1.0])
    T = np.eye(4)
    T[:3, 3] = [10.0, -3.0, 1.0]
    bdv = open_bdv(_write_bdv(tmp_path, vol, [T, C]))
    out = bdv.read(0)
    assert out.dtype == np.uint16 and out.max() > 32767
    np.testing.assert_array_equal(out, vol)
    ps = bdv.pixel_sizes(0)
    assert (ps["X"], ps["Y"], ps["Z"]) == (0.5, 0.5, 2.0)
    v_xyz = np.array([[1.0, 2.0, 3.0], [5.5, 0.0, 2.25]])
    w_xyz = (np.c_[v_xyz, np.ones(2)] @ (T @ C).T)[:, :3]
    np.testing.assert_allclose(bdv.world_to_voxel(w_xyz[:, ::-1], 0), v_xyz[:, ::-1])


def test_bdv_downsampled_level_maps_world_positions_to_block_centres(tmp_path):
    """Level-l indices follow BDV's mipmap transform (voxel0 = f * k + (f - 1) / 2).

    Strategy: level 1 is the 2x2x2 block mean of level 0, whose block k is centred
    on level-0 coordinate 2k + 0.5. A Gaussian spot is rendered at level 0 and
    downsampled. Expected: level-1 pixel sizes are twice level 0's; the level-1
    argmax voxel is the rounded ``world_to_voxel(..., level=1)`` of the spot; a
    level-0 voxel pair centre 2k + 0.5 maps to exactly k.
    """
    lin = Lineage.from_tables(pd.DataFrame({"id": [0], "t": [0], "z": [9.0], "y": [13.5], "x": [6.2], "radius": [4.0]}))
    ps = (1.0, 0.5, 0.5)
    vol = render_spots(lin, 0, (16, 48, 32), pixel_sizes=ps, background=0)
    down = vol.reshape(8, 2, 24, 2, 16, 2).mean(axis=(1, 3, 5)).round().astype(np.uint16)
    C = np.diag([ps[2], ps[1], ps[0], 1.0])
    bdv = open_bdv(_write_bdv(tmp_path, vol, [C], extra_levels=[((2.0, 2.0, 2.0), down)]))
    p1 = bdv.pixel_sizes(0, level=1)
    assert (p1["Z"], p1["Y"], p1["X"]) == (2.0, 1.0, 1.0)
    k = bdv.world_to_voxel(lin.positions, 0, level=1)[0]
    assert np.unravel_index(np.argmax(bdv.read(0, level=1)), down.shape) == tuple(np.round(k).astype(int))
    w = (np.array([[2 * 3 + 0.5, 2 * 5 + 0.5, 2 * 7 + 0.5]]) * np.array(ps))  # level-0 zyx -> world
    np.testing.assert_allclose(bdv.world_to_voxel(w, 0, level=1), [[3.0, 5.0, 7.0]])


def test_render_spots_peaks_at_the_spot_voxel():
    """render_spots puts each Gaussian's maximum on the voxel nearest the spot.

    Strategy: one spot at world (z, y, x) = (6, 10.2, 7.9) with pixel sizes
    (2, 1, 1). Expected: argmax voxel (3, 10, 8).
    """
    lin = Lineage.from_tables(pd.DataFrame({"id": [0], "t": [0], "z": [6.0], "y": [10.2], "x": [7.9], "radius": [3.0]}))
    img = render_spots(lin, 0, (8, 20, 20), pixel_sizes=(2.0, 1.0, 1.0))
    assert np.unravel_index(np.argmax(img), img.shape) == (3, 10, 8)


def test_simulated_divisions_give_two_daughters_and_cells_never_vanish_without_deaths():
    """Without deaths the cell count never decreases and every division has two daughters.

    Strategy: simulate with ``death_rate=0``. Expected: spots per frame are
    non-decreasing; every spot has 1 or 2 children except in the last frame,
    where it has none.
    """
    lin = simulate_lineage(n_founders=3, n_frames=40, seed=5)
    counts = np.diff(lin.frame_ptr)
    assert np.all(np.diff(counts) >= 0)
    last = lin.spots_at(lin.t_max)
    nc = np.delete(lin.n_children, last)
    assert set(np.unique(nc)) <= {1, 2}
    assert np.all(lin.n_children[last] == 0)


def test_subset_cuts_links_to_removed_spots():
    """Restricting to a time window keeps internal links and makes new roots.

    Strategy: keep frames 10..20 of a simulated lineage. Expected: every kept spot
    whose original parent is also kept keeps that parent (by id); spots at t = 10
    become roots.
    """
    lin = simulate_lineage(n_founders=2, n_frames=30, seed=6)
    t = lin.spots["t"].to_numpy()
    sub = lin.subset((t >= 10) & (t <= 20))
    a = lin.to_table().set_index("id")["parent_id"]
    b = sub.to_table().set_index("id")["parent_id"]
    tb = sub.spots.set_index("id")["t"]
    assert np.all(b[tb == 10] == -1)
    inner = b.index[tb > 10]
    np.testing.assert_array_equal(b[inner], a[inner])
