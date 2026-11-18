"""The GSD reader: a frame -> the scene arrays, the shape mapping
(GSD's shape spec -> ittyon templates), and the API wiring (pick ->
read -> view).  The reader half runs headless; the file dialog and the
tile widgets need a window server and skip without one.

GSD files delta-encode: `append` writes no frame at all when every chunk
matches the previous one, so the multi-frame fixtures below always MOVE
the particles between appends."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("wx")  # gui imports wx at package load
gh = pytest.importorskip("gsd.hoomd")  # the reader's own dependency

from conftest import cube_template, prism_template, random_scene  # noqa: E402
from helpers import DATA, assert_image_close, load_example  # noqa: E402
from gui import AZ0, EL0, OrbitCamera  # noqa: E402
from gui.gsd import (  # noqa: E402
    GSDFrame,
    GSDTile,
    read_frame,
    scene_from,
    shape_template,
    type_colors,
    view_gsd,
)
from ittyon import (  # noqa: E402
    Facets,
    Sphere,
    AO_LIGHT_SCALE,
    AO_SKY,
    build_soup,
    compute,
    key_light_dir,
    render_rgba,
)

TETRA = [[0.5, 0.5, 0.5], [0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [-0.5, -0.5, 0.5]]


# ------------------------------------------------------------ test files
def write_gsd(path, frames):
    with gh.open(name=str(path), mode="w") as t:
        for f in frames:
            t.append(f)
    return Path(path)


def mixed_frame(n=5, shift=0.0):
    """One frame of three types -- a Sphere (diameter 2), the spec's
    undefined shape {} and a tetrahedron -- the particles at `shift`."""
    f = gh.Frame()
    f.particles.N = n
    f.particles.position = np.arange(3 * n, dtype=np.float64).reshape(n, 3) + shift
    f.particles.orientation = np.tile((1.0, 0.0, 0.0, 0.0), (n, 1))
    f.particles.types = ["S", "U", "T"]
    f.particles.typeid = [i % 3 for i in range(n)]
    f.particles.type_shapes = [
        {"type": "Sphere", "diameter": 2.0},
        {},
        {"type": "ConvexPolyhedron", "rounding_radius": 0, "vertices": TETRA},
    ]
    f.configuration.box = [8.0, 8.0, 8.0, 0.0, 0.0, 0.0]
    return f


def two_frame_file(path):
    """A 2-frame trajectory, frame 1 shifted (the frames must differ)."""
    return write_gsd(path, [mixed_frame(), mixed_frame(shift=1.0)])


# ------------------------------------------------------------ shape mapping
def test_shape_template_maps_the_spec():
    assert shape_template({}, "U") == Sphere(0.5)  # undefined -> the default
    assert shape_template({"type": "Sphere", "diameter": 2.0}, "S") == Sphere(1.0)
    tet = shape_template(
        {"type": "ConvexPolyhedron", "rounding_radius": 0, "vertices": TETRA}, "T"
    )
    assert isinstance(tet, Facets) and tet.K == 4 and tet.T == 4
    # a spheropolyhedron at radius 0 is its flat polyhedron
    assert isinstance(
        shape_template(
            {"type": "ConvexSpheropolyhedron", "rounding_radius": 0, "vertices": TETRA},
            "T",
        ),
        Facets,
    )


def test_shape_template_rejects_what_ittyon_cannot_draw():
    bad = [
        ({"type": "ConvexPolyhedron", "rounding_radius": 0.1, "vertices": TETRA}, "T"),
        (
            {"type": "ConvexSpheropolyhedron", "rounding_radius": 1, "vertices": TETRA},
            "T",
        ),
        ({"type": "Ellipsoid", "a": 1, "b": 2, "c": 3}, "E"),
        ({"type": "Polygon", "vertices": [[0, 0], [1, 0], [1, 1]]}, "P2"),
        ({"type": "Mesh", "vertices": TETRA, "indices": [[0, 1, 2]]}, "M"),
        ({"type": "SphereUnion", "centers": [[0, 0, 0]], "diameters": [1]}, "SU"),
        ({"type": "ConvexPolyhedron", "rounding_radius": 0}, "T"),  # no vertices
        ({"type": "ConvexPolyhedron", "vertices": [[0, 0, 0]]}, "T"),  # too few
    ]
    for shape, name in bad:
        with pytest.raises(ValueError, match=name):
            shape_template(shape, name)


# ----------------------------------------------------------------- reading
@pytest.mark.skipif(not DATA.exists(), reason="268.gsd not in the checkout")
def test_read_frame_prisms():
    g = read_frame(DATA)
    assert g.n_frames == 1 and g.frame == 0
    assert g.type_names == ("A", "B")
    assert g.pos.shape == (13824, 3) and g.quat.shape == (13824, 4)
    assert np.bincount(g.tindex).tolist() == [7116, 6708]
    assert np.allclose(np.linalg.norm(g.quat, axis=1), 1.0, atol=1e-5)
    # the file's two types share ONE shape: one template object, uploaded once
    assert isinstance(g.templates[0], Facets) and g.templates[0] is g.templates[1]
    assert g.templates[0].K == 7 and g.templates[0].T == 16  # pentagonal prism
    assert g.box[0] == pytest.approx(29.2925396, abs=1e-6)
    assert g.counts() == "A 7116, B 6708"
    assert "13824" in g.summary() and "A 7116" in g.summary()


def test_read_frame_types_and_defaults(tmp_path):
    g = read_frame(write_gsd(tmp_path / "mixed.gsd", [mixed_frame()]))
    assert g.type_names == ("S", "U", "T") and g.n_types == 3
    sphere, undefined, tetra = g.templates
    assert sphere == Sphere(1.0)  # diameter 2
    assert undefined == Sphere(0.5)  # {} -> the default diameter
    assert isinstance(tetra, Facets) and tetra.K == 4
    assert g.pos.shape == (5, 3) and np.array_equal(g.tindex, [0, 1, 2, 0, 1])
    assert g.box.tolist() == [8.0, 8.0, 8.0, 0.0, 0.0, 0.0]


def test_read_frame_defaults_orientation_and_typeid(tmp_path):
    f = gh.Frame()
    f.particles.N = 3
    f.particles.position = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    f.particles.types = ["A"]
    write_gsd(tmp_path / "bare.gsd", [f])
    g = read_frame(tmp_path / "bare.gsd")
    assert np.array_equal(g.quat, np.tile((1.0, 0.0, 0.0, 0.0), (3, 1)))
    assert np.array_equal(g.tindex, np.zeros(3, int))
    assert g.templates[0] == Sphere(0.5)  # no type_shapes at all


def test_read_frame_multi_type_without_shapes(tmp_path):
    """A multi-type file with NO type_shapes chunk: gsd materializes ONE
    {} (its default, whatever the type count) -- every type takes the
    spec's undefined shape, a unit-diameter sphere.  Writing [{}, {}]
    explicitly lands the same way (gsd stores nothing: it matches the
    default), and a genuinely short list of REAL shapes still raises."""
    f = gh.Frame()
    f.particles.N = 4
    f.particles.position = [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]]
    f.particles.types = ["A", "B"]
    f.particles.typeid = [0, 1, 0, 1]
    write_gsd(tmp_path / "two.gsd", [f])  # no type_shapes assigned
    g = read_frame(tmp_path / "two.gsd")
    assert g.n_types == 2 and len(g.templates) == 2  # one per type, not one
    assert g.templates == [Sphere(0.5), Sphere(0.5)]
    f.particles.type_shapes = [{}, {}]  # explicit empties: gsd stores none
    write_gsd(tmp_path / "explicit.gsd", [f])
    assert read_frame(tmp_path / "explicit.gsd").templates == g.templates
    f.particles.type_shapes = [  # a real shape for A, nothing for B
        {"type": "Sphere", "diameter": 2.0}, {}
    ]
    f.particles.types = ["A", "B", "C"]  # now short by one, and not empty
    write_gsd(tmp_path / "short.gsd", [f])
    with pytest.raises(ValueError, match="covers 2"):
        read_frame(tmp_path / "short.gsd")


def test_read_frame_frame_indexing(tmp_path):
    p = two_frame_file(tmp_path / "two.gsd")
    assert read_frame(p, 0).pos[0][0] == 0.0
    assert read_frame(p, 1).pos[0][0] == 1.0
    assert read_frame(p).pos[0][0] == 1.0  # -1 = the last frame
    with pytest.raises(IndexError, match="out of range"):
        read_frame(p, 2)
    with pytest.raises(ValueError, match="no frames"):
        read_frame(write_gsd(tmp_path / "empty.gsd", []))


def test_read_frame_rejects_bad_frames(tmp_path):
    f = mixed_frame()
    f.particles.typeid = [0, 1, 2, 3, 0]  # type 3 with 3 types
    with pytest.raises(ValueError, match="type ids"):
        read_frame(write_gsd(tmp_path / "tid.gsd", [f]))
    f3 = mixed_frame()
    f3.particles.type_shapes = f3.particles.type_shapes[:1]  # covers 1 of 3
    with pytest.raises(ValueError, match="type_shapes covers 1"):
        read_frame(write_gsd(tmp_path / "short.gsd", [f3]))


# ------------------------------------------------------------- the palette
def test_type_colors_deterministic_and_distinct():
    assert type_colors(4) == type_colors(4)
    for n in (1, 2, 8):
        cs = type_colors(n)
        assert len(cs) == n
        for c in cs:
            assert len(c) == 3 and all(0.0 <= ch <= 1.0 for ch in c)
        for i in range(n):  # pairwise separated
            for j in range(i + 1, n):
                assert np.linalg.norm(np.array(cs[i]) - np.array(cs[j])) > 0.15


# ------------------------------------------------------------ scene + view
def test_scene_from_binds_the_frame(tmp_path):
    g = read_frame(write_gsd(tmp_path / "s.gsd", [mixed_frame()]))
    s = scene_from(g)
    assert s.n_types == 3 and len(s.colors) == 3
    assert s.alphas.tolist() == [1.0, 1.0, 1.0]  # all opaque by default
    # one tetrahedron body (typeid 2 appears once): 4 fan triangles
    assert len(s.soup()) == 4 * 3
    with pytest.raises(ValueError, match="one entry per type"):
        scene_from(g, colors=[(1, 0, 0)])


def test_the_whole_frame_survives_the_close(tmp_path):
    """The reader keeps the gsd frame itself: every particle property and
    the log dict stay readable after the file closed -- the expression
    tile's `frame` binding, never a re-read."""
    f = mixed_frame()
    f.particles.mass = np.linspace(0.5, 2.0, 5)
    f.log["grain/polar_deg"] = np.linspace(0.0, 90.0, 5)
    g = read_frame(write_gsd(tmp_path / "logged.gsd", [f]))
    assert g.gsd_frame is not None
    assert np.allclose(g.gsd_frame.particles.mass, np.linspace(0.5, 2.0, 5))
    assert np.allclose(g.gsd_frame.log["grain/polar_deg"], np.linspace(0, 90, 5))
    assert g.gsd_frame.configuration.box.tolist() == [8.0] * 3 + [0.0] * 3
    assert g.gsd_frame.particles.typeid.tolist() == g.tindex.tolist()


def test_read_frame_opens_the_file_read_only(tmp_path, monkeypatch):
    """The one mode a viewer may open a trajectory in: read-only, every
    time (the regression guard for the future trajectory stepping)."""
    p = write_gsd(tmp_path / "ro.gsd", [mixed_frame()])
    modes = []
    opened = gh.open

    def spy(name, mode="rb", **kw):
        modes.append(mode)
        return opened(name, mode, **kw)

    monkeypatch.setattr(gh, "open", spy)
    read_frame(p)
    assert modes == ["r"]


def test_scene_from_carries_the_per_body_edits(tmp_path):
    """`scales`/`body_alphas` reach the Scene: the scaled body's corners
    shrink about its center, the fixed opacity lands on its sprite/soup
    row, and the types stay the ORIGINAL three (colors and the palette
    never split)."""
    g = read_frame(write_gsd(tmp_path / "e.gsd", [mixed_frame()]))
    mask = np.array([True] + [False] * 4)
    s = scene_from(g, scales=np.where(mask, 0.5, 1.0),
                   body_alphas=np.where(mask, 0.25, 1.0))
    assert s.n_types == 3 and len(s.colors) == 3  # the original palette
    # every body of the sphere types keeps radius 1 (type 0 scaled 0.5 ->
    # radius 0.5 where selected: body 0 is a sphere, the only one selected)
    assert np.isclose(s.sprites()["r"][0], 0.5)
    assert np.allclose(s.body_alphas, np.where(mask, 0.25, 1.0))
    # the selection edits ride the soup: body 0 has no triangles (sphere),
    # so compare the ALPHA path through the sprites
    assert np.isclose(s.sprites()["a"][0], 0.25)


def test_scene_from_sphere_scene_has_no_soup(tmp_path):
    f = gh.Frame()
    f.particles.N = 4
    f.particles.position = [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]]
    f.particles.types = ["S"]
    f.particles.type_shapes = [{"type": "Sphere", "diameter": 1.0}]
    write_gsd(tmp_path / "spheres.gsd", [f])
    s = scene_from(read_frame(tmp_path / "spheres.gsd"))
    assert not len(s.soup()) and len(s.sprites()) == 4  # analytic only


def test_view_gsd_reads_and_opens(tmp_path, monkeypatch):
    p = two_frame_file(tmp_path / "two.gsd")
    seen = {}
    monkeypatch.setattr("gui.gsd.pick_gsd", lambda *a, **k: p)
    monkeypatch.setattr(
        "gui.gsd.view",
        lambda pos, quat, tindex, templates, colors, **kw: seen.update(
            pos=pos, tindex=tindex, templates=templates, colors=colors, **kw
        ),
    )
    g = view_gsd(frame=0)  # the dialog "returned" p
    assert isinstance(g, GSDFrame) and g.frame == 0
    assert seen["pos"] is g.pos and seen["templates"] is g.templates
    assert seen["title"] == "two.gsd" and len(seen["colors"]) == 3
    # an explicit path skips the dialog; a cancel opens nothing
    g2 = view_gsd(p, frame=1, colors=[(1, 0, 0), (0, 1, 0), (0, 0, 1)])
    assert g2.frame == 1 and seen["colors"] == [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    monkeypatch.setattr("gui.gsd.pick_gsd", lambda *a, **k: None)
    seen.clear()
    assert view_gsd() is None and not seen


# ------------------------------------------------------ the live scene swap
def test_viewer_set_scene_offscreen(rng, device):
    """A full scene swap on a live Viewer: the new Raster draws the new
    buffers exactly as render_rgba does, and the camera keeps its vantage
    while re-framing on the new extent."""
    rendercanvas = pytest.importorskip("rendercanvas.offscreen")
    from gui import Viewer

    fac, fac2 = prism_template(5), cube_template()
    pos, quat, tid = random_scene(rng, 8, fac)
    pos2, quat2, tid2 = random_scene(rng, 5, fac2)  # another count/template
    # random_scene's tindex spans {0, 1}: each scene needs BOTH type colors
    # (build_soup indexes colors by tindex -- one entry per type)
    colors = [(0.85, 0.45, 0.1), (0.15, 0.45, 0.85)]
    colors2 = [(0.2, 0.7, 0.3), (0.8, 0.6, 0.2)]
    light0 = key_light_dir(OrbitCamera(1.0, 1.0, AZ0, EL0).view())
    soup = build_soup(pos, quat, tid, fac, colors)
    occ, S = compute(pos, quat, fac, light0, device=device)
    canvas = rendercanvas.OffscreenRenderCanvas(size=(128, 128))
    v = Viewer(soup, occ, S, canvas=canvas, device=device)
    canvas.draw()  # compile the first scene's pipelines

    az, el = v.cam.az, v.cam.el
    soup2 = build_soup(pos2, quat2, tid2, fac2, colors2)
    light2 = key_light_dir(v.cam.view())  # az/el unchanged by the swap
    occ2, S2 = compute(pos2, quat2, fac2, light2, device=device)
    v.set_scene(soup2, occ2, S2)
    canvas.draw()  # the swap's own frame

    want = render_rgba(
        soup2, occ2, S2, 128, 128, v.cam.view(), v.cam.vfov, light2,
        light_scale=AO_LIGHT_SCALE, sky=AO_SKY, opaque_bg=True, device=device,
    )
    got = canvas.draw()
    m = got[..., 3] == 255  # interior pixels (MSAA edges carry k/4 alpha)
    assert m.any()
    assert_image_close(got[m], want[m], tol=1)
    assert (v.cam.az, v.cam.el) == (az, el)  # the vantage survived
    with pytest.raises(ValueError, match="empty scene"):
        v.set_scene(soup2[:0], occ2, S2)


# ------------------------------------------------------------- the example
def test_example_helpers(tmp_path):
    """docs/examples/gsd_read.py's pure helpers: the per-type alpha spec
    and the per-body-radius orthographic framing (loaded by path, as the
    script sits outside the packages -- and is named gsd_read, not gsd,
    so loading it can never shadow the gsd package)."""
    import argparse

    m = load_example("gsd_read")
    p = argparse.ArgumentParser()
    assert m.parse_alphas([], 3, p) == [1.0, 1.0, 1.0]
    assert m.parse_alphas(["1=0.05", "0=0.5"], 3, p) == [0.5, 0.05, 1.0]
    for bad in (["x=1"], ["1=0"], ["1=2"], ["5=0.5"]):
        with pytest.raises(SystemExit):
            m.parse_alphas(bad, 3, p)
    g = read_frame(write_gsd(tmp_path / "mixed.gsd", [mixed_frame()]))
    view, vfov = m.camera(g, 1280, 960)
    assert np.isfinite(view).all() and 0.0 < vfov < 1e3


# ------------------------------------------------------------ the wx tile
def test_gsd_tile_is_a_two_row_picker():
    """The tile's shape, with no widgets built: two text rows (the picker
    row + the status line), a single on_load callback, one frame choice."""
    assert GSDTile.rows == 2
    tile = GSDTile(lambda g: None)
    assert tile.title == "GSD" and tile._frame == -1  # the last frame
    assert GSDTile(lambda g: None, frame=3)._frame == 3


@pytest.mark.skipif(not DATA.exists(), reason="268.gsd not in the checkout")
def test_gsd_tile_loads_and_reports(sidebar):
    got = []
    tile = sidebar.add(GSDTile(got.append))
    assert tile._field.GetValue() == "no file loaded"
    tile._load(DATA)
    assert len(got) == 1 and isinstance(got[0], GSDFrame)
    assert tile._field.GetValue() == "268.gsd"  # the picker row's field
    assert "268.gsd" in tile._field.GetToolTip().GetTip()
    assert "13824 bodies" in tile._note.GetLabel()  # the one status line
    tile._load("/nowhere/missing.gsd")  # a bad file is content, not a crash
    assert "cannot read" in tile._field.GetValue()
    assert tile._note.GetLabel() and len(got) == 1


def test_gsd_tile_frame_choice(sidebar, tmp_path):
    p = two_frame_file(tmp_path / "two.gsd")
    got = []
    tile = sidebar.add(GSDTile(got.append))  # default: the last frame
    tile._load(p)
    assert got[-1].frame == 1
    tile._load(p, 0)  # an explicit frame, as a custom tile would pass it
    assert got[-1].frame == 0 and len(got) == 2
    tile2 = sidebar.add(GSDTile(got.append, frame=0))
    tile2._load(p)
    assert got[-1].frame == 0


def test_a_new_file_never_inherits_the_old_frames_index(tmp_path):
    """Opening a trajectory once one is loaded: a NEW file opens at the
    constructor's frame (the last), never at the index the previous file
    happened to stand at -- a shorter trajectory once read 'frame out of
    range' and never opened -- and re-opening the LOADED file continues
    at the frame the window is showing.  Driven over fake widgets, so the
    regression runs headless."""
    class _Field:
        value, tip = "", ""

        def ChangeValue(self, v):
            self.value = v

        def SetToolTip(self, t):
            self.tip = t

    class _Note:
        label = ""

        def SetLabel(self, l):
            self.label = l

    long = two_frame_file(tmp_path / "long.gsd")
    short = write_gsd(tmp_path / "short.gsd", [mixed_frame()])
    got = []
    tile = GSDTile(got.append)
    tile._field, tile._note = _Field(), _Note()
    tile._load(long, 1)  # the window stands at the SECOND of the two
    assert got[-1].frame == 1
    tile._load(short)  # a NEW, single-frame file: its own last frame
    assert got[-1].frame == 0
    assert tile._field.value == "short.gsd"  # it OPENED, no error line
    tile._load(short)  # re-opening the loaded file: where it stands
    assert got[-1].frame == 0
    tile._load(long, 1)
    tile._load(long)  # ... and a reload follows the shown frame
    assert got[-1].frame == 1
