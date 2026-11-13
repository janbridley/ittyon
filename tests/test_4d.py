"""4D mode: the double-versor rotation type, the secondary turntable, the
projected Scene4D, and the reader's charge -> w convention.

The references here are independent of the code under test where it
matters: rowan's own quaternion product and the explicit 4x4 double-versor
matrix (ported from hoomd-vector's DoubleVersor, doubleversor.rs) check
the vectorized double-sided action, and a hand-computed sign/lattice
construction checks the tesseract outline.  A 4D frame's charge IS its w
coordinate and its angmom its second orientation quaternion; a rotated 4D
sphere projects to the equal-radius 3D sphere, so the projected scene is
an ordinary analytic-sphere scene -- the AO and shadows are the view's.
"""

import math
from pathlib import Path

import numpy as np
import pytest
import rowan

pytest.importorskip("wx")  # gui imports wx at package load
gh = pytest.importorskip("gsd.hoomd")  # the reader's own dependency

from helpers import assert_image_close  # noqa: E402
import ittyon  # noqa: E402
from gui import (  # noqa: E402
    AZ0,
    EL0,
    DoubleVersor,
    OrbitCamera,
    Scene,
    Scene4D,
    Turntable4D,
    Viewer,
    read_frame,
    scene_from,
)
from gui.camera import DRAG_RATE  # noqa: E402
from ittyon import (  # noqa: E402
    AO_LIGHT_SCALE,
    AO_SKY,
    PixelScene,
    build_sprites,
    extract_facets,
    key_light_dir,
    look_at,
    render_rgba,
    sphere,
)
from ittyon.geometry import SOUP_DTYPE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HYPERCUBES = ROOT / "four-dimensional-hypercubes.gsd"
TETRA = [[0.5, 0.5, 0.5], [0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [-0.5, -0.5, 0.5]]

# six distinct 4D points: nonzero w, nothing on a symmetry plane
POS4 = np.array(
    [
        [0.0, 0.0, 0.0, 0.0],
        [2.0, 0.2, -0.1, 0.7],
        [-1.5, 1.0, 0.4, -1.2],
        [0.5, -2.0, 1.3, 0.3],
        [-0.7, 0.3, -1.8, 1.6],
        [1.2, 1.4, 0.9, -0.4],
    ]
)


def rand_versor(rng):
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def unit_view():
    """A view whose rows are the world axes (right = x, up = y), so a
    drag's screen axes are the coordinates themselves."""
    view = look_at([0.0, 0.0, 10.0], [0.0, 0.0, 0.0], (0.0, 1.0, 0.0))
    assert np.allclose(view[:2, :3], np.eye(3)[:2])
    return view


def scene4d(device=None, **kw):
    n = len(POS4)
    return Scene4D(
        POS4, np.zeros(n, np.int64), sphere(0.5), [(0.85, 0.45, 0.10)],
        device=device, **kw
    )


# ------------------------------------------------------- the rotation type
@pytest.mark.parametrize("seed", range(4))
def test_double_versor_matches_rowans_product(rng, seed):
    """q_l p q_r -- the vectorized hot-path product -- is rowan's own
    product, for one point or a stack, to the last few ulps."""
    dv = DoubleVersor(rand_versor(rng), rand_versor(rng))
    v = rng.normal(size=(17, 4))
    want = rowan.multiply(rowan.multiply(dv.q_l, v), dv.q_r)
    assert np.allclose(dv.rotate(v), want, atol=1e-15)
    one = rng.normal(size=4)
    assert dv.rotate(one).shape == (4,)
    assert np.allclose(
        dv.rotate(one),
        rowan.multiply(rowan.multiply(dv.q_l, one), dv.q_r),
        atol=1e-15,
    )
    with pytest.raises(ValueError):
        dv.rotate(np.zeros((3, 3)))


@pytest.mark.parametrize("axis", np.eye(3))
def test_simple_rotation_turns_the_w_plane(axis):
    """DoubleVersor.simple(u, th) is the simple rotation by th in the
    (w, u) plane: +w turns toward +u, u toward -w, the orthogonal
    2-plane stays put -- the turntable's increment, exactly."""
    th = 0.83
    dv = DoubleVersor.simple(axis, th)
    w = np.array([1.0, 0.0, 0.0, 0.0])
    assert np.allclose(dv.rotate(w), [math.cos(th), *(math.sin(th) * axis)], atol=1e-15)
    assert np.allclose(
        dv.rotate(np.r_[0.0, axis]), [-math.sin(th), *(math.cos(th) * axis)], atol=1e-15
    )
    for k in range(3):  # the orthogonal imaginary 2-plane is fixed
        if abs(axis[k]) < 0.5:
            fixed = np.eye(4)[1 + k]
            assert np.allclose(dv.rotate(fixed), fixed, atol=1e-15)
    assert np.allclose(DoubleVersor.simple(axis, 0.0).to_matrix(), np.eye(4), atol=0)


def test_combine_applies_other_first_and_reverses_the_right_factor(rng):
    """a.combine(b) applies b first: q_l = a_l b_l, q_r = b_r a_r (the
    right factor composes in REVERSE -- doubleversor.rs's law)."""
    a = DoubleVersor(rand_versor(rng), rand_versor(rng))
    b = DoubleVersor(rand_versor(rng), rand_versor(rng))
    c = DoubleVersor(rand_versor(rng), rand_versor(rng))
    v = rng.normal(size=(9, 4))
    assert np.allclose(a.combine(b).rotate(v), a.rotate(b.rotate(v)), atol=1e-14)
    ab = a.combine(b)
    assert np.allclose(ab.q_l, rowan.multiply(a.q_l, b.q_l), atol=1e-15)
    assert np.allclose(ab.q_r, rowan.multiply(b.q_r, a.q_r), atol=1e-15)
    assert np.allclose(
        a.combine(b).combine(c).rotate(v), a.combine(b.combine(c)).rotate(v), atol=1e-14
    )


def test_inverse_and_normalization(rng):
    dv = DoubleVersor(rand_versor(rng), rand_versor(rng))
    v = rng.normal(size=(5, 4))
    assert np.allclose(dv.inverted().rotate(dv.rotate(v)), v, atol=1e-14)
    assert np.allclose(dv.inverted().to_matrix(), dv.to_matrix().T, atol=1e-14)
    # the constructor always lands on the manifold, whatever it is given
    q = DoubleVersor(2.0 * dv.q_l, -3.0 * dv.q_r)
    assert np.isclose(np.linalg.norm(q.q_l), 1.0)
    assert np.isclose(np.linalg.norm(q.q_r), 1.0)
    chain = dv
    for _ in range(500):
        chain = chain.combine(DoubleVersor(rand_versor(rng), rand_versor(rng)))
    norm = chain.normalized()
    assert np.isclose(np.linalg.norm(norm.q_l), 1.0, atol=1e-15)
    assert np.isclose(np.linalg.norm(norm.q_r), 1.0, atol=1e-15)
    assert np.allclose(norm.rotate(v), chain.rotate(v), atol=1e-13)
    with pytest.raises(ValueError):
        DoubleVersor((0.0, 0.0, 0.0, 0.0))


@pytest.mark.parametrize("seed", range(4))
def test_to_matrix_matches_the_action(rng, seed):
    """The explicit L(q_l) R(q_r) matrix acts exactly like the double-sided
    product, and is a rotation (orthonormal, det +1)."""
    dv = DoubleVersor(rand_versor(rng), rand_versor(rng))
    M = dv.to_matrix()
    assert np.allclose(M.T @ M, np.eye(4), atol=1e-14)
    assert np.isclose(np.linalg.det(M), 1.0)
    v = rng.normal(size=(6, 4))
    assert np.allclose(dv.rotate(v), v @ M.T, atol=1e-14)


# ------------------------------------------------------ the secondary turntable
def test_turntable_drag_is_screen_anchored():
    """Drag right: +w flows toward screen-right; drag down: screen-down.
    Each single-axis drag is exactly the simple rotation at the
    OrbitCamera drag rate (5 rad per full window height)."""
    view = unit_view()
    height = 500.0
    speed = DRAG_RATE / height
    w = np.array([1.0, 0.0, 0.0, 0.0])

    right = Turntable4D()
    right.drag(100.0, 0.0, height, view)
    th = speed * 100.0
    assert np.allclose(right.rotation.rotate(w), [math.cos(th), math.sin(th), 0.0, 0.0], atol=1e-15)
    assert np.allclose(
        right.rotation.to_matrix(), DoubleVersor.simple([1.0, 0.0, 0.0], th).to_matrix(), atol=1e-15
    )

    down = Turntable4D()
    down.drag(0.0, 100.0, height, view)
    assert np.allclose(down.rotation.rotate(w), [math.cos(th), 0.0, -math.sin(th), 0.0], atol=1e-15)

    # a diagonal drag is the horizontal then the vertical increment, in
    # that fixed order (SO(4) increments do not commute)
    both = Turntable4D()
    both.drag(100.0, 60.0, height, view)
    want = (
        DoubleVersor.simple([0.0, -1.0, 0.0], speed * 60.0)
        .combine(DoubleVersor.simple([1.0, 0.0, 0.0], speed * 100.0))
    )
    assert np.allclose(both.rotation.to_matrix(), want.to_matrix(), atol=1e-14)


def test_turntable_reaches_views_a_two_angle_family_misses():
    """Incremental pair state, not a stateless (w,x)/(w,z) angle pair:
    that family keeps the dropped direction n = R^-1(w) exactly in the
    xzw hyperplane (both plane rotations fix y), while composed pair
    increments with the screen axes do not -- views that need to look
    "past y into w" are reachable.  (The two screen axes pin n's y
    component only when both lie in the xz-plane -- a camera exactly
    along y, where the increments ARE the rejected family; any orbit
    drag moves the view direction off it.)"""
    view = unit_view()  # screen axes x and y
    turn = Turntable4D()
    turn.drag(100.0, 0.0, 500.0, view)  # +1 rad in the (w, x) plane
    turn.drag(0.0, 100.0, 500.0, view)  # +1 rad in the (w, -y) plane
    th = DRAG_RATE / 500.0 * 100.0
    want = DoubleVersor.simple([0.0, -1.0, 0.0], th).combine(
        DoubleVersor.simple([1.0, 0.0, 0.0], th)
    )
    assert np.allclose(turn.rotation.to_matrix(), want.to_matrix(), atol=1e-14)
    n = turn.rotation.inverted().rotate(np.array([1.0, 0.0, 0.0, 0.0]))
    assert abs(n[2]) > 0.5  # sin(1 rad) off the pinned hyperplane

    # the rejected stateless composition R_zw(b) R_xw(a) pins n_y to 0
    for a, b in [(0.3, -0.9), (1.2, 0.4), (-2.0, 2.7)]:
        family = DoubleVersor.simple([0.0, 0.0, 1.0], b).combine(
            DoubleVersor.simple([1.0, 0.0, 0.0], a)
        )
        n_family = family.inverted().rotate(np.array([1.0, 0.0, 0.0, 0.0]))
        assert abs(n_family[2]) < 1e-15


def test_turntable_escapes_when_the_view_leaves_the_degenerate_axes():
    """Looking exactly along y, both screen axes lie in the xz-plane and
    the drags reproduce the pinned (w,x)/(w,z) family; one orbit step off
    that view moves the axes and the same drags reach n_y != 0 again."""
    pinned = Turntable4D()
    view = look_at([0.0, -8.0, 0.0], [0.0, 0.0, 0.0], (0.0, 0.0, 1.0))
    assert np.allclose(view[:2, :3], [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    for dx, dy in [(40.0, 0.0), (0.0, 40.0), (-25.0, 35.0)] * 20:
        pinned.drag(dx, dy, 500.0, view)
    n = pinned.rotation.inverted().rotate(np.array([1.0, 0.0, 0.0, 0.0]))
    assert abs(n[2]) < 1e-12

    turned = Turntable4D()
    view2 = look_at([0.5, -8.0, 2.0], [0.0, 0.0, 0.0], (0.0, 0.0, 1.0))
    for dx, dy in [(40.0, 0.0), (0.0, 40.0), (-25.0, 35.0)] * 20:
        turned.drag(dx, dy, 500.0, view2)
    n2 = turned.rotation.inverted().rotate(np.array([1.0, 0.0, 0.0, 0.0]))
    assert abs(n2[2]) > 1e-3


def test_turntable_stays_on_the_manifold_and_resets(rng):
    """No poles: arbitrarily large drags stay a unit pair (a rotation
    matrix to 1e-12); reset is the identity."""
    turn = Turntable4D()
    view = look_at([3.0, 5.0, 7.0], [0.0, 0.0, 0.0], (0.0, 0.0, 1.0))
    for _ in range(2000):
        turn.drag(rng.uniform(-500, 500), rng.uniform(-500, 500), 500.0, view)
    M = turn.rotation.to_matrix()
    assert np.allclose(M.T @ M, np.eye(4), atol=1e-12)
    assert np.isclose(np.linalg.det(M), 1.0, atol=1e-12)
    turn.reset()
    assert np.allclose(turn.rotation.to_matrix(), np.eye(4), atol=1e-15)


# ----------------------------------------------------------- the projected scene
def test_scene4d_projects_through_the_matrix(rng):
    """The projection is the 4x4 form: center about the 4D bounds center,
    act with M = to_matrix(), drop the rotated w -- and the sprites are
    the projected positions in body order."""
    rot = DoubleVersor(rand_versor(rng), rand_versor(rng))
    scene = scene4d(rotation=rot)
    c = 0.5 * (POS4.min(0) + POS4.max(0))
    centered = POS4 - c
    p4q = np.c_[centered[:, 3], centered[:, :3]]
    want = p4q @ rot.to_matrix().T
    assert np.allclose(scene.pos, want[:, 1:] + c[:3], atol=1e-14)
    sprites = scene.sprites()
    assert np.array_equal(sprites["p"], scene.pos[sprites["id"]].astype(np.float32))
    assert isinstance(scene.rotation, DoubleVersor)
    assert np.allclose(scene.rotation.to_matrix(), rot.to_matrix())


def test_scene4d_frame_corners_bound_every_rotation(rng):
    """The framing cube (the 4D bounding ball) contains the projection at
    ANY rotation -- checked against a bound computed INDEPENDENTLY of
    _bound_radius: every sprite's surface (center distance plus its OWN
    radius, a per-body scale included) and the projected cell corners,
    neither of which the projection itself depends on."""
    scales = np.where(np.arange(len(POS4)) == 1, 3.0, 1.0)
    scene = scene4d(box=(8.0, 7.0, 6.0, 0.0, 0.0, 0.0), scales=scales)
    corners = scene.frame_corners()
    c3 = scene.center4[:3]
    assert np.allclose(corners.mean(0), c3)
    half = np.ptp(corners[:, 0]) / 2.0
    for _ in range(5):
        scene.rotate(DoubleVersor(rand_versor(rng), rand_versor(rng)), exact=False)
        sprites = scene.sprites()
        reach = np.linalg.norm(sprites["p"] - c3, axis=1) + sprites["r"]
        assert reach.max() <= half + 1e-5  # every sphere inside the cube
        ends = np.r_[scene.capsules["p0"], scene.capsules["p1"]]
        assert np.linalg.norm(ends - c3, axis=1).max() <= half + 1e-4


def reference_capsules(box, rotation, center4):
    """The tesseract outline built independently of the implementation:
    the 16 corners as the explicit sign product (corner bit k = the +
    half of the k-th axis, x/y/z/w order, w half-length L_x/2 -- the
    hypercubic cell) and the 32 edges as the Hamming-1 corner pairs,
    rotated through the PAIR product (the implementation projects through
    to_matrix, a different arithmetic path)."""
    half = np.array([box[0], box[1], box[2], box[0]]) / 2.0
    corners = np.array(
        [[(-1.0 if i & (1 << k) else 1.0) * half[k] for k in range(4)]
         for i in range(16)]
    )
    rel = corners - center4
    q = np.c_[rel[:, 3], rel[:, :3]]
    p3 = rotation.rotate(q)[:, 1:] + center4[:3]
    edges = [
        (i, j)
        for i in range(16)
        for j in range(i + 1, 16)
        if (i ^ j).bit_count() == 1
    ]
    return np.array([np.r_[p3[i], p3[j]] for i, j in edges])


def canonical_edges(ends):
    """An (M, 6) endpoint array in a canonical order -- each edge's two
    endpoints sorted, then the edges sorted -- so two enumerations of the
    same edge SET compare directly."""
    lo, hi = np.array(ends[:, :3], np.float64), np.array(ends[:, 3:], np.float64)
    flip = np.array([tuple(a) > tuple(b) for a, b in zip(lo, hi)])  # lex (x, y, z)
    lo[flip], hi[flip] = hi[flip].copy(), lo[flip].copy()
    both = np.c_[lo, hi]
    return both[np.lexsort(both.T[::-1])]  # full lexicographic row order


def test_scene4d_box_outline_is_the_projected_tesseract(rng):
    box = (8.0, 7.0, 6.0, 0.0, 0.0, 0.0)
    scene = scene4d(box=box)
    assert len(scene.capsules) == 32
    got = np.array([np.r_[c["p0"], c["p1"]] for c in scene.capsules])
    want = reference_capsules(box, scene.rotation, scene.center4)
    assert np.allclose(canonical_edges(got), canonical_edges(want), atol=1e-5)

    rot = DoubleVersor(rand_versor(rng), rand_versor(rng))
    scene.rotate(rot)
    got = np.array([np.r_[c["p0"], c["p1"]] for c in scene.capsules])
    assert np.allclose(
        canonical_edges(got), canonical_edges(reference_capsules(box, rot, scene.center4)),
        atol=1e-5,
    )

    # at the identity the two w-cells project coincident: the 8 w-edges
    # are degenerate points and the four edges along each axis come in
    # two equal sets (4 per cell)
    scene.rotate(DoubleVersor.identity())
    lengths = np.linalg.norm(scene.capsules["p1"] - scene.capsules["p0"], axis=1)
    want_lengths = np.repeat([0.0, 6.0, 7.0, 8.0], 8)  # w, z, y, x
    assert np.allclose(np.sort(lengths), want_lengths, atol=1e-6)


def test_scene4d_rejects_polyhedra():
    """A polyhedron type a BODY uses raises naming the type -- a rotated
    4D polyhedron has no congruent 3D template.  A stale shape declaration
    for a type no body uses is none of the scene's business (the reader
    reaches this path only through four_d=True, whose own check names the
    type's NAME)."""
    cube = extract_facets(
        np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
    )
    tindex = np.r_[np.zeros(len(POS4) - 1, np.int64), 1]  # one body is a cube
    with pytest.raises(ValueError, match="type 1 carries a Facets"):
        Scene4D(POS4, tindex, [sphere(0.5), cube], [(1, 1, 1)] * 2)


def test_scene4d_carries_per_body_scales_and_opacities():
    """The expression-edit pipeline's per-body state rides through 4D
    exactly as through 3D: a scaled body is its own exact template (its
    sprite radius scales), a fixed opacity lands on its sprite."""
    body_alphas = np.where(np.arange(len(POS4)) == 1, 0.5, 1.0)
    scales = np.where(np.arange(len(POS4)) == 1, 3.0, 1.0)
    scene = scene4d(scales=scales, body_alphas=body_alphas)
    sprites = scene.sprites()
    row = np.flatnonzero(sprites["id"] == 1)[0]
    assert sprites["r"][row] == pytest.approx(1.5)
    assert sprites["a"][row] == pytest.approx(0.5)
    scene.rotate(DoubleVersor.simple([1.0, 0.0, 0.0], 0.3))
    assert np.array_equal(
        scene.sprites()["p"], scene.pos[scene.sprites()["id"]].astype(np.float32)
    )


def test_scene4d_drag_path_is_display_only_until_settle(device):
    """exact=False refreshes the display (positions/sprites/capsules) but
    keeps the PixelScene stale (scene.stale says so); exact=True drops
    it; rotate(None) KEEPS the vantage (the settle idiom, never a rewind
    to identity); the returned tuple is positional for Viewer.set_buffers;
    scene.render forces exactness (a PNG is never the stale composite)."""
    import inspect

    from gui import Viewer

    scene = scene4d(device=device)
    light = key_light_dir(unit_view())
    px = scene.pixel(light)
    buffers = scene.rotate(DoubleVersor.simple([1.0, 0.0, 0.0], 0.4), exact=False)
    assert scene._pixel is px  # stale physics held through the drag
    assert scene.stale is True
    assert buffers[3] is not None and len(buffers[3]) == len(POS4)
    assert buffers[0] is None and buffers[1] is None and buffers[2] is None
    assert np.array_equal(buffers[3], scene.sprites())
    assert np.array_equal(buffers[4], scene.capsules)
    # the Viewer applies it positionally: set_buffers(soup, occ, S, sprites,
    # capsules) -- the None entries mean "keep the current buffers"
    params = list(inspect.signature(Viewer.set_buffers).parameters)[1:]
    assert params == ["soup", "occ", "S", "sprites", "capsules"]
    assert len(buffers) == len(params)

    turned = DoubleVersor.simple([1.0, 0.0, 0.0], 0.8)
    scene.rotate(turned, exact=True)
    assert scene._pixel is None and not scene.stale
    assert scene.pixel(light) is not px  # rebuilt at the settled projection
    last = DoubleVersor.simple([0.0, 1.0, 0.0], 0.2)
    scene.rotate(last, exact=False)
    scene.rotate(None, exact=True)  # settle at the CURRENT vantage
    assert np.allclose(scene.rotation.to_matrix(), last.to_matrix(), atol=1e-15)
    assert not np.allclose(last.to_matrix(), np.eye(4))  # nothing rewound
    scene.render(unit_view(), 3.0, 32, 32)
    assert not scene.stale


def test_scene4d_render_matches_the_projected_3d_scene(device):
    """A Scene4D at a turntable vantage renders byte-for-byte what the
    hand-projected 3D scene renders: the projection IS a 3D sphere scene,
    AO/shadows/shading and the cell outline included."""
    scene = scene4d(box=(8.0, 7.0, 6.0, 0.0, 0.0, 0.0), device=device)
    turn = Turntable4D()
    turn.drag(120.0, -70.0, 400.0, look_at([2.0, 1.0, 6.0], [0.0, 0.0, 0.0], (0.0, 0.0, 1.0)))
    scene.rotate(turn.rotation, exact=True)
    view = look_at([1.2, 1.1, 4.0], [0.2, 0.1, 0.0], (0.0, 0.0, 1.0))
    vfov = 5.0
    got = scene.render(view, vfov, 96, 64)

    light = key_light_dir(view)
    ident = np.tile((1.0, 0.0, 0.0, 0.0), (len(POS4), 1))
    want = render_rgba(
        np.zeros(0, SOUP_DTYPE),
        np.zeros(0),
        np.zeros(0),
        96,
        64,
        view,
        vfov,
        light,
        light_scale=AO_LIGHT_SCALE,
        sky=AO_SKY,
        opaque_bg=True,
        sprites=build_sprites(scene.pos, np.zeros(len(POS4), np.int64), sphere(0.5), scene.colors),
        pixel=PixelScene(
            scene.pos, ident, sphere(0.5), np.zeros(len(POS4), np.int64), None, light,
            device=device,
        ),
        capsules=scene.capsules,
        device=device,
    )
    assert (got[..., 3] > 0).any()
    assert_image_close(got, want, tol=1)


def test_all_sphere_dispatch_skips_the_pixel_scene(device, monkeypatch):
    """compute/shadows have no slots for an all-sphere scene: they return
    EXACTLY what the engine returns (compared against ittyon.compute on
    the GPU) WITHOUT building the scene's grids -- the sphere physics is
    per pixel, through `pixel`."""
    scene = Scene(
        POS4[:, :3],
        np.tile((1.0, 0.0, 0.0, 0.0), (len(POS4), 1)),
        np.zeros(len(POS4), np.int64),
        sphere(0.5),
        [(1.0, 1.0, 1.0)],
    )
    light = key_light_dir(np.eye(4))
    occ, S = scene.compute(light)
    want = ittyon.compute(
        scene.pos, scene.quat, sphere(0.5), light, device=device
    )
    assert np.array_equal(occ, want[0]) and np.array_equal(S, want[1])

    def boom(*a, **k):  # noqa: ARG001
        raise AssertionError("PixelScene built for an all-sphere dispatch")

    monkeypatch.setattr("gui.scene.PixelScene", boom)
    occ2, S2 = scene.compute(light)  # no PixelScene: the shortcut holds
    assert len(occ2) == len(S2) == 0
    with pytest.raises(ValueError):  # the engine's own guard survives it
        Scene(POS4[:, :3], scene.quat, scene.tindex, sphere(0.5),
              [(1.0, 1.0, 1.0)], d_cut_diam=-1.0).compute(light)


def test_set_light_is_idempotent(device):
    """PixelScene.set_light at the SAME light rebuilds nothing -- the
    interactive view refreshes the light tables every navigating frame,
    and a 4D drag turns the data without turning the camera-locked light
    (the shadow grid alone is ~14 ms at 100 000 bodies)."""
    px = PixelScene(
        POS4[:, :3],
        np.tile((1.0, 0.0, 0.0, 0.0), (len(POS4), 1)),
        sphere(0.5),
        None,
        None,
        key_light_dir(np.eye(4)),
        device=device,
    )
    grids = px._g
    px.set_light(key_light_dir(np.eye(4)))  # the same direction
    assert px._g is grids  # nothing rewritten
    other = key_light_dir(look_at([3.0, 1.0, 5.0], [0, 0, 0], (0, 0, 1)))
    px.set_light(other)
    assert px._g is not grids and np.allclose(px.light, other / np.linalg.norm(other))


# ------------------------------------------------------------------ the reader
def write_gsd(path, frames):
    with gh.open(name=str(path), mode="w") as t:
        for f in frames:
            t.append(f)
    return Path(path)


def frame_4d(n=3, charge=None, shapes=None):
    f = gh.Frame()
    f.particles.N = n
    f.particles.position = np.arange(3 * n, dtype=np.float64).reshape(n, 3) * 0.25
    f.particles.charge = (
        np.array([0.5, -1.5, 2.25]) if charge is None else np.asarray(charge, np.float64)
    )
    f.particles.orientation = np.tile((1.0, 0.0, 0.0, 0.0), (n, 1))
    f.particles.angmom = np.tile((0.5, 0.5, 0.5, 0.5), (n, 1))  # the 2nd orientation
    f.particles.types = ["A"]
    f.particles.typeid = np.zeros(n, np.int64)
    f.particles.type_shapes = shapes if shapes is not None else [{}]
    f.configuration.box = [8.0, 8.0, 8.0, 0.0, 0.0, 0.0]
    return f


def test_read_frame_maps_charge_to_w(tmp_path):
    charge = np.array([0.5, -1.5, 2.25])
    g = read_frame(write_gsd(tmp_path / "4d.gsd", [frame_4d(charge=charge)]))
    assert g.is4d
    assert np.array_equal(g.w, charge)
    assert np.array_equal(g.pos4, np.column_stack([g.pos, charge]))
    assert "4D" in g.summary()
    # the second orientation (angmom) rides along unused, still readable
    norms = np.linalg.norm(g.gsd_frame.particles.angmom, axis=1)
    assert np.allclose(norms, 1.0)


def test_read_frame_3d_is_unchanged(tmp_path):
    f = gh.Frame()  # a plain 3D frame: charge (and angmom) never set
    f.particles.N = 3
    f.particles.position = np.zeros((3, 3))
    f.particles.types = ["A"]
    f.particles.typeid = np.zeros(3, np.int64)
    f.particles.type_shapes = [{}]
    f.configuration.box = [8.0, 8.0, 8.0, 0.0, 0.0, 0.0]
    g = read_frame(write_gsd(tmp_path / "3d.gsd", [f]))
    assert not g.is4d and g.w is None and g.pos4 is None
    assert "4D" not in g.summary()


def test_charged_3d_trajectories_stay_3d_and_four_d_overrides(tmp_path):
    """The detection contract end to end: an ordinary CHARGED 3D
    trajectory of polyhedra still opens 3D (charge unused), exactly as
    before 4D mode -- a charged frame that is not all spheres is not this
    4D format -- while four_d=True names the type and refuses it.
    Forcing works both ways, for the files the inference cannot know."""
    shape = {"type": "ConvexPolyhedron", "rounding_radius": 0, "vertices": TETRA}
    path = write_gsd(tmp_path / "charged3d.gsd", [frame_4d(shapes=[shape])])
    g = read_frame(path)  # inferred: NOT this 4D format
    assert not g.is4d and g.w is None
    assert "4D" not in g.summary()
    with pytest.raises(ValueError, match="type 'A'.*spheres only"):
        read_frame(path, four_d=True)  # explicit: this frame cannot be drawn

    # a charged 3D SPHERE trajectory reads 4D by the format's contract
    # (charge is otherwise unused); four_d=False keeps it 3D
    spheres = write_gsd(tmp_path / "charged_spheres.gsd", [frame_4d()])
    assert read_frame(spheres).is4d
    assert not read_frame(spheres, four_d=False).is4d

    # a zero-charge frame is 3D by inference, 4D at w = 0 when forced
    zero = frame_4d(charge=np.zeros(3))
    zpath = write_gsd(tmp_path / "zero.gsd", [zero])
    assert not read_frame(zpath).is4d
    forced = read_frame(zpath, four_d=True)
    assert forced.is4d and np.array_equal(forced.w, np.zeros(3))


def test_scene_from_builds_scene4d(tmp_path):
    g = read_frame(write_gsd(tmp_path / "4d.gsd", [frame_4d()]))
    scene = scene_from(g)
    assert isinstance(scene, Scene4D)
    assert len(scene.capsules) == 32  # the hypercubic cell (L_w = L_x)
    assert np.allclose(scene.rotation.to_matrix(), np.eye(4))
    rot = DoubleVersor.simple([1.0, 0.0, 0.0], 0.5)
    turned = scene_from(g, rotation=rot)
    assert np.allclose(turned.rotation.to_matrix(), rot.to_matrix())
    # the vantage survived the rebuild: the projection is the reference one
    c = 0.5 * (g.pos4.min(0) + g.pos4.max(0))
    rel = g.pos4 - c
    p4q = np.c_[rel[:, 3], rel[:, :3]]
    want = p4q @ rot.to_matrix().T
    assert np.allclose(turned.pos, want[:, 1:] + c[:3], atol=1e-12)
    assert len(scene_from(g, box=False).capsules) == 0
    with pytest.raises(ValueError, match="facet ink"):
        scene_from(g, edges=True)


@pytest.mark.skipif(not HYPERCUBES.exists(), reason="the 4D trajectory is not in the tree")
def test_the_hypercube_trajectory_reads(device):
    """The real 4D file: charge IS w, angmom is the second orientation,
    and a turn through w projects and rotates a 10 000-sphere scene."""
    g = read_frame(HYPERCUBES)
    assert g.is4d and len(g.pos) == 10000
    assert g.w.shape == (10000,)
    assert np.allclose(np.linalg.norm(g.gsd_frame.particles.angmom, axis=1), 1.0, atol=1e-6)
    assert "4D" in g.summary()
    scene = scene_from(g)
    assert isinstance(scene, Scene4D)
    scene.rotate(Turntable4D().rotation, exact=False)
    assert len(scene.pos) == 10000
    assert np.isfinite(scene.pos).all()


# ----------------------------------------------------- the window's 4D wiring
def scene4d_clusters(device=None, **kw):
    """Two 30-sphere clusters at w = +-2.5 (one on the x axis, one on the
    y axis): a turn through w visibly re-projects them, so the window's
    drag path and its settle can be checked in pixels."""
    rng = np.random.default_rng(11)
    a = rng.normal(scale=0.25, size=(30, 3)) + np.array([0.0, 0.0, 0.0])
    b = rng.normal(scale=0.25, size=(30, 3)) + np.array([2.2, 0.0, 0.0])
    pos4 = np.vstack(
        [
            np.c_[a, np.full(30, 2.5)],
            np.c_[b, np.full(30, -2.5)],
        ]
    )
    tindex = np.r_[np.zeros(30, np.int64), np.ones(30, np.int64)]
    return Scene4D(
        pos4, tindex, sphere(0.35), [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)],
        device=device, **kw
    )


def viewer4d(device, rotation=None, **kw):
    """A Viewer over a 4D scene on an offscreen canvas, exactly as
    MainWindow binds it (shadows, pixels, sprites, hyper, rotation)."""
    rendercanvas = pytest.importorskip("rendercanvas.offscreen")
    scene = scene4d_clusters(device=device, rotation=rotation)
    light = key_light_dir(OrbitCamera(1.0, 1.0, AZ0, EL0).view())
    canvas = rendercanvas.OffscreenRenderCanvas(size=(96, 96))
    v = Viewer(
        scene.soup(),
        *scene.compute(light),
        shadows=scene.shadows,
        pixels=scene.pixel,
        sprites=scene.sprites(),
        hyper=scene.rotate,
        rotation=scene.rotation,
        corners=scene.frame_corners(),  # MainWindow's own binding, complete
        canvas=canvas,
        device=device,
        **kw,
    )
    canvas.draw()
    return v, scene


def send(canvas, kind, **kw):
    canvas.submit_event({"event_type": kind, **kw})


SHIFT = {"button": 1, "buttons": (1,), "modifiers": ("Shift",)}
PLAIN = {"button": 1, "buttons": (1,), "modifiers": ()}


def test_viewer_shift_drag_turns_w_and_settles_exact(device):
    """The whole window path: SHIFT-drag routes to the secondary
    turntable (the 3D camera never moves), the drag frames are the cheap
    stale preview, and once navigation settles the exact refresh lands --
    the frame then matches render_rgba at the turned projection, cell
    outline and per-pixel AO/shadows included."""
    v, scene = viewer4d(device)
    before = (v.cam.az, v.cam.el, v.turn4d.rotation.to_matrix().copy())
    pixel0 = scene._pixel  # built by the first draw

    send(v.canvas, "pointer_down", x=30, y=30, **PLAIN)
    send(v.canvas, "pointer_move", x=80, y=44, **SHIFT)
    send(v.canvas, "pointer_move", x=88, y=50, **SHIFT)
    v.canvas._process_events()

    assert (v.cam.az, v.cam.el) == before[:2]  # the camera never moved
    turned = v.turn4d.rotation.to_matrix()
    assert not np.allclose(turned, before[2])
    assert scene.stale  # the drag path: display moved, physics held
    assert scene._pixel is pixel0
    assert np.allclose(scene.rotation.to_matrix(), turned)  # in sync
    # the cheap buffers reached the raster, in the fast same-mask path
    assert np.array_equal(v.raster._sprites["p"], scene.sprites()["p"])
    assert v.raster._s_order is None and v.raster._s_mask is not None

    v._nav_time = 0.0  # settled: the exact refresh replaces the physics
    got = v.canvas.draw()
    assert not scene.stale and v._turned4d is False
    assert scene._pixel is not pixel0  # rebuilt at the turned projection

    light = key_light_dir(v.cam.view())
    want = render_rgba(
        np.zeros(0, SOUP_DTYPE),
        np.zeros(0),
        np.zeros(0),
        96,
        96,
        v.cam.view(),
        v.cam.vfov,
        light,
        light_scale=ittyon.AO_LIGHT_SCALE,
        sky=ittyon.AO_SKY,
        opaque_bg=True,
        sprites=scene.sprites(),
        pixel=PixelScene(
            scene.pos, scene.quat, sphere(0.35), scene.tindex, None, light,
            device=device,
        ),
        capsules=scene.capsules,
        device=device,
    )
    assert ((got[..., 3] > 0) == (want[..., 3] > 0)).mean() > 0.99
    assert_image_close(got, want, tol=1)


def test_viewer_plain_navigation_never_pays_the_4d_rebuild(device):
    """A plain drag still orbits, and a zoom (or any 3D navigation) of a
    4D scene rebuilds nothing 4D: the per-pixel tables are positional,
    and the projection did not move -- only the light tables follow the
    camera, as in any 3D scene."""
    v, scene = viewer4d(device)
    az0 = v.cam.az
    pixel0 = scene._pixel

    send(v.canvas, "pointer_down", x=40, y=40, **PLAIN)
    send(v.canvas, "pointer_move", x=90, y=55, **PLAIN)
    send(v.canvas, "pointer_up", x=90, y=55, button=0, buttons=(), modifiers=())
    send(v.canvas, "wheel", x=48, y=48, dx=0, dy=-0.12)
    v.canvas._process_events()
    assert v.cam.az != az0  # the orbit ran
    assert np.allclose(scene.rotation.to_matrix(), np.eye(4))  # nothing turned

    v._nav_time = 0.0  # settled
    v.canvas.draw()
    assert scene._pixel is pixel0  # no 4D rebuild: nothing 4D changed
    assert not scene.stale


def test_viewer_shift_may_arrive_and_leave_mid_drag(device):
    """The modifier is re-read every event: one drag can orbit, turn
    through w, and orbit again, in any order."""
    v, scene = viewer4d(device)
    az0, rot0 = v.cam.az, v.turn4d.rotation.to_matrix().copy()
    send(v.canvas, "pointer_down", x=20, y=20, **PLAIN)
    send(v.canvas, "pointer_move", x=45, y=20, **PLAIN)  # orbit
    send(v.canvas, "pointer_move", x=45, y=60, **SHIFT)  # turn through w
    send(v.canvas, "pointer_move", x=70, y=60, **PLAIN)  # orbit again
    send(v.canvas, "pointer_up", x=70, y=60, button=0, buttons=(), modifiers=())
    v.canvas._process_events()
    assert v.cam.az != az0  # the orbit legs moved the camera
    assert not np.allclose(v.turn4d.rotation.to_matrix(), rot0)  # the w leg
    assert scene.stale and v._turned4d  # the settle still pends


def test_viewer_syncs_the_turntable_to_a_pre_turned_scene(device):
    """A scene built at a rotation hands it to the turntable (the
    constructor and every set_scene): the first SHIFT-drag composes onto
    what is on screen instead of jumping in from the identity turn."""
    pre = DoubleVersor.simple([1.0, 0.0, 0.0], 0.5)
    v, scene = viewer4d(device, rotation=pre)
    assert np.allclose(v.turn4d.rotation.to_matrix(), pre.to_matrix())
    assert np.allclose(scene.rotation.to_matrix(), pre.to_matrix())

    # a set_scene at a DIFFERENT rotation re-syncs (MainWindow's load path)
    other = DoubleVersor(rand_versor(np.random.default_rng(3)), rand_versor(np.random.default_rng(4)))
    scene2 = scene4d_clusters(device=device, rotation=other)
    light = key_light_dir(v.cam.view())
    v.set_scene(
        scene2.soup(), *scene2.compute(light), sprites=scene2.sprites(),
        shadows=scene2.shadows, pixels=scene2.pixel, hyper=scene2.rotate,
        rotation=scene2.rotation, corners=scene2.frame_corners(),
    )
    assert np.allclose(v.turn4d.rotation.to_matrix(), other.to_matrix())
    v._nav_time = 0.0
    v.canvas.draw()  # the defensive settle refresh: exact, nothing stale
    assert not scene2.stale and v._turned4d is False


def test_viewer_frames_the_4d_ball_once(device):
    """The framing hint, pinned through the Viewer's OWN camera: the vfov
    the bounding cube set at construction still covers every projection
    in VIEW space at any rotation -- a full turn through w never leaves
    the frame and never needs a re-frame."""
    v, scene = viewer4d(device)
    for _ in range(4):
        v.turn4d.drag(500.0, -300.0, 500.0, v.cam.view())  # a big turn
        v.set_buffers(*v._hyper(v.turn4d.rotation, exact=False))
        c = scene.pos @ v.cam.view()[:3, :3].T + v.cam.view()[:3, 3]
        assert np.abs(c[:, 1]).max() < v.cam.vfov  # inside the vertical frame
        assert np.abs(c[:, 0]).max() < v.cam.vfov  # (square canvas)


def test_viewer_freeze_mode_holds_the_preview_until_settle(device, monkeypatch):
    """"freeze" shadows: the moving frames rasterize the turned DISPLAY with
    the held physics (the turn pends), and the first settled frame replaces
    it -- the poll keeps asking until then."""
    monkeypatch.setattr("gui.window.MODE", "freeze")
    v, scene = viewer4d(device)
    pixel0 = scene._pixel

    send(v.canvas, "pointer_down", x=30, y=40, **SHIFT)
    send(v.canvas, "pointer_move", x=85, y=40, **SHIFT)
    send(v.canvas, "pointer_up", x=85, y=40, button=0, buttons=(), modifiers=())
    v.canvas._process_events()
    moving = v.canvas.draw()  # still inside SETTLE: the stale preview draws
    assert v._turned4d and scene._pixel is pixel0
    assert (moving[..., 3] > 0).mean() > 0.05  # the turned display shows

    v._nav_time = 0.0  # settled
    v.canvas.draw()
    assert not v._turned4d and scene._pixel is not pixel0
    assert not scene.stale


def test_opacity_edit_refreshes_the_per_pixel_tables(device):
    """MainWindow's per-body opacity flow (set_alphas -> set_buffers) and a
    GHOSTED 4D turn through the settle: the mask CHANGE reorders the
    sprites (the cache's recompute path), the rebuilt PixelScene rebinds
    (the ghost pipe's cached bind dropped), and the settled frame matches
    render_rgba at the new alphas and the turned projection."""
    v, scene = viewer4d(device)
    light = key_light_dir(v.cam.view())

    scene.set_alphas([1.0, 0.05])  # MainWindow._push_edits' body-alpha path
    occ, S = scene.compute(light)
    v.set_buffers(scene.soup(), occ, S, sprites=scene.sprites())
    v.raster.set_pixel(scene.pixel(light))
    got = v.canvas.draw()
    assert v.raster._s_order is not None  # the mask changed: reordered
    want = render_rgba(
        np.zeros(0, SOUP_DTYPE), occ, S, 96, 96, v.cam.view(), v.cam.vfov,
        light, light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY,
        opaque_bg=True, sprites=scene.sprites(), pixel=scene.pixel(light),
        device=device,
    )
    assert_image_close(got, want, tol=1)

    # now turn the ghosted scene and settle: still exact
    send(v.canvas, "pointer_down", x=30, y=40, **SHIFT)
    send(v.canvas, "pointer_move", x=88, y=52, **SHIFT)
    send(v.canvas, "pointer_up", x=88, y=52, button=0, buttons=(), modifiers=())
    v.canvas._process_events()
    v._nav_time = 0.0
    got = v.canvas.draw()
    light = key_light_dir(v.cam.view())
    want = render_rgba(
        np.zeros(0, SOUP_DTYPE), np.zeros(0), np.zeros(0), 96, 96,
        v.cam.view(), v.cam.vfov, light,
        light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY, opaque_bg=True,
        sprites=scene.sprites(),
        pixel=PixelScene(scene.pos, scene.quat, sphere(0.35), scene.tindex,
                         scene._alpha_bodies(), light, device=device),
        device=device,
    )
    assert_image_close(got, want, tol=1)


def test_mainwindow_loads_either_dimension(app, tmp_path, device):
    """The GSD tile's load path across dimensions: a 3D file into a 4D
    window degrades it to plain 3D (no crash -- the rotation handover is
    gated on the INCOMING frame), the turntable resets, and a 4D reload
    rebuilds at the carried vantage."""
    from gui import MainWindow

    g4 = read_frame(write_gsd(tmp_path / "a4d.gsd", [frame_4d()]))
    f3 = gh.Frame()  # a plain 3D frame
    f3.particles.N = 3
    f3.particles.position = np.zeros((3, 3))
    f3.particles.types = ["A"]
    f3.particles.typeid = np.zeros(3, np.int64)
    f3.particles.type_shapes = [{}]
    f3.configuration.box = [8.0, 8.0, 8.0, 0.0, 0.0, 0.0]
    g3 = read_frame(write_gsd(tmp_path / "b3d.gsd", [f3]))

    win = MainWindow(scene_from(g4, device=device), frame=g4, title="4d")
    try:
        v = win.viewer
        assert v.turn4d is not None and v._hyper is not None
        v.turn4d.drag(140.0, -60.0, 400.0, v.cam.view())  # turn through w
        v._turned4d = True
        v.set_buffers(*v._hyper(v.turn4d.rotation, exact=False))
        turned = v.turn4d.rotation.to_matrix().copy()

        win._load_gsd(g3)  # 3D into the 4D window: degrades, no crash
        assert v._hyper is None
        assert not hasattr(win.scene, "rotation")
        assert np.allclose(v.turn4d.rotation.to_matrix(), np.eye(4))

        win._load_gsd(g4)  # back to 4D: fresh vantage (3D carried none)
        assert v._hyper is not None
        assert np.allclose(v.turn4d.rotation.to_matrix(), np.eye(4))

        v.turn4d.drag(140.0, -60.0, 400.0, v.cam.view())
        v._turned4d = True
        v.set_buffers(*v._hyper(v.turn4d.rotation, exact=False))
        win._load_gsd(g4)  # a 4D reload KEEPS the turned vantage
        assert np.allclose(v.turn4d.rotation.to_matrix(), turned, atol=1e-9)
        assert np.allclose(win.scene.rotation.to_matrix(), turned, atol=1e-9)
    finally:
        win.Close()
        win.Destroy()


def test_winner_ids_span_the_full_u32(device):
    """The sphere winner-id target packs the id into its two u16 channels:
    a 65 539-body scene's LAST sphere (id 65 538 -- past the old 65 534
    cap, which set_sprites used to refuse) renders shaded at its own
    body's physics.  Sprite scenes of 10^5-5*10^5 bodies are the 4D
    format's own sizes."""
    n = 65_539
    rng = np.random.default_rng(0)
    pos = rng.uniform(-800.0, 800.0, (n, 3))  # a sparse filler cloud
    pos[-1] = 0.0  # the probe: a big orange sphere at the HIGHEST body id
    tid = np.zeros(n, np.int64)
    tid[-1] = 1
    templates = [sphere(1.0), sphere(3.0)]
    colors = [(0.1, 0.2, 0.3), (0.9, 0.5, 0.1)]
    view = look_at([0.0, 20.0, 2.0], [0.0, 0.0, 0.0], (0.0, 0.0, 1.0))
    light = key_light_dir(view)
    sprites = build_sprites(pos, tid, templates, colors)
    px = PixelScene(
        pos, np.tile((1.0, 0.0, 0.0, 0.0), (n, 1)), templates, tid, None,
        light, device=device,
    )
    img = render_rgba(
        np.zeros(0, SOUP_DTYPE), np.zeros(0), np.zeros(0), 64, 64, view,
        6.0, light, sprites=sprites, pixel=px, opaque_bg=True, device=device,
    )
    c = img[32, 32]
    assert c[3] == 255 and c[0] > c[1] > c[2]  # id 65 538 won and shaded


def test_rotation_is_refused_for_3d_frames(tmp_path):
    """The dimension guard at both entry points: `scene_from` and
    `view_gsd` refuse a rotation for a 3D frame (there is nothing to
    turn) instead of silently ignoring it."""
    g = read_frame(write_gsd(tmp_path / "4d.gsd", [frame_4d()]))
    f3 = gh.Frame()
    f3.particles.N = 3
    f3.particles.position = np.zeros((3, 3))
    f3.particles.types = ["A"]
    f3.particles.typeid = np.zeros(3, np.int64)
    f3.particles.type_shapes = [{}]
    f3.configuration.box = [8.0, 8.0, 8.0, 0.0, 0.0, 0.0]
    g3 = read_frame(write_gsd(tmp_path / "3d.gsd", [f3]))
    rot = DoubleVersor.simple([1.0, 0.0, 0.0], 0.4)
    with pytest.raises(ValueError, match="4D-mode argument"):
        scene_from(g3, rotation=rot)
    with pytest.raises(ValueError, match="4D-mode argument"):
        from gui import view_gsd

        view_gsd(g3.path, rotation=rot)  # raises before any window opens
    assert isinstance(scene_from(g, rotation=rot), Scene4D)  # 4D takes it


def test_gsd_tile_carries_the_dimension_override():
    """GSDTile(four_d=...) exists and reaches read_frame (None = infer):
    the Open... button's own read path, so a forced dimension survives
    the tile -- the attribute the status line's "4D" tag rides on."""
    from gui import GSDTile

    assert GSDTile(lambda g: None)._four_d is None
    assert GSDTile(lambda g: None, four_d=False)._four_d is False
    assert GSDTile(lambda g: None, four_d=True)._four_d is True
    tile = GSDTile(lambda g: None, frame=3, four_d=True)
    assert tile._frame == 3 and tile._four_d is True
