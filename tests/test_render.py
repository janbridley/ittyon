"""The raster path: Tachyon shading semantics to the byte, camera/light
math, soup wiring and the end-to-end pipeline."""

import numpy as np
import pytest

import ovmini as om
from ovmini.geometry import Facets, SOUP_DTYPE
from conftest import cube_template, look_at, prism_template, random_scene

C = np.array([1.0, 0.5, 0.25])  # channels land on x.5 / x.25 values
EYE, W, H = np.array([0.0, 0, 10.0]), 64, 64
VP = (
    om.perspective_vfov(30.0, 1.0, 0.1, 100.0) @ look_at(EYE, [0, 0, 0], [0, 1, 0])
).astype(np.float32)


def tri_facets():
    """A lone triangle in the z=0 plane is not a closed body: build its
    Facets by hand (normal +z, facing the camera)."""
    tri = np.array([[-6.0, -6, 0], [6.0, -6, 0], [0.0, 6, 0]])
    return Facets(
        tri[None].copy(),
        np.array([3]),
        np.array([[0.0, 0, 1]]),
        np.array([0.0]),
        tri.mean(0)[None],
        tri,
        np.array([[0, 1, 2]]),
        np.array([0]),
        float(np.linalg.norm(tri, axis=1).max()),
    )


def render(
    fac, occ, S, light, light_scale=1.0, sky=0.0, opaque_bg=False, color=C, device=None
):
    soup = om.build_soup(
        np.zeros((1, 3)), np.array([[1.0, 0, 0, 0]]), np.zeros(1, int), fac, [color]
    )
    return om.render_rgba(
        soup, occ, S, W, H, VP, light, light_scale, sky, opaque_bg, device=device
    ), soup


def expected(lam, a, s, light_scale, sky, color=C):
    """The full_shader/medium_shader formula with Tachyon's trunc(255 c)."""
    lam = lam if lam > om.MINCONTRIB else 0.0
    shade = om.MAT_AMBIENT + om.MAT_DIFFUSE * (
        light_scale * om.DIRECT_LIGHT_I * lam * s + sky * a
    )
    return (np.clip(color * shade, 0, 1) * 255).astype(np.uint8)


LZ = np.array([0.0, 0.0, 1.0])  # N.L = 1 for the +z triangle
CASES = [  # name, light, a, S, light_scale, sky
    ("medium_shader facing", LZ, 1.0, 1.0, 1.0, 0.0),
    ("medium_shader away", -LZ, 1.0, 1.0, 1.0, 0.0),
    ("full_shader open+lit", LZ, 1.0, 1.0, om.AO_LIGHT_SCALE, om.AO_SKY),
    ("full_shader shadowed", LZ, 1.0, 0.0, om.AO_LIGHT_SCALE, om.AO_SKY),
    ("full_shader buried", LZ, 0.0, 0.0, om.AO_LIGHT_SCALE, om.AO_SKY),
    ("full_shader half-occ", LZ, 0.5, 0.25, om.AO_LIGHT_SCALE, om.AO_SKY),
]


@pytest.mark.parametrize("name,light,a,S,ls,sky", CASES, ids=[c[0] for c in CASES])
def test_shading_bytes_exact(device, name, light, a, S, ls, sky):
    """Center pixel of a fully covered triangle == the hand-computed
    formula, exact in 8 bit (interior pixels are MSAA-invariant)."""
    img, _ = render(
        tri_facets(),
        np.array([1.0 - a]),
        np.array([S]),
        np.asarray(light, float),
        ls,
        sky,
        device=device,
    )
    lam = np.asarray(light, float)[2]  # the triangle normal is +z
    assert img[32, 32, :3].tolist() == expected(lam, a, S, ls, sky).tolist()
    assert img[32, 32, 3] == 255


def test_mincontrib_gate(device):
    """0 < N.L < tachyon's MINCONTRIB contributes nothing (shade.c gate)."""
    dim = np.array([1.0, 0.0, 0.001])
    dim /= np.linalg.norm(dim)
    assert dim[2] < om.MINCONTRIB < LZ[2]
    gated, _ = render(
        tri_facets(), np.array([0.0]), np.array([1.0]), dim, device=device
    )
    away, _ = render(
        tri_facets(),
        np.array([0.0]),
        np.array([1.0]),
        np.array([0.0, 0.0, -1.0]),
        device=device,
    )
    assert (gated == away).all()


def test_backgrounds_and_msaa_coverage_alpha(device):
    fac = tri_facets()
    occ, S = np.array([0.0]), np.array([1.0])
    img, _ = render(fac, occ, S, LZ, device=device)
    assert img[2, 2, 3] == 0  # transparent background
    opaque, _ = render(fac, occ, S, LZ, opaque_bg=True, device=device)
    assert opaque[2, 2].tolist() == [255, 255, 255, 255]
    small = np.array([[-5.0, -2, 0], [-1.0, -2, 0], [-3.0, 4.5, 0]])
    fac2 = Facets(
        small[None].copy(),
        np.array([3]),
        np.array([[0.0, 0, 1]]),
        np.array([0.0]),
        small.mean(0)[None],
        small,
        np.array([[0, 1, 2]]),
        np.array([0]),
        6.0,
    )
    edge, _ = render(fac2, occ, S, LZ, device=device)
    # coverage alphas are k/4: exactly {0, 64, 128, 191, 255}
    assert set(np.unique(edge[..., 3]).tolist()) <= {0, 64, 128, 191, 255}
    assert 0 < (edge[..., 3] > 0).mean() < 1.0


def test_camera_and_key_light():
    """OVITO's vertical-fov projection and the default key-light direction."""
    vp = VP.astype(np.float64)
    for p, ndc in [
        ([0, 0, 0], (0.0, 0.0)),  # target at center
        ([0, np.tan(np.deg2rad(15)) * 10, 0], (0.0, 1.0)),
    ]:
        q = vp @ np.array([*p, 1.0])
        assert np.allclose(q[:2] / q[3], ndc, atol=1e-3)
    L = om.key_light_dir(EYE, [0, 0, 0], (0, 1, 0))
    assert L == pytest.approx([-0.1710, 0.1736, 0.9698], abs=5e-5)
    assert np.linalg.norm(L) == pytest.approx(1.0)
    assert L @ (EYE - np.zeros(3)) > 0  # toward the camera: a headlight


def test_ortho_camera_semantics():
    """ortho_vfov is OVITO's orthogonal Viewport.fov: vfov is the vertical
    HALF-extent in world units (visible height 2*vfov), the horizontal
    half-extent is vfov*aspect, z maps -near -> 0 and -far -> 1, and w is 1:
    screen position does not depend on distance."""
    vfov, aspect = 2.0, 2.0  # half-extents: 2 vertical, 4 horizontal
    vp = om.ortho_vfov(vfov, aspect, 0.1, 100.0).astype(np.float64)
    for dist in (1.0, 10.0, 70.0):  # same screen position at any depth
        q = vp @ np.array([0.0, vfov, -dist, 1.0])
        assert np.allclose(q[:3], [0.0, 1.0, (dist - 0.1) / 99.9], atol=1e-6)
        assert q[3] == 1.0  # no perspective divide: w stays 1
    q = vp @ np.array([vfov * aspect, 0.0, -5.0, 1.0])
    assert np.allclose(q[:2], [1.0, 0.0], atol=1e-6)
    assert (vp @ np.array([0, 0, -0.1, 1.0]))[2] == pytest.approx(0.0, abs=1e-7)
    assert (vp @ np.array([0, 0, -100.0, 1.0]))[2] == pytest.approx(1.0, abs=1e-7)
    # linear: doubling the half-extent halves the on-screen size
    vp2 = om.ortho_vfov(2 * vfov, aspect, 0.1, 100.0).astype(np.float64)
    p = np.array([0.0, 3.0, -10.0, 1.0])
    assert (vp2 @ p)[1] == pytest.approx((vp @ p)[1] / 2, abs=1e-6)


def test_ortho_image_is_distance_invariant(device):
    """Orthographic rays are parallel (tachyon cam_orthographic_ray): moving
    the eye along the view direction must not change one rendered byte."""
    fac = cube_template()
    soup = om.build_soup(
        np.zeros((1, 3)), np.array([[1.0, 0, 0, 0]]), np.zeros(1, int), fac, [C]
    )
    occ, S = np.zeros(fac.K), np.ones(fac.K)
    imgs = []
    for dist in (10.0, 40.0):
        vp = om.ortho_vfov(2.0, 1.0, 0.1, 100.0) @ look_at(
            [0.0, 0, dist], [0, 0, 0], [0, 1, 0]
        )
        imgs.append(om.render_rgba(soup, occ, S, W, H, vp, LZ, device=device))
    assert (imgs[0] == imgs[1]).all()


def test_ortho_depth_ordering(device):
    """Two bodies on the view axis, the NEAR one drawn FIRST: only the depth
    buffer can keep it visible, so this pins the z row's sign and offsets
    (draw order alone would let the far body overwrite it)."""
    fac = cube_template()
    pos = np.array([[0.0, 0, 4.0], [0.0, 0, 0.0]])  # body 0 near, body 1 far
    colors = [(0.9, 0.1, 0.1), (0.1, 0.1, 0.9)]
    soup = om.build_soup(
        pos, np.array([[1.0, 0, 0, 0]] * 2), np.array([0, 1]), fac, colors
    )
    occ = np.zeros(2 * fac.K)
    S = np.ones(2 * fac.K)
    vp = om.ortho_vfov(2.0, 1.0, 0.1, 100.0) @ look_at(
        [0.0, 0, 10.0], [0, 0, 0], [0, 1, 0]
    )
    img = om.render_rgba(soup, occ, S, W, H, vp, LZ, device=device)
    fg = img[..., 3] == 255
    px = img[fg][:, :3].astype(int)
    assert 100 < fg.sum() < W * H  # the (shared) silhouette is in frame
    assert (px[:, 0] > px[:, 2] + 50).all()  # every opaque pixel is the
    # near cube's red; the far blue cube is fully hidden behind it


def test_build_soup_wiring(rng):
    fac = cube_template()
    pos = np.array([[0.0, 0, 0], [1.5, 0.2, 0.3], [3.0, 0, 0]])
    q = rng.normal(size=(3, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    tid = np.array([0, 1, 0])
    soup = om.build_soup(pos, q, tid, fac, [(0.1, 0.2, 0.3), (0.4, 0.5, 0.6)])
    assert soup.dtype == SOUP_DTYPE and len(soup) == 3 * 3 * len(fac.faces)
    R = om.quat_to_matrix(q)
    corner = 0
    for b in range(3):  # corners are body-major, then tri
        for t in range(len(fac.faces)):
            for _ in range(3):
                slot = soup["fslot"][corner]
                assert slot == b * fac.K + fac.tri_facet[t]
                assert np.allclose(
                    soup["n"][corner], R[b] @ fac.normal[fac.tri_facet[t]], atol=1e-6
                )
                assert np.allclose(
                    soup["c"][corner],
                    [(0.1, 0.2, 0.3), (0.4, 0.5, 0.6)][tid[b]],
                    atol=1e-6,
                )
                corner += 1


def pixel_of(vp, p, w, h):
    q = vp @ np.array([*p, 1.0])
    ndc = q[:2] / q[3]
    return (
        int(round((ndc[0] * 0.5 + 0.5) * (w - 1))),
        int(round(h - 1 - (ndc[1] * 0.5 + 0.5) * (h - 1))),
    )


def test_facet_slot_lookup_end_to_end(device):
    """Injecting occ on ONE body's facet darkens exactly that body's pixels:
    the soup's facet slots reach the right AO row through the vertex shader."""
    fac = cube_template()
    pos = np.array([[0.0, 0, 0], [2.2, 0, 0]])
    quat = np.array([[1.0, 0, 0, 0]] * 2)
    soup = om.build_soup(
        pos, quat, np.array([0, 1]), fac, [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)]
    )
    k_z = int(np.where((fac.normal == [0, 0, 1]).all(1))[0][0])
    S = np.ones(2 * fac.K)
    cb = np.array([0.15, 0.45, 0.85])  # body 1's color
    bright = expected(1.0, 1.0, 1.0, om.AO_LIGHT_SCALE, om.AO_SKY, color=cb)
    buried = expected(1.0, 0.0, 1.0, om.AO_LIGHT_SCALE, om.AO_SKY, color=cb)
    for o, want in [
        (np.zeros(2 * fac.K), bright),
        (np.where(np.arange(2 * fac.K) == fac.K + k_z, 1.0, 0.0), buried),
    ]:
        img = om.render_rgba(
            soup, o, S, W, H, VP, LZ, om.AO_LIGHT_SCALE, om.AO_SKY, device=device
        )
        x0, y0 = pixel_of(VP, pos[0] + fac.centroid[k_z], W, H)
        x1, y1 = pixel_of(VP, pos[1] + fac.centroid[k_z], W, H)
        c0 = np.array([0.85, 0.45, 0.10])
        untouched = expected(1.0, 1.0, 1.0, om.AO_LIGHT_SCALE, om.AO_SKY, color=c0)
        assert img[y0, x0, :3].tolist() == untouched.tolist()  # body 0 keeps
        assert img[y1, x1, :3].tolist() == want.tolist()  # body 1 varies


def test_end_to_end_with_analytic_ao(rng, device):
    """compute -> build_soup -> render_rgba on a small prism pack: AO +
    shadows measurably darken the pack without moving its silhouette."""
    fac = prism_template(5)
    pos, quat, tid = random_scene(rng, 8, fac)
    L = om.key_light_dir(EYE * 3, [0, 0, 0], (0, 1, 0))
    L = L / np.linalg.norm(L)
    occ, S = om.compute(pos, quat, fac, L, device=device)
    soup = om.build_soup(pos, quat, tid, fac, [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)])
    vp2 = (
        om.perspective_vfov(40.0, 1.0, 0.1, 100.0)
        @ look_at(EYE * 3, [0, 0, 0], (0, 1, 0))
    ).astype(np.float32)
    kw = dict(
        width=96,
        height=96,
        view_proj=vp2,
        light=L,
        light_scale=om.AO_LIGHT_SCALE,
        sky=om.AO_SKY,
    )
    lit = om.render_rgba(soup, occ, S, device=device, **kw)
    flat = om.render_rgba(
        soup, np.zeros_like(occ), np.ones_like(S), device=device, **kw
    )
    fg = lit[..., 3] > 0
    assert 0.02 < fg.mean() < 0.9
    assert (lit[..., 3] == flat[..., 3]).all()  # same silhouette
    d = flat[fg, :3].astype(int) - lit[fg, :3].astype(int)
    assert d.mean() > 2 and d.max() > 15  # AO darkens
    assert (S == 0).any() and (occ > 0.1).any()  # both terms active
