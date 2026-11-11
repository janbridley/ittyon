"""The raster path: Tachyon shading semantics to the byte, camera/light
math, soup wiring and the end-to-end pipeline."""

import numpy as np
import pytest
import rowan
import wgpu

import ittyon
from ittyon.geometry import Facets, SOUP_DTYPE
from conftest import cube_template, prism_template, random_scene

C = np.array([1.0, 0.5, 0.25])  # channels land on x.5 / x.25 values
EYE, W, H = np.array([0.0, 0, 10.0]), 64, 64
# distance-free ortho camera: any eye along +z looking at the origin works
VIEW = ittyon.look_at(EYE, [0, 0, 0], (0, 1, 0))
VFOV = 8.0  # vertical half-extent in world units (frame spans y in [-8, 8])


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
    soup = ittyon.build_soup(
        np.zeros((1, 3)), np.array([[1.0, 0, 0, 0]]), np.zeros(1, int), fac, [color]
    )
    return ittyon.render_rgba(
        soup,
        occ,
        S,
        W,
        H,
        VIEW,
        VFOV,
        light,
        light_scale,
        sky,
        opaque_bg,
        device=device,
    ), soup


def pixel_of(view, vfov, p, w, h):
    """(x, y) pixel of world point p under the ortho camera (view @ p ->
    ndc = (cx / (vfov*w/h), cy / vfov) -> pixels)."""
    c = view[:3, :3] @ np.asarray(p, float) + view[:3, 3]
    ndc = (c[0] / (vfov * w / h), c[1] / vfov)
    return (
        int(round((ndc[0] * 0.5 + 0.5) * (w - 1))),
        int(round(h - 1 - (ndc[1] * 0.5 + 0.5) * (h - 1))),
    )


def expected(lam, a, s, light_scale, sky, color=C):
    """The full_shader/medium_shader formula with Tachyon's trunc(255 c)."""
    lam = lam if lam > ittyon.MINCONTRIB else 0.0
    shade = ittyon.MAT_AMBIENT + ittyon.MAT_DIFFUSE * (
        light_scale * ittyon.DIRECT_LIGHT_I * lam * s + sky * a
    )
    return (np.clip(color * shade, 0, 1) * 255).astype(np.uint8)


LZ = np.array([0.0, 0.0, 1.0])  # N.L = 1 for the +z triangle
CASES = [  # name, light, a, S, light_scale, sky
    ("medium_shader facing", LZ, 1.0, 1.0, 1.0, 0.0),
    ("medium_shader away", -LZ, 1.0, 1.0, 1.0, 0.0),
    ("full_shader open+lit", LZ, 1.0, 1.0, ittyon.AO_LIGHT_SCALE, ittyon.AO_SKY),
    ("full_shader shadowed", LZ, 1.0, 0.0, ittyon.AO_LIGHT_SCALE, ittyon.AO_SKY),
    ("full_shader buried", LZ, 0.0, 0.0, ittyon.AO_LIGHT_SCALE, ittyon.AO_SKY),
    ("full_shader half-occ", LZ, 0.5, 0.25, ittyon.AO_LIGHT_SCALE, ittyon.AO_SKY),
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
    assert dim[2] < ittyon.MINCONTRIB < LZ[2]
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
    """The ortho camera maps the world half-extents to NDC (Viewport.fov =
    vertical half-extent), and the default key light follows the camera
    orientation only -- the same look_at matrix render_rgba gets."""
    for p, ndc in [
        ([0, 0, 0], (0.0, 0.0)),  # the target: frame center
        ([0, VFOV, 0], (0.0, 1.0)),  # +vfov: top edge of the frame
        ([VFOV, 0, 0], (1.0, 0.0)),  # +vfov*w/h (square frame): right edge
        ([0, 0, -7.0], (0.0, 0.0)),  # depth never moves a pixel (ortho)
    ]:
        c = VIEW[:3, :3] @ np.asarray(p, float) + VIEW[:3, 3]
        assert np.allclose((c[0] / (VFOV * W / H), c[1] / VFOV), ndc, atol=1e-9)
    L = ittyon.key_light_dir(VIEW)
    assert L == pytest.approx([-0.1710, 0.1736, 0.9698], abs=5e-5)
    assert np.linalg.norm(L) == pytest.approx(1.0)
    assert L @ (-VIEW[2, :3]) < 0  # toward the camera: a headlight


def test_ortho_framing(device):
    """Rendered pixels sit where the ortho math says: the view spans exactly
    [-vfov, +vfov] vertically and [-vfov*w/h, +vfov*w/h] horizontally, and
    the projection is linear (doubling vfov halves the on-screen size)."""
    fac = cube_template()
    vfov = 4.0
    hw = vfov * W / H  # horizontal half-extent
    pts = np.array(
        [[0, vfov * 0.9, 0], [0, -vfov * 0.9, 0], [hw * 0.9, 0, 0], [-hw * 0.9, 0, 0]]
    )
    soup = ittyon.build_soup(
        pts,
        np.tile(np.array([1.0, 0, 0, 0]), (4, 1)),
        np.zeros(4, int),
        fac,
        [(1.0, 1.0, 1.0)],
    )
    occ, S = np.zeros(4 * fac.T), np.ones(4 * fac.T)
    img = ittyon.render_rgba(soup, occ, S, W, H, VIEW, vfov, LZ, device=device)
    for p in pts:  # a cube centered on each near-edge marker covers it
        x, y = pixel_of(VIEW, vfov, p, W, H)
        assert img[y, x, 3] == 255, (p, x, y)

    def covered(vfov):  # opaque pixels of one cube at the frame center
        soup1 = ittyon.build_soup(
            np.zeros((1, 3)),
            np.array([[1.0, 0, 0, 0]]),
            np.zeros(1, int),
            fac,
            [C],
        )
        return (
            ittyon.render_rgba(
                soup1,
                np.zeros(fac.T),
                np.ones(fac.T),
                W,
                H,
                VIEW,
                vfov,
                LZ,
                device=device,
            )[..., 3]
            == 255
        ).sum()

    assert covered(2.0) == pytest.approx(4 * covered(4.0), rel=0.35)


def test_ortho_image_is_distance_invariant(device):
    """Orthographic rays are parallel (tachyon camera.c
    cam_orthographic_ray: the ray origin moves with the pixel, the
    direction stays the view vector): moving the eye along the view
    direction must not change one rendered byte -- nor may the auto-fit
    depth bracket."""
    fac = cube_template()
    soup = ittyon.build_soup(
        np.zeros((1, 3)), np.array([[1.0, 0, 0, 0]]), np.zeros(1, int), fac, [C]
    )
    occ, S = np.zeros(fac.T), np.ones(fac.T)
    imgs = []
    for dist in (10.0, 40.0):
        view = ittyon.look_at([0.0, 0, dist], [0, 0, 0], (0, 1, 0))
        imgs.append(ittyon.render_rgba(soup, occ, S, W, H, view, 2.0, LZ, device=device))
    assert (imgs[0] == imgs[1]).all()


def test_ortho_depth_ordering(device):
    """Two bodies on the view axis, the NEAR one drawn FIRST: only the depth
    buffer can keep it visible, so this pins the z row's sign and offsets
    (draw order alone would let the far body overwrite it)."""
    fac = cube_template()
    pos = np.array([[0.0, 0, 4.0], [0.0, 0, 0.0]])  # body 0 near, body 1 far
    colors = [(0.9, 0.1, 0.1), (0.1, 0.1, 0.9)]
    soup = ittyon.build_soup(
        pos, np.array([[1.0, 0, 0, 0]] * 2), np.array([0, 1]), fac, colors
    )
    occ = np.zeros(2 * fac.T)
    S = np.ones(2 * fac.T)
    img = ittyon.render_rgba(soup, occ, S, W, H, VIEW, 2.0, LZ, device=device)
    fg = img[..., 3] == 255
    px = img[fg][:, :3].astype(int)
    assert 100 < fg.sum() < W * H  # the (shared) silhouette is in frame
    assert (px[:, 0] > px[:, 2] + 50).all()  # every opaque pixel is the
    # near cube's red; the far blue cube is fully hidden behind it


def test_ortho_image_plane_clips(device):
    """tachyon's ortho rays start on the image plane through the camera
    position and only register hits at t > 0 (camera.c
    cam_orthographic_ray, intersect.c): a body behind the plane is not
    drawn and cannot occlude the one in front of it."""
    fac = cube_template()
    view = ittyon.look_at([0.0, 0, 0], [0, 0, -1], (0, 1, 0))  # plane at z = 0
    pos = np.array([[0.0, 0, -3.0], [0.0, 0, 3.0]])  # in front / behind
    soup = ittyon.build_soup(
        pos,
        np.array([[1.0, 0, 0, 0]] * 2),
        np.array([0, 1]),
        fac,
        [(0.9, 0.1, 0.1), (0.1, 0.1, 0.9)],
    )
    img = ittyon.render_rgba(
        soup,
        np.zeros(2 * fac.T),
        np.ones(2 * fac.T),
        W,
        H,
        view,
        2.0,
        LZ,
        device=device,
    )
    fg = img[..., 3] == 255
    assert 100 < fg.sum() < W * H  # exactly one cube's silhouette
    px = img[fg][:, :3].astype(int)
    assert (px[:, 0] > px[:, 2] + 50).all()  # only red: the behind-plane
    # cube never shows through


def test_build_soup_wiring(rng):
    fac = cube_template()
    pos = np.array([[0.0, 0, 0], [1.5, 0.2, 0.3], [3.0, 0, 0]])
    q = rng.normal(size=(3, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    tid = np.array([0, 1, 0])
    soup = ittyon.build_soup(pos, q, tid, fac, [(0.1, 0.2, 0.3), (0.4, 0.5, 0.6)])
    assert soup.dtype == SOUP_DTYPE and len(soup) == 3 * 3 * len(fac.faces)
    R = rowan.to_matrix(rowan.normalize(q))
    corner = 0
    for b in range(3):  # corners are body-major, then tri
        for t in range(len(fac.faces)):
            for _ in range(3):
                slot = soup["slot"][corner]
                assert slot == b * fac.T + t  # the TRIANGLE slot
                assert soup["facet"][corner] == fac.tri_facet[t]  # ink key
                assert np.allclose(
                    soup["n"][corner], R[b] @ fac.tri_normal[t], atol=1e-6
                )
                assert np.allclose(
                    soup["c"][corner],
                    [(0.1, 0.2, 0.3), (0.4, 0.5, 0.6)][tid[b]],
                    atol=1e-6,
                )
                corner += 1


def test_tri_slot_lookup_end_to_end(device):
    """Injecting occ on ONE body's triangle darkens exactly that body's
    pixels: the soup's triangle slots reach the right AO row through the
    vertex shader (and every triangle of a facet moves together, the
    flat-shaded facet keeping one color)."""
    fac = cube_template()
    pos = np.array([[0.0, 0, 0], [2.2, 0, 0]])
    quat = np.array([[1.0, 0, 0, 0]] * 2)
    soup = ittyon.build_soup(
        pos, quat, np.array([0, 1]), fac, [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)]
    )
    t_z = int(np.where((fac.tri_normal == [0, 0, 1]).all(1))[0][0])  # a +z tri
    S = np.ones(2 * fac.T)
    cb = np.array([0.15, 0.45, 0.85])  # body 1's color
    bright = expected(1.0, 1.0, 1.0, ittyon.AO_LIGHT_SCALE, ittyon.AO_SKY, color=cb)
    buried = expected(1.0, 0.0, 1.0, ittyon.AO_LIGHT_SCALE, ittyon.AO_SKY, color=cb)
    for o, want in [
        (np.zeros(2 * fac.T), bright),
        (np.where(np.arange(2 * fac.T) == fac.T + t_z, 1.0, 0.0), buried),
    ]:
        img = ittyon.render_rgba(
            soup,
            o,
            S,
            W,
            H,
            VIEW,
            VFOV,
            LZ,
            ittyon.AO_LIGHT_SCALE,
            ittyon.AO_SKY,
            device=device,
        )
        x0, y0 = pixel_of(VIEW, VFOV, pos[0] + fac.tri_centroid[t_z], W, H)
        x1, y1 = pixel_of(VIEW, VFOV, pos[1] + fac.tri_centroid[t_z], W, H)
        c0 = np.array([0.85, 0.45, 0.10])
        untouched = expected(1.0, 1.0, 1.0, ittyon.AO_LIGHT_SCALE, ittyon.AO_SKY, color=c0)
        assert img[y0, x0, :3].tolist() == untouched.tolist()  # body 0 keeps
        assert img[y1, x1, :3].tolist() == want.tolist()  # body 1 varies


def test_facet_shades_uniformly_across_its_fan(rng, device):
    """A facet renders ONE flat color even with AO active: with a neighbor
    darkening the scene, every fully-covered pixel of the cube's front face
    is byte-identical to the hand-computed facet value -- the fan's two
    triangles never shade differently (the per-triangle-sampling seam)."""
    fac = cube_template()
    pos = np.array([[0.0, 0, 0], [1.05, 0.15, 0.1]])  # a nearby occluder
    quat = np.tile([1.0, 0, 0, 0], (2, 1))
    L = ittyon.key_light_dir(VIEW)
    occ, S = ittyon.compute(pos, quat, fac, L, device=device)
    k_z = int(np.where((fac.normal == [0, 0, 1]).all(1))[0][0])
    a_front, S_front = 1.0 - occ.reshape(2, fac.T)[0, fac.tri_base[k_z]], S.reshape(2, fac.T)[0, fac.tri_base[k_z]]
    assert 0.0 < a_front < 1.0  # the neighbor really occludes the face
    soup = ittyon.build_soup(
        pos, quat, np.array([0, 1]), fac, [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)]
    )
    img = ittyon.render_rgba(
        soup,
        occ,
        S,
        W,
        H,
        VIEW,
        2.0,
        L,
        light_scale=ittyon.AO_LIGHT_SCALE,
        sky=ittyon.AO_SKY,
        device=device,
    )
    patch = img[26:38, 26:38]  # the front face's interior, away from edges
    assert (patch[..., 3] == 255).all()  # fully covered: body 0's front face
    want = expected(
        L[2], a_front, S_front, ittyon.AO_LIGHT_SCALE, ittyon.AO_SKY,
        color=np.array((0.85, 0.45, 0.10)),
    )
    assert (patch[..., :3] == want).all()  # one flat color, exactly


def test_end_to_end_with_analytic_ao(rng, device):
    """compute -> build_soup -> render_rgba on a small prism pack: AO +
    shadows measurably darken the pack without moving its silhouette."""
    fac = prism_template(5)
    pos, quat, tid = random_scene(rng, 8, fac)
    L = ittyon.key_light_dir(VIEW)
    occ, S = ittyon.compute(pos, quat, fac, L, device=device)
    soup = ittyon.build_soup(pos, quat, tid, fac, [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)])
    kw = dict(
        width=96,
        height=96,
        view=VIEW,
        vfov=4.0,
        light=L,
        light_scale=ittyon.AO_LIGHT_SCALE,
        sky=ittyon.AO_SKY,
    )
    lit = ittyon.render_rgba(soup, occ, S, device=device, **kw)
    flat = ittyon.render_rgba(
        soup, np.zeros_like(occ), np.ones_like(S), device=device, **kw
    )
    fg = lit[..., 3] > 0
    assert 0.02 < fg.mean() < 0.9
    assert (lit[..., 3] == flat[..., 3]).all()  # same silhouette
    d = flat[fg, :3].astype(int) - lit[fg, :3].astype(int)
    assert d.mean() > 2 and d.max() > 15  # AO darkens
    assert (S == 0).any() and (occ > 0.1).any()  # both terms active


def test_sprites_need_their_pixel_scene(device):
    """Sprites without their PixelScene would silently draw nothing (every
    sphere pass gates on it): both entry points must refuse the draw."""
    sph = ittyon.sphere(0.5)
    pos, quat, tid = np.zeros((1, 3)), np.array([[1.0, 0, 0, 0]]), np.zeros(1, int)
    sprites = ittyon.build_sprites(pos, tid, sph, [(1.0, 0.2, 0.1)])
    empty = np.zeros(0, SOUP_DTYPE)
    with pytest.raises(ValueError, match="PixelScene"):
        ittyon.render_rgba(empty, np.zeros(0), np.zeros(0), 8, 8, VIEW, 1.0,
                           LZ, sprites=sprites, device=device)
    r = ittyon.Raster(empty, np.zeros(0), np.zeros(0), sprites=sprites,
                      device=device)
    view = device.create_texture(
        size=(8, 8, 1), format=wgpu.TextureFormat.rgba8unorm,
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
    ).create_view()
    with pytest.raises(ValueError, match="PixelScene"):
        r.draw(view, 8, 8, VIEW, 1.0, LZ)


def test_edges_need_the_template(device):
    """draw(edges=True) on a Raster built without the template must raise,
    not stride the 4-float padding table out of bounds (_E == 0 marks the
    missing template; edges=False renders fine)."""
    fac = cube_template()
    soup = ittyon.build_soup(np.zeros((1, 3)), np.array([[1.0, 0, 0, 0]]),
                             np.zeros(1, int), fac, [(1.0, 0.2, 0.1)])
    n = len(soup) // 3
    r = ittyon.Raster(soup, np.zeros(n), np.ones(n), device=device)
    view = device.create_texture(
        size=(8, 8, 1), format=wgpu.TextureFormat.rgba8unorm,
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT,
    ).create_view()
    with pytest.raises(ValueError, match="edges need the template"):
        r.draw(view, 8, 8, VIEW, 1.0, LZ, edges=True)
    r.draw(view, 8, 8, VIEW, 1.0, LZ, edges=False)  # renders fine
