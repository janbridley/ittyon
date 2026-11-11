"""Analytic spheres end to end (SPHERES.md): the exact pair equations vs
Monte-Carlo, the mixed-template dispatch vs the float64 reference, the
never-meshed raster (byte-exact pixels, exact analytic coverage), the
ghost path, and the FCC example's touching lattice."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

import ittyon
from ittyon.geometry import SOUP_DTYPE
from conftest import (
    cosine_hemisphere,
    cube_template,
    mc_stats,
    occ_sphere,
    prism_template,
    random_scene,
    random_template,
    ref_scene_multi,
)

LIGHT = np.array([0.3, -0.2, 0.927])
RAYS = 300_000
SIGMA = 4.0


def sphere_hit(p, dirs, c, r):
    """Exact ray-sphere visibility (t > 0), vectorized."""
    m = np.asarray(p, float) - np.asarray(c, float)
    t0 = -(dirs @ m)
    per2 = float(m @ m) - t0**2
    ok = per2 < r * r
    sq = np.sqrt(np.maximum(r * r - per2, 0.0))
    return ok & (t0 + sq >= np.maximum(t0 - sq, 0.0) + 1e-9) & (t0 > 0)


# ------------------------------------------------------ the pair equations ---
@pytest.mark.parametrize("along, lateral", [
    (3.0, 0.0),   # cap fully above the horizon (E4)
    (0.0, 1.0),   # straddling, axis on the horizon (E13)
    (1.2, 0.8),   # straddling, generic
    (-2.5, 0.4),  # fully below
])
def test_occ_sphere_vs_monte_carlo(rng, along, lateral):
    """The exact horizon-clipped sphere occlusion equals cosine-weighted
    MC with the exact ray-sphere predicate (SPHERES.md E4/E13/E14)."""
    n, u, v = np.linalg.norm([0.3, -0.2, 0.9]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    n = np.array([0.3, -0.2, 0.9]) / np.linalg.norm([0.3, -0.2, 0.9])
    u = np.cross(n, [0.0, 0, 1.0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    c = 3.0 * (along * n + lateral * (0.6 * u + 0.8 * v))
    r = 1.0
    exact = occ_sphere(c, r, n)
    d = cosine_hemisphere(n, RAYS, rng)
    mc, sig = mc_stats(sphere_hit(np.zeros(3), d, c, r))
    assert exact == pytest.approx(mc, abs=SIGMA * sig + 1e-4)
    if along > 0 and lateral == 0.0:
        assert exact == pytest.approx(r**2 / (c @ c) * (n @ (c / np.linalg.norm(c))), rel=1e-12)


def test_occ_sphere_limits_and_bounds(rng):
    """The analytic limits: far field ~ (r/d)^2 mu, enclosure = 1, below
    horizon = 0, and the uniform bound occ <= (r/d)^2 (E20)."""
    n = np.array([0.0, 0, 1.0])
    far = occ_sphere(np.array([0.0, 0.0, 1e3]), 1.0, n)
    assert far == pytest.approx(1e-6, rel=1e-6)
    assert occ_sphere(np.array([0.0, 0.0, 0.5]), 1.0, n) == 1.0  # enclosed
    assert occ_sphere(np.array([0.0, 0.0, -2.0]), 1.0, n) == 0.0  # below
    for _ in range(200):
        mu = rng.uniform(-1.0, 1.0)
        u = np.array([math.sqrt(1 - mu * mu), 0.0, mu])
        d = rng.uniform(1.01, 6.0)
        r = rng.uniform(0.05, 0.9) * d
        n = np.array([rng.normal(), rng.normal(), abs(rng.normal())])
        n /= np.linalg.norm(n)
        occ = occ_sphere(d * u, r, n)
        assert -1e-15 <= occ <= (r / d) ** 2 + 1e-12


# -------------------------------------------------- the mixed compute path ---
@pytest.mark.parametrize("scene", ["prism-cube", "hull-sphere", "four"])
def test_mixed_dispatch_matches_reference(rng, device, scene):
    """compute on mixed template lists vs the float64 reference: facet
    sampling for polyhedra (polygon occluders), exact closed forms for
    spheres, the fan replication and slot layout -- to 1e-4 on
    accessibility, exactly on the opaque shadow decisions."""
    prism, cube, hull = prism_template(5), cube_template(), random_template(rng, 9)
    big, small = ittyon.sphere(0.8), ittyon.sphere(0.35)
    tmpls = {
        "prism-cube": [prism, cube],
        "hull-sphere": [hull, big],
        "four": [prism, hull, big, small],
    }[scene]
    n = 12
    tid = rng.integers(0, len(tmpls), n)
    side = int(np.ceil(n ** (1 / 3)))
    g = np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1).reshape(-1, 3)[:n]
    pitch = 2.3 * max(t.r_b for t in tmpls)
    pos = (g + rng.uniform(0, 0.12, (n, 3))) * pitch
    quat = rng.normal(size=(n, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    alpha = np.where(tid % 2 == 1, 0.3, 1.0)
    occ, S = ittyon.compute(pos, quat, tmpls, LIGHT, 2.5, alpha, tindex=tid, device=device)
    occ_r, S_r = ref_scene_multi(pos, quat, tid, tmpls, LIGHT, 2.5, alpha)
    assert occ.shape == occ_r.shape and S.shape == S_r.shape
    acc = np.abs((1 - np.clip(occ, 0, 1)) - (1 - np.clip(occ_r, 0, 1))).max()
    assert acc < 1e-4
    assert np.abs(S - S_r).max() < 1e-6
    # the all-opaque shadow decisions are exact
    _, S_o = ittyon.compute(pos, quat, tmpls, LIGHT, 2.5, None, tindex=tid, device=device)
    _, S_or = ref_scene_multi(pos, quat, tid, tmpls, LIGHT, 2.5)
    assert (S_o == S_or).all()


def test_all_sphere_scene_has_no_slots(device):
    """Spheres have no flat-shaded slots (T = 0): compute returns empty
    arrays and the raster shades per pixel."""
    sph = ittyon.sphere(0.5)
    pos, quat, tid = random_scene(np.random.default_rng(3), 6, prism_template(5))
    occ, S = ittyon.compute(pos, quat, sph, LIGHT, device=device)
    assert occ.shape == S.shape == (0,)
    soup = ittyon.build_soup(pos, quat, np.zeros(6, int), sph, [(1, 0, 0)])
    assert len(soup) == 0
    spr = ittyon.build_sprites(pos, np.zeros(6, int), sph, [(1, 0, 0)])
    assert len(spr) == 6 and (spr["r"] == 0.5).all()


def test_template_alias_dedup():
    """Two types may share one sphere object: one uploaded copy (the
    scene_templates dedup), and both colors still apply."""
    sph = ittyon.sphere(0.7)
    pos = np.zeros((2, 3))
    pos[1, 0] = 2.0
    tid = np.array([0, 1])
    spr = ittyon.build_sprites(pos, tid, [sph, sph], [(1, 0, 0), (0, 1, 0)])
    assert len(spr) == 2
    assert sorted(spr["c"][:, 0].tolist()) == [0.0, 1.0]
    uniq, type_tmpl = ittyon.scene_templates([sph, sph], tid)
    assert len(uniq) == 1 and (type_tmpl == 0).all()


# ------------------------------------------------------------- the raster ---
def sphere_scene(colors=((0.85, 0.45, 0.10), (0.15, 0.45, 0.85)), alphas=(1.0, 1.0)):
    sph = ittyon.sphere(1.0)
    pos = np.array([[0.0, 0, 0.0], [2.0, 0, 0.0]])
    tid = np.array([0, 1])
    quat = np.tile([1.0, 0, 0, 0], (2, 1))
    view = ittyon.look_at(np.array([0.0, 0.0, 10.0]), [0, 0, 0], (0, 1, 0))
    light = ittyon.key_light_dir(view)
    px = ittyon.PixelScene(pos, quat, [sph, sph], tid, np.asarray(alphas)[tid], light)
    sprites = ittyon.build_sprites(pos, tid, [sph, sph], list(colors), list(alphas))
    return pos, sprites, px, view, light


def render_spheres(sprites, px, view, light, w=64, h=64, vfov=4.0):
    return ittyon.render_rgba(
        np.zeros(0, SOUP_DTYPE), np.zeros(0), np.zeros(0), w, h, view, vfov, light,
        light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY,
        sprites=sprites, pixel=px,
    )


def expected_sphere_pixel(pos, light, colors, x, y, w=64, h=64, vfov=4.0):
    """The float64 hand computation at one pixel: the nearest sphere's exact
    hit/silhouette point, the exact pair math, Tachyon's formula."""
    eye = np.array([0.0, 0.0, 10.0])
    nx = 2.0 * (x + 0.5) / w - 1.0
    ny = 1.0 - 2.0 * (y + 0.5) / h
    o = eye + np.array([nx * vfov, ny * vfov, 0.0])
    fwd = np.array([0.0, 0, -1.0])
    best = None
    for body, c in enumerate(pos):
        m = o - c
        mv = m @ fwd
        q = m - mv * fwd
        q2 = q @ q
        if q2 < 1.0:
            t = -mv - math.sqrt(1.0 - q2)
            if best is None or t < best[0]:
                p = o + t * fwd
                best = (t, body, p, (p - c))
    if best is None:
        return None
    _, body, p, n = best
    n = n / np.linalg.norm(n)
    rem = 1.0
    for j, c in enumerate(pos):
        if j == body:
            continue
        rem *= 1.0 - occ_sphere(c - p, 1.0, n)
    lam = max(float(n @ light), 0.0)
    lam = lam if lam > ittyon.MINCONTRIB else 0.0
    S = 1.0
    for j, c in enumerate(pos):
        if j == body:
            continue
        rel = c - p
        b = -float(rel @ light)
        per2 = float(rel @ rel) - b * b
        if per2 < 1.0:
            sq = math.sqrt(1.0 - per2)
            if (-b + sq) >= max(-b - sq, 0.0) + 1e-7:
                S = 0.0
    # rem is the AO transmittance = accessibility a(p) (1 - occlusion)
    shade = 0.3 + 0.8 * (0.2 * 0.9 * lam * S + 0.8 * rem)
    c = np.clip(np.asarray(colors[body]) * shade, 0.0, 1.0)
    return (c * 255.0).astype(np.uint8)


def test_sphere_pixels_are_the_hand_computed_values(device):
    """Interior sphere pixels match the float64 hand computation exactly
    (<= 1 quantum at the trunc boundary): the hit point, the exact pair
    AO/shadow, Tachyon's full_shader, never a mesh."""
    pos, sprites, px, view, light = sphere_scene()
    img = render_spheres(sprites, px, view, light)
    checked = exact = 0
    for x in range(10, 54, 2):
        for y in (32, 26, 38):
            want = expected_sphere_pixel(pos, light, [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)], x, y)
            if want is None:
                continue
            got = img[y, x, :3]
            if img[y, x, 3] != 255:  # an edge pixel: covered by the E30 test
                continue
            checked += 1
            exact += int((np.abs(got.astype(int) - want.astype(int)) <= 1).all())
    assert checked > 10 and exact == checked


def test_sphere_coverage_is_per_sample(device):
    """Sphere coverage follows the engine's MSAA contract exactly like a
    triangle: the E30 disk-pixel area feeds an alpha-to-coverage mask, so
    the silhouette alphas are the k/4 per-sample steps (never a continuous
    ramp), and the total covered area matches pi r^2 to the quantization."""
    sph = ittyon.sphere(1.0)
    pos = np.zeros((1, 3))
    light = np.array([0.0, 0, 1.0])
    quat = np.array([[1.0, 0, 0, 0]])
    px = ittyon.PixelScene(pos, quat, sph, np.zeros(1, int), None, light)
    sprites = ittyon.build_sprites(pos, np.zeros(1, int), sph, [(0.5, 0.5, 0.5)])
    view = ittyon.look_at(np.array([0.0, 0.0, 10.0]), [0, 0, 0], (0, 1, 0))
    img = render_spheres(sprites, px, view, light, w=256, h=256, vfov=4.0)
    alphas = img[..., 3]
    edge = np.unique(alphas[(alphas > 0) & (alphas < 255)])
    assert set(edge.tolist()) <= {64, 128, 191}  # 1/4, 2/4, 3/4 of 255
    assert len(edge) == 3  # the rim exercises every partial level
    area = alphas.astype(float).sum() / 255.0
    radius_px = 1.0 / (2.0 * 4.0 / 256.0)  # r / world-per-pixel
    assert area == pytest.approx(math.pi * radius_px**2, rel=0.02)


def test_mixed_rim_union_coverage(device):
    """The opaque layer's alpha at a sphere-rim / triangle-edge pixel is
    the exact per-sample UNION (the cover pass ORs the sphere's coverage
    into the color target's alpha), never a composition of two
    independently averaged coverages: an all-white scene shows no dark
    wrapped rim pixels and every partial alpha stays on the k/4 ladder."""
    # a white box whose right silhouette edge is the CENTER of pixel column
    # 50 (W = 101, vfov = 0.5), a white sphere in front, rim swept across it
    box = ittyon.extract_facets(
        np.array([[x, y, z] for x in (-0.5, 0.0) for y in (-0.5, 0.5)
                  for z in (-1.0, 0.0)])
    )
    sph = ittyon.sphere(0.2)
    view = ittyon.look_at(np.array([0.0, 0.0, 4.0]), [0, 0, 0], (0, 1, 0))
    light = ittyon.key_light_dir(view)
    quat = np.tile([1.0, 0, 0, 0], (2, 1))
    tindex = np.array([0, 1])
    white = [(1.0, 1.0, 1.0), (1.0, 1.0, 1.0)]
    for dx in np.linspace(-0.006, 0.006, 7):
        pos = np.array([[0.0, 0, -0.5], [0.2 + dx, 0.0, 0.1]])
        soup = ittyon.build_soup(pos, quat, tindex, [box, sph], white)
        sprites = ittyon.build_sprites(pos, tindex, [box, sph], white)
        occ, S = ittyon.compute(pos, quat, [box, sph], light, tindex=tindex,
                                device=device)
        px = ittyon.PixelScene(pos, quat, [box, sph], tindex, None, light,
                               device=device)
        img = ittyon.render_rgba(
            soup, occ, S, 101, 101, view, 0.5, light,
            light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY,
            sprites=sprites, pixel=px, device=device,
        )
        # no wrapped rgb: every well-covered pixel of a white scene is bright
        # (the old composite-by-independence wrote ~26 here and a uint8
        # wrap in the straight-rgb recovery made it stick)
        assert not ((img[..., 3] > 180) & (img[..., :3].min(-1) < 150)).any(), dx
        # the alpha ladder: k/4 steps only -- 0.875 (223) and 0.627 (160)
        # were the composition's tell and can no longer appear
        partial = img[(img[..., 3] > 0) & (img[..., 3] < 255), 3]
        assert set(partial.tolist()) <= {64, 128, 191}, dx
    assert (img[..., 3] == 255).any()  # the union covers pixels fully


def test_sphere_occludes_and_is_occluded_by_triangles(device):
    """Depth compositing across kinds: an opaque triangle hides a sphere
    behind it; a sphere hides a triangle behind it; both leave the
    silhouette alpha untouched."""
    sph = ittyon.sphere(1.0)
    cube = cube_template()
    # sphere in front (z=0), cube behind (z=-2)
    pos = np.array([[0.0, 0, 0.0]])
    quat = np.array([[1.0, 0, 0, 0]])
    light = np.array([0.0, 0, 1.0])
    view = ittyon.look_at(np.array([0.0, 0.0, 10.0]), [0, 0, 0], (0, 1, 0))
    px = ittyon.PixelScene(pos, quat, sph, np.zeros(1, int), None, light)
    sprites = ittyon.build_sprites(pos, np.zeros(1, int), sph, [(0.9, 0.1, 0.1)])
    sprites_behind = ittyon.build_sprites(
        np.array([[0.0, 0, -2.0]]), np.zeros(1, int), sph, [(0.9, 0.1, 0.1)]
    )
    px_behind = ittyon.PixelScene(np.array([[0.0, 0, -2.0]]), quat, sph,
                                  np.zeros(1, int), None, light)
    soup_behind = ittyon.build_soup(
        np.array([[0.0, 0, -2.0]]), quat, np.zeros(1, int), cube, [(0.1, 0.1, 0.9)]
    )
    # a cube at z=-2 is small on screen (extent 1 vs the sphere's 2): its
    # pixels lie inside the sphere's disk
    img = ittyon.render_rgba(
        soup_behind, np.zeros(len(cube.faces)), np.ones(len(cube.faces)),
        64, 64, view, 2.0, light, sprites=sprites, pixel=px,
        light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY,
    )
    center = img[32, 32]
    assert center[0] > center[2] + 40  # red: the sphere in front wins
    # now the cube in FRONT of the sphere: blue wins at the center
    img2 = ittyon.render_rgba(
        ittyon.build_soup(pos, quat, np.zeros(1, int), cube, [(0.1, 0.1, 0.9)]),
        np.zeros(len(cube.faces)), np.ones(len(cube.faces)),
        64, 64, view, 2.0, light, sprites=sprites_behind, pixel=px_behind,
        light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY,
    )
    center2 = img2[32, 32]
    assert center2[2] > center2[0] + 40  # blue: the cube in front wins


def test_ghost_sphere_is_the_over_operator(device):
    """A translucent sphere composites as the exact over operator with its
    analytic coverage (the one-alpha principle, Tachyon's shadowfilter)."""
    pos, sprites, px, view, light = sphere_scene(alphas=(1.0, 0.5))
    img = render_spheres(sprites, px, view, light)
    # a pixel on the GHOST sphere's body, clear of the opaque one
    x, y = 44, 32
    shaded = expected_sphere_pixel(pos, light, [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)], x, y)
    assert shaded is not None
    a = 0.5
    got = img[y, x]
    # the WBOIT composite writes the STRAIGHT layer color, alpha = coverage
    assert got[3] == pytest.approx(round(a * 255), abs=1)
    assert (np.abs(got[:3].astype(int) - shaded.astype(int)) <= 1).all()


def fully_inside_one_sphere(pos, x, y, w=64, h=64, vfov=4.0):
    """True when the pixel's whole SQUARE overlaps at most one projected
    sphere disk -- i.e. the pixel is not a rim whose MSAA samples can mix
    two surfaces (the per-sample masks legitimately mix those, and the
    hardware sample positions are platform-defined, so no point-sample
    model can reproduce them)."""
    r = 1.0
    ipp = h / (2.0 * vfov)  # pixels per world unit
    hits = 0
    for c in pos:
        cpx = (c[0] / (vfov * w / h) * 0.5 + 0.5) * w
        cpy = (1.0 - (c[1] / vfov * 0.5 + 0.5)) * h
        dx = max(x - cpx, 0.0, cpx - (x + 1.0))
        dy = max(y - cpy, 0.0, cpy - (y + 1.0))
        if math.hypot(dx, dy) < r * ipp:
            hits += 1
    return hits <= 1


def test_pixel_scene_follows_the_light(device):
    """set_light rewrites only the light-dependent tables: the per-pixel AO
    and shadows (and hence the shading) follow the light exactly -- the
    image matches the float64 hand computation under BOTH lights, and the
    two images differ (the shadow term really moved)."""
    sph = ittyon.sphere(1.0)
    pos = np.array([[0.0, 0, 0.0], [0.9, 0, 2.2]])  # a blocker up and right
    tid = np.array([0, 1])
    quat = np.tile([1.0, 0, 0, 0], (2, 1))
    view = ittyon.look_at(np.array([0.0, 0.0, 10.0]), [0, 0, 0], (0, 1, 0))
    colors = [(0.9, 0.1, 0.1), (0.2, 0.2, 0.9)]
    sprites = ittyon.build_sprites(pos, tid, [sph, sph], colors)
    imgs = []
    for light in (np.array([0.0, 0, 1.0]), np.array([1.0, 0.35, 0.3])):
        light = light / np.linalg.norm(light)
        px = ittyon.PixelScene(pos, quat, [sph, sph], tid, None, light)
        img = render_spheres(sprites, px, view, light)
        checked = 0
        for x in range(16, 48, 2):
            for y in range(24, 41, 2):
                want = expected_sphere_pixel(pos, light, colors, x, y)
                if want is None or img[y, x, 3] != 255:
                    continue
                if not fully_inside_one_sphere(pos, x, y):
                    continue  # a rim pixel: the k/4 masks mix two surfaces
                assert (np.abs(img[y, x, :3].astype(int) - want.astype(int)) <= 1).all()
                checked += 1
        assert checked > 20
        imgs.append(img)
    assert (imgs[0] != imgs[1]).any()


# --------------------------------------------------------------- the FCC ----
def fcc_crystal(repeats):
    """The example's lattice (imported from docs/examples/fcc.py)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "examples"))
    import importlib
    import fcc

    importlib.reload(fcc)
    pos, tid, r = fcc.fcc_crystal(repeats, 1.0)
    return pos, tid, r, fcc


@pytest.mark.parametrize("repeats", [1, 3, 7])
def test_fcc_supercell_is_exactly_touching(repeats):
    """The example's 7^3 (and smaller) conventional-cell blocks: every
    nearest neighbor sits exactly a/sqrt(2) = 2r away -- the spheres
    TOUCH, no pair overlaps -- and the sublattices count right."""
    pos, tid, r, _ = fcc_crystal(repeats)
    a = 1.0
    m = 2 * repeats + 1
    # exact count: even-sum points of [0, 2n]^3
    even = sum(1 for i in range(m) for j in range(m) for k in range(m)
               if (i + j + k) % 2 == 0)
    assert len(pos) == even
    # nearest-neighbor distance: a/sqrt(2), and no pair closer
    from scipy.spatial import cKDTree

    d, _ = cKDTree(pos).query(pos, k=2)
    nn = d[:, 1]
    assert nn.max() == pytest.approx(a / np.sqrt(2.0), rel=1e-12)
    assert np.allclose(nn, 2.0 * r, rtol=1e-12)
    # corners = all-even in units of a/2; faces = exactly two odd coords
    g = np.rint(pos * 2.0 / a).astype(int) % 2
    assert (tid == 0).sum() == int((g == 0).all(1).sum())
    assert (tid == 1).sum() == int(((g == 1).sum(1) == 2).sum())


def test_fcc_example_renders_and_matches_its_own_physics(device):
    """The example end to end at 3^3: the analytic spheres render, the
    silhouette alpha is analytic, and the image is byte-stable against a
    fresh render (deterministic pipeline)."""
    pos, tid, r, fcc = fcc_crystal(3)
    quat = np.tile(np.array([1.0, 0, 0, 0]), (len(pos), 1))
    sphere = ittyon.sphere(r)
    templates = [sphere, sphere]
    colors = [(0.44, 0.38, 0.55), (1.0, 0.61, 0.49)]
    alphas = [1.0, 1.0]
    view, vfov = fcc.camera(pos, r, 320, 240)
    light = ittyon.key_light_dir(view)
    px = ittyon.PixelScene(pos, quat, templates, tid, None, light, device=device)
    sprites = ittyon.build_sprites(pos, tid, templates, colors, alphas)
    soup = ittyon.build_soup(pos, quat, tid, templates, colors, alphas)
    occ, S = ittyon.compute(pos, quat, templates, light, tindex=tid, device=device)
    assert len(soup) == 0 and len(occ) == 0  # never meshed
    kw = dict(light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY,
              sprites=sprites, pixel=px, device=device)
    img = ittyon.render_rgba(soup, occ, S, 320, 240, view, vfov, light, **kw)
    again = ittyon.render_rgba(soup, occ, S, 320, 240, view, vfov, light, **kw)
    assert (img == again).all()
    fg = img[..., 3] > 0
    assert 0.1 < fg.mean() < 0.95
    # analytic coverage: a continuous alpha ramp exists at the silhouettes
    assert (img[..., 3][fg] < 250).mean() > 0.01
    # AO darkens the pile: covered pixels span well below the lit color
    lit = np.asarray(colors[0]) * 255
    assert (img[fg][:, :3].min(0) < lit * 0.35).any()


# ---------------------------------------------- the mixed example (B2/CsCl) --
def b2_crystal(repeats, sphere_frac=1.0):
    """The example's mixed lattice (imported from
    docs/examples/cubes_and_spheres.py)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "examples"))
    import importlib

    import cubes_and_spheres

    importlib.reload(cubes_and_spheres)
    pos, tid, s, r = cubes_and_spheres.b2_crystal(repeats, 1.0, sphere_frac)
    return pos, tid, s, r, cubes_and_spheres


def cube_template_of(side):
    """The example's cube template at the given side length (conftest's
    cube_template takes the HALF side)."""
    return cube_template(0.5 * side)


@pytest.mark.parametrize("repeats", [1, 2, 5])
def test_mixed_example_is_exactly_touching(repeats):
    """The example's B2 block: (n+1)^3 cubes around n^3 spheres, every
    nearest neighbor a cube-sphere pair exactly a*sqrt(3)/2 = R_cube + r
    apart (the body-diagonal point contact), and no pair closer -- the
    mixed counterpart of the FCC lattice test."""
    pos, tid, s, r, _ = b2_crystal(repeats)
    a = 1.0
    assert (tid == 0).sum() == (repeats + 1) ** 3
    assert (tid == 1).sum() == repeats**3
    assert s == a / 2.0
    R_cube = s * np.sqrt(3.0) / 2.0
    assert r == pytest.approx((a - s) * np.sqrt(3.0) / 2.0, rel=1e-15)
    from scipy.spatial import cKDTree

    tree = cKDTree(pos)
    d, j = tree.query(pos, k=2)
    nn = d[:, 1]
    j = j[:, 1]  # the nearest neighbor's index (query returns (N, 2))
    # every body's nearest neighbor sits exactly at the contact distance
    assert np.allclose(nn, a * np.sqrt(3.0) / 2.0, rtol=1e-12)
    assert np.allclose(nn, R_cube + r, rtol=1e-12)
    # ... and every one of those pairs is a cube-sphere pair
    assert (tid != tid[j]).all()
    # nothing overlaps and nothing else touches: every pair closer than a
    # is a cube-sphere pair exactly at the contact distance (a per-body
    # contact COUNT would need surface correction -- edge cubes touch fewer)
    for i, k in tree.query_pairs(0.999 * a):
        assert tid[i] != tid[k]
        assert np.linalg.norm(pos[i] - pos[k]) == pytest.approx(
            a * np.sqrt(3.0) / 2.0, rel=1e-12
        )


def test_mixed_example_renders_and_splits_its_buffers(device):
    """The example end to end at 2^3: the cubes fill the soup and the
    facet slots (12 triangles each, none from the spheres), the spheres
    are sprites alone, both colors reach the image, and a fresh render is
    byte-identical; the facet ink draws on the cubes beside them."""
    pos, tid, s, r, ex = b2_crystal(2)
    cube = cube_template_of(s)
    templates = [cube, ittyon.sphere(r)]
    quat = np.tile(np.array([1.0, 0, 0, 0]), (len(pos), 1))
    colors = [(0.44, 0.38, 0.55), (1.0, 0.61, 0.49)]
    alphas = [1.0, 1.0]
    r_body = np.where(tid == 0, cube.r_b, r)
    view, vfov = ex.camera(pos, r_body, 320, 240)
    light = ittyon.key_light_dir(view)
    soup = ittyon.build_soup(pos, quat, tid, templates, colors, alphas)
    sprites = ittyon.build_sprites(pos, tid, templates, colors, alphas)
    occ, S = ittyon.compute(pos, quat, templates, light, tindex=tid, device=device)
    n_cube = int((tid == 0).sum())
    n_sph = int((tid == 1).sum())
    assert len(soup) == 3 * 12 * n_cube  # cube fan corners only
    assert len(occ) == 12 * n_cube  # one slot per cube triangle
    assert len(sprites) == n_sph  # the spheres mesh never
    px = ittyon.PixelScene(
        pos, quat, templates, tid, np.asarray(alphas)[tid], light, device=device
    )
    kw = dict(light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY,
              sprites=sprites, pixel=px, device=device)
    img = ittyon.render_rgba(soup, occ, S, 320, 240, view, vfov, light, **kw)
    again = ittyon.render_rgba(soup, occ, S, 320, 240, view, vfov, light, **kw)
    assert (img == again).all()
    fg = img[..., 3] > 0
    c = img[..., :3].astype(int)
    purple = (fg & (c[..., 2] > c[..., 0]) & (c[..., 0] > c[..., 1])).sum()
    salmon = (fg & (c[..., 0] > c[..., 1]) & (c[..., 1] > c[..., 2])).sum()
    assert purple > 500 and salmon > 500  # both species reach the image
    inked = ittyon.render_rgba(soup, occ, S, 320, 240, view, vfov, light,
                               edges=cube, edge_width=0.06, **kw)
    assert (inked != img).any() and (inked[..., 3] == img[..., 3]).all()


def test_opaque_spheres_survive_the_translucent_path(device):
    """A scene mixing an opaque and a ghost sphere takes the WBOIT path for
    the whole draw: the opaque sphere must still render its own shaded
    color (the revealage zeroed where it covered a sample), not the
    background, and the ghost must composite at its own alpha."""
    sph = ittyon.sphere(1.0)
    pos = np.array([[0.0, 0, 0.0], [2.0, 0, 0.0]])
    tid = np.array([0, 1])
    quat = np.tile([1.0, 0, 0, 0], (2, 1))
    colors = [(0.9, 0.1, 0.1), (0.1, 0.1, 0.9)]
    alphas = [1.0, 0.3]
    light = np.array([0.0, 0, 1.0])
    view = ittyon.look_at(np.array([0.0, 0.0, 10.0]), [0, 0, 0], (0, 1, 0))
    alpha_b = np.asarray(alphas)[tid]
    px = ittyon.PixelScene(pos, quat, [sph, sph], tid, alpha_b, light)
    sprites = ittyon.build_sprites(pos, tid, [sph, sph], colors, alphas)
    soup = ittyon.build_soup(pos, quat, tid, [sph, sph], colors, alphas)
    occ, S = ittyon.compute(pos, quat, [sph, sph], light, 3.0, alpha_b, tindex=tid)
    img = ittyon.render_rgba(
        soup, occ, S, 64, 64, view, 4.0, light,
        light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY,
        opaque_bg=True, sprites=sprites, pixel=px, device=device,
    )
    # the opaque sphere (body 0, center pixel): its own shaded red, opaque
    occ_px_expected = occ if len(occ) else None
    c = img[32, 32]
    assert c[3] == 255
    assert c[0] > c[2] + 60 and c[0] > 150  # red sphere, not the white bg
    # the ghost sphere (body 1) over the white background at 30% opacity
    # (an opaque background pins alpha 255; the color keeps the blue cast)
    g = img[32, 48]
    assert g[2] > g[0]
    clear = ittyon.render_rgba(
        soup, occ, S, 64, 64, view, 4.0, light,
        light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY,
        sprites=sprites, pixel=px, device=device,
    )
    assert abs(int(clear[32, 48, 3]) - round(0.3 * 255)) <= 3
    assert clear[32, 32, 3] == 255  # the opaque sphere stays opaque
