"""Analytic capsules end to end: the flat array and the cell outline
(geometry), the WGSL fragment math against its float64 port and Monte
Carlo (the coverage ramp, the exact ray-spherocylinder hit), and the
raster paths (the degenerate capsule vs an equal sphere sprite, depth
compositing, the outline through a ghost, determinism, the reader's box
binding)."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
from conftest import cube_template, mc_stats, prism_template

import ittyon
from ittyon.geometry import SOUP_DTYPE

DATA = Path(__file__).resolve().parents[1] / "268.gsd"
SIGMA, MC_SAMPLES = 4.0, 4000


def example(name):
    """One docs/examples module, loaded by path (as test_gsd does)."""
    path = Path(__file__).resolve().parents[1] / "docs" / "examples" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_example", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m



# ---------------------------------- the WGSL fragment math, in float64 -----
PIX_HALF_DIAG = 0.70711  # raster.wgsl's literal: the pixel half-diagonal


def capsule_cov(a, b, rp, frag):
    """raster.wgsl's capsule_cov in float64, PIXEL units: the box-filtered
    coverage of the pixel square at `frag` by the segment a-b dilated by
    `rp` (the exact shortcuts and the straight-edge ramp)."""
    a, b, frag = np.asarray(a, float), np.asarray(b, float), np.asarray(frag, float)
    ab = b - a
    t = np.clip(np.dot(frag - a, ab) / max(float(ab @ ab), 1e-30), 0.0, 1.0)
    d = float(np.linalg.norm(frag - (a + t * ab)))
    if d <= rp - PIX_HALF_DIAG:
        return 1.0
    if d >= rp + PIX_HALF_DIAG:
        return 0.0
    return min(max(rp - d + 0.5, 0.0), 1.0)


def capsule_stadium_mc(a, b, rp, frag, count, rng):
    """Uniform Monte-Carlo over the pixel unit square at `frag`: which
    samples lie inside the stadium (the segment a-b dilated by rp)."""
    frag = np.asarray(frag, float)
    pts = np.stack([frag[0] - 0.5 + rng.random(count),
                    frag[1] - 0.5 + rng.random(count)], 1)
    ab = np.asarray(b, float) - np.asarray(a, float)
    L2 = float(ab @ ab)
    if L2 <= 0.0:
        return np.linalg.norm(pts - a, axis=1) <= rp
    t = np.clip((pts - a) @ ab / L2, 0.0, 1.0)
    return np.linalg.norm(pts - (a + t[:, None] * ab), axis=1) <= rp


def capsule_hit(o, fwd, p0, p1, r):
    """raster.wgsl's capsule_hit in float64 (the fresnel spherocylinder
    lineage): the smallest t > 0 over the lateral cylinder and both cap
    hemispheres, each gated to its own half of the surface, with the
    nearest-silhouette-point fallback on a miss.  Returns (p, n, hit)."""
    o, fwd = np.asarray(o, float), np.asarray(fwd, float)
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    C = p1 - p0
    L = float(np.linalg.norm(C))
    ax = C / max(L, 1e-30) if L > 1e-12 else np.array([0.0, 0.0, 1.0])
    e = o - p0
    cd, ea = float(ax @ fwd), float(e @ ax)
    best, p, n = math.inf, None, None
    qa = 1.0 - cd * cd
    if qa > 1e-7:  # the lateral cylinder: qa t^2 + 2 b t + c = 0
        b = float(e @ fwd) - ea * cd  # HALF the linear coefficient
        c = float(e @ e) - ea * ea - r * r
        disc = b * b - qa * c
        if disc >= 0.0:
            sq = math.sqrt(disc)
            for t in ((-b - sq) / qa, (-b + sq) / qa):
                if 0.0 < t < best:
                    s = ea + t * cd
                    if 0.0 <= s <= L:
                        best, p, n = t, o + t * fwd, (e + t * fwd - s * ax) / r
    for k, pc in ((0, p0), (1, p1)):  # the two cap hemispheres
        m = o - pc
        mv = float(m @ fwd)
        q2 = float(m @ m) - mv * mv
        if q2 < r * r:
            t = -mv - math.sqrt(r * r - q2)
            if 0.0 < t < best:
                hp = o + t * fwd
                sa = float((hp - p0) @ ax)
                if (k == 0 and sa <= 0.0) or (k == 1 and sa >= L):
                    best, p, n = t, hp, (hp - pc) / r
    if p is None:  # a rim pixel or a sub-pixel capsule: the nearest point
        s = min(max((ea - cd * float(e @ fwd)) / qa, 0.0), L) if qa > 1e-7 \
            else min(max(ea, 0.0), L)
        q = (e - s * ax) - float((e - s * ax) @ fwd) * fwd
        n = q / np.linalg.norm(q) if float(q @ q) >= 1e-30 else \
            np.cross(fwd, [1.0, 0.0, 0.0]) / np.linalg.norm(np.cross(fwd, [1.0, 0.0, 0.0]))
        p = p0 + s * ax + r * n
    return p, n, p is not None and best < math.inf


def capsule_sdf(p, p0, p1, r):
    """The spherocylinder signed distance: |p - nearest axis point| - r."""
    p, p0, p1 = (np.asarray(x, float) for x in (p, p0, p1))
    ax = p1 - p0
    t = np.clip(float((p - p0) @ ax) / max(float(ax @ ax), 1e-300), 0.0, 1.0)
    return float(np.linalg.norm(p - (p0 + t * ax)) - r)


# ------------------------------------------------------------- the arrays ---
def test_build_and_box_capsules(rng):
    """build_capsules: the flat array, broadcast and validation; box_capsules:
    the 12 edges of the GSD cell, orthorhombic and triclinic, at the default
    radius, shifted by center."""
    p0, p1 = rng.uniform(-1, 1, (4, 3)), rng.uniform(0.1, 2.0, (4, 3))
    cap = ittyon.build_capsules(p0, p1, 0.3, (0.1, 0.2, 0.3))
    assert cap.dtype == ittyon.CAPSULE_DTYPE and cap.shape == (4,)
    assert np.allclose(cap["p0"], p0) and np.allclose(cap["p1"], p1)
    assert (cap["r"] == np.float32(0.3)).all()
    assert np.allclose(cap["c"], (0.1, 0.2, 0.3))
    colors, radii = rng.uniform(0, 1, (4, 3)), rng.uniform(0.1, 1.0, 4)
    assert np.allclose(ittyon.build_capsules(p0, p1, radii, colors)["c"], colors)
    assert "id" not in ittyon.CAPSULE_DTYPE.names  # decoration: no lookup
    for kwargs in (dict(p0=p0[0], p1=p1[:1], radius=0.1, colors=(0, 0, 0)),
                   dict(p0=p0, p1=p1[:2], radius=0.1, colors=(0, 0, 0)),
                   dict(p0=p0, p1=p1, radius=radii[:2], colors=(0, 0, 0)),
                   dict(p0=p0, p1=p1, radius=0.1, colors=colors[:2]),
                   dict(p0=p0, p1=p1, radius=0.0, colors=(0, 0, 0))):
        with pytest.raises(ValueError):
            ittyon.build_capsules(**kwargs)

    L = np.array([10.0, 8.0, 6.0])
    cap = ittyon.box_capsules([*L, 0, 0, 0])
    assert len(cap) == 12 and (cap["c"] == 0.0).all()  # black edges
    assert cap["r"][0] == pytest.approx(ittyon.geometry.BOX_RADIUS_FRAC * np.linalg.norm(L))
    a = np.array([L[0], 0.0, 0.0])
    corners = np.array([((1.0 if i & 1 else -1.0) * a
                         + (1.0 if i & 2 else -1.0) * np.array([0.0, L[1], 0.0])
                         + (1.0 if i & 4 else -1.0) * np.array([0.0, 0.0, L[2]])) / 2
                        for i in range(8)])
    assert np.allclose(cap["p0"].min(0), -L / 2) and np.allclose(cap["p1"].max(0), L / 2)
    assert np.allclose(ittyon.box_capsules([*L, 0, 0, 0], center=(1, 2, 3))["p0"],
                       cap["p0"] + (1, 2, 3))
    box = np.array([10.0, 8.0, 6.0, 0.3, -0.2, 0.15])  # triclinic: the GSD vectors
    a2 = np.array([box[3] * box[1], box[1], 0.0])
    a3 = np.array([box[4] * box[2], box[5] * box[2], box[2]])
    cap_t = ittyon.box_capsules(box, 0.05, color=(0.5, 0.5, 0.5))
    ext = (np.abs(a) + np.abs(a2) + np.abs(a3)) / 2  # the corner bounding box
    assert np.allclose(cap_t["p0"].max(0), ext) and np.allclose(cap_t["p1"].min(0), -ext)
    for u, v in zip(cap_t["p0"], cap_t["p1"]):  # every edge is a lattice vector
        assert any(np.allclose(v - u, w, atol=1e-6) or np.allclose(v - u, -w, atol=1e-6)
                   for w in (a, a2, a3))
    assert ittyon.box_capsules(box)["r"][0] == pytest.approx(
        ittyon.geometry.BOX_RADIUS_FRAC * float(np.linalg.norm(a + a2 + a3))
    )
    for bad in ([10.0, 8.0, 6.0], [10.0, 8.0, 0.0, 0, 0, 0]):
        with pytest.raises(ValueError):
            ittyon.box_capsules(bad)
    with pytest.raises(ValueError):
        ittyon.box_capsules([*L, 0, 0, 0], radius=0.0)


# ------------------------------------------- the fragment math (float64) ----
def test_capsule_cov_matches_monte_carlo(rng):
    """The coverage ramp vs a 2D uniform MC of the pixel square: within an
    eighth of a sample, and the interior/exterior shortcuts exact."""
    worst, ran = 0.0, 0
    for _ in range(40):
        ang, length = rng.uniform(0, np.pi), rng.uniform(0.2, 14.0)
        a = rng.uniform(-3.0, 3.0, 2)
        d = np.array([np.cos(ang), np.sin(ang)])
        b = a + length * d
        rp = rng.uniform(0.4, 8.0)
        perp = np.array([-d[1], d[0]])
        frag = a + rng.uniform(0, 1) * (b - a) + (rp + rng.uniform(-1.2, 1.2)) * perp \
            + rng.uniform(-0.7, 0.7) * d
        cov = capsule_cov(a, b, rp, frag)
        mc, sig = mc_stats(capsule_stadium_mc(a, b, rp, frag, MC_SAMPLES, rng))
        worst = max(worst, abs(cov - mc))
        assert abs(cov - mc) <= 0.125 + SIGMA * sig
        ab = b - a  # the SHORTCUT branches (not the ramp's saturation) are
        t = np.clip(np.dot(frag - a, ab) / (ab @ ab), 0.0, 1.0)  # the exact
        dd = float(np.linalg.norm(frag - (a + t * ab)))  # tests
        if dd <= rp - 0.70711:
            ran += 1
            assert cov == 1.0 and mc > 0.99
        if dd >= rp + 0.70711:
            ran += 1
            assert cov == 0.0 and mc < 0.01
    assert ran > 0 and 0.005 < worst <= 0.125  # the ramp errs, bounded


def test_capsule_hit_is_the_exact_surface(rng):
    """The hit port: the returned point sits ON the spherocylinder, no
    earlier surface entry exists along the ray, every hit normal faces the
    camera; L = 0 is exactly the sphere's t; the end-on axis hits through
    the cap alone; a miss lands on the silhouette."""
    n_hit = n_miss = 0
    for _ in range(300):
        p0 = rng.uniform(-2.0, 3.0, 3)
        p1 = p0 + rng.uniform(0.0, 4.0) * rng.normal(size=3)
        if rng.random() < 0.1:
            p1 = p0.copy()  # degenerate: a sphere
        r = rng.uniform(0.05, 1.5)
        fwd = rng.normal(size=3)
        fwd /= np.linalg.norm(fwd)
        u = rng.normal(size=3)
        u -= (u @ fwd) * fwd
        u /= np.linalg.norm(u)
        v = np.cross(fwd, u)
        t = rng.uniform(0.0, 2.0 * np.pi)
        near = p0 + rng.uniform(0, 1) * (p1 - p0) + 1.3 * r * (math.cos(t) * u + math.sin(t) * v)
        o = near - rng.uniform(0.5, 6.0) * fwd
        if capsule_sdf(o, p0, p1, r) < 0.0:  # started inside: skip
            continue
        p, n, hit = capsule_hit(o, fwd, p0, p1, r)
        # 1e-9, not tighter: near-tangent quadratics lose half the float64
        # digits in the root (observed worst 1.04e-12); a wrong root or
        # half-space gate errs by ~r, six orders more
        assert abs(capsule_sdf(p, p0, p1, r)) < 1e-9
        assert abs(np.linalg.norm(n) - 1.0) < 5e-12
        if not hit:
            n_miss += 1
            continue
        n_hit += 1
        assert float(n @ fwd) < 1e-9
        t_hit = float((p - o) @ fwd)
        ts = np.arange(1e-6, t_hit, 1e-4 * max(1.0, t_hit))
        pts = o + ts[:, None] * fwd
        ax = p1 - p0
        s = np.clip((pts - p0) @ ax / max(float(ax @ ax), 1e-300), 0.0, 1.0)
        assert not (np.linalg.norm(pts - (p0 + s[:, None] * ax), axis=1) < r).any()
    assert n_hit > 30 and n_miss > 30  # both paths really ran
    for _ in range(60):  # L = 0: exactly the sphere's near root
        p0, r = rng.uniform(-2, 2, 3), rng.uniform(0.05, 1.5)
        fwd = rng.normal(size=3)
        fwd /= np.linalg.norm(fwd)
        u = rng.normal(size=3)
        u -= (u @ fwd) * fwd
        u /= np.linalg.norm(u)
        o = p0 + 1.2 * r * u - rng.uniform(1, 5) * fwd
        p, _, hit = capsule_hit(o, fwd, p0, p0, r)
        m = o - p0
        mv = float(m @ fwd)
        q2 = float(m @ m) - mv * mv
        if q2 < r * r and hit:
            assert float((p - o) @ fwd) == pytest.approx(
                -mv - math.sqrt(r * r - q2), rel=1e-12, abs=1e-12
            )


# ------------------------------------------------------------- the raster ---
def pixel_of(x, y, w=64, h=64, vfov=4.0):
    """(col, row) of the world point (x, y) under the standard camera."""
    inv = h / (2.0 * vfov)
    return int(0.5 * w + x * inv), int(0.5 * h - y * inv)


def std_camera():
    view = ittyon.look_at(np.array([0.0, 0.0, 10.0]), [0, 0, 0], (0, 1, 0))
    return view, np.array([0.0, 0.0, 1.0])


def render(capsules=None, soup=None, sprites=None, pixel=None, w=64, h=64,
           vfov=4.0, opaque_bg=False, device=None):
    """One render under the standard camera (empty soup/sprites by default:
    the capsules alone, or whatever mix the caller passes)."""
    view, light = std_camera()
    return ittyon.render_rgba(
        np.zeros(0, SOUP_DTYPE) if soup is None else soup,
        np.zeros(0) if soup is None else np.zeros(len(soup) // 3),
        np.zeros(0) if soup is None else np.ones(len(soup) // 3),
        w, h, view, vfov, light,
        light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY,
        opaque_bg=opaque_bg, capsules=capsules, sprites=sprites, pixel=pixel,
        device=device,
    )


def sphere_img(pos, r, color, device, vfov=2.0):
    """The equal sphere sprite alone, under the same camera and light."""
    view, light = std_camera()
    pos = np.asarray(pos, np.float64).reshape(1, 3)  # ONE body, not three
    sph = ittyon.sphere(r)
    px = ittyon.PixelScene(pos, np.array([[1.0, 0, 0, 0]]), sph, np.zeros(1, int),
                           None, light, device=device)
    sprites = ittyon.build_sprites(pos, np.zeros(1, int), sph, [color])
    return ittyon.render_rgba(
        np.zeros(0, SOUP_DTYPE), np.zeros(0), np.zeros(0), 64, 64, view, vfov, light,
        light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY,
        sprites=sprites, pixel=px, device=device,
    )


def test_degenerate_capsule_is_the_sphere(device):
    """p0 == p1 degenerates to a sphere: interior pixels are byte-identical
    to the equal sprite's (the same hit, normal and shade -- a lone sphere's
    pair physics gives a = S = 1) and the rim stays within one MSAA sample."""
    color = (0.85, 0.45, 0.10)
    img_s = sphere_img([0.0, 0.0, 0.0], 1.0, color, device)
    img_c = render(ittyon.build_capsules([[0.0, 0, 0]], [[0.0, 0, 0]], 1.0, [color]),
                   vfov=2.0, device=device)
    inside = img_s[..., 3] == 255
    assert inside.sum() > 400
    assert (img_c[inside, :3] == img_s[inside, :3]).all()
    rim = (img_s[..., 3] > 0) & (img_s[..., 3] < 255)
    assert rim.any()
    assert np.abs(img_c[rim, 3].astype(int) - img_s[rim, 3].astype(int)).max() <= 64


def test_capsule_depth_and_outline(device):
    """Occlusion runs both ways through the depth test (a capsule in front
    of an opaque cube hides it, behind it the cube wins, and of two
    crossing capsules the nearer one wins), and the cell outline reads as
    near-black edges -- through a ghost prism too."""
    quat = np.array([[1.0, 0.0, 0.0, 0.0]])
    cube = cube_template()
    red = ittyon.build_capsules([[-1.0, 0, 0]], [[1.0, 0, 0]], 1.0, [(0.9, 0.1, 0.1)])
    blue = ittyon.build_capsules([[0.0, -1, 0.5]], [[0.0, 1, 0.5]], 1.0, [(0.1, 0.1, 0.9)])
    behind = ittyon.build_soup([[0.0, 0, -2.0]], quat, np.zeros(1, int), cube,
                               [(0.1, 0.1, 0.9)])
    assert render(red, soup=behind, device=device)[32, 32, 0] > \
        render(red, soup=behind, device=device)[32, 32, 2] + 40
    front = ittyon.build_soup([[0.0, 0, 0.0]], quat, np.zeros(1, int), cube,
                              [(0.1, 0.1, 0.9)])
    cap_behind = ittyon.build_capsules([[-1.0, 0, -3.0]], [[1.0, 0, -3.0]], 1.0,
                                       [(0.9, 0.1, 0.1)])
    assert render(cap_behind, soup=front, device=device)[32, 32, 2] > \
        render(cap_behind, soup=front, device=device)[32, 32, 0] + 40
    both = np.concatenate([red, blue])  # the crossing: the blue axis is nearer
    assert render(both, device=device)[32, 32, 2] > render(both, device=device)[32, 32, 0] + 40
    assert (render(both, device=device) == render(np.concatenate([blue, red]),
                                                  device=device)).all()

    capsules = ittyon.box_capsules([4.0, 4.0, 4.0, 0, 0, 0], 0.1)
    prism = prism_template(5)
    soup = ittyon.build_soup([np.zeros(3)], quat, np.zeros(1, int), prism,
                             [(0.8, 0.6, 0.2)])
    img = render(capsules, soup=soup, vfov=3.0, opaque_bg=True, device=device)
    for x, y in ((2.0, 0.0), (-2.0, 0.0), (0.0, 2.0), (0.0, -2.0)):
        col, row = pixel_of(x, y, vfov=3.0)
        assert img[row, col, 3] == 255 and img[row, col, :3].max() < 40
    soup_g = ittyon.build_soup([[2.0, 0, 2.5]], quat, np.zeros(1, int), prism,
                               [(0.2, 0.5, 0.9)], [0.3])  # a ghost in front
    col, row = pixel_of(2.0, 0.0, vfov=3.0)
    with_box = render(capsules, soup=soup_g, vfov=3.0, opaque_bg=True, device=device)
    without = render(soup=soup_g, vfov=3.0, opaque_bg=True, device=device)
    assert with_box[row, col, :3].max() < without[row, col, :3].max() - 40


def test_capsules_only_scene_is_deterministic(device):
    """A capsules-only scene (empty soup and sprites) renders, a second
    render is byte-identical, and set_capsules adds/removes live: the same
    Raster redraws with the bonds, then without them, deterministically."""
    cap = ittyon.box_capsules([6.0, 4.0, 4.0, 0, 0, 0], 0.2)
    img = render(cap, opaque_bg=True, device=device)
    assert (img[..., 3] == 255).all()
    assert 0.01 < (img[..., :3].min(-1) < 60).mean() < 0.6  # the outline only
    assert (img == render(cap, opaque_bg=True, device=device)).all()
    empty = np.zeros(0, ittyon.CAPSULE_DTYPE)
    soup, occ, S = np.zeros(0, SOUP_DTYPE), np.zeros(0), np.zeros(0)
    import wgpu
    from ittyon.render import Raster, _read_pixels
    kw = dict(light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY, device=device)
    view, light = std_camera()
    fmt = wgpu.TextureFormat.rgba8unorm
    tex = device.create_texture(
        size=(64, 64, 1), format=fmt,
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC)
    draw = lambda r: (r.draw(tex.create_view(), 64, 64, view, 4.0, light,
                             format=fmt, clear=(*ittyon.BG, 1.0)),
                      _read_pixels(device, tex, 64, 64, np.uint8))[1]
    r = Raster(soup, occ, S, capsules=cap, **kw)
    r.set_capsules(np.concatenate([cap, cap]))  # the count grows ...
    r.set_capsules(empty)  # ... then shrinks: one redraw, no rebuild
    assert (draw(r) == 255).all()
    r.set_capsules(cap)  # back on: the over-sized buffer draws the prefix
    assert (draw(r)[..., :3].min(-1) < 60).any()


def test_scene_from_binds_the_box_outline(tmp_path, device):
    """gui.gsd.scene_from(box=True) carries the frame's cell as 12 capsules
    and Scene.render draws them (the outline's edge midpoints are dark)."""
    pytest.importorskip("wx")  # gui imports wx at package load
    gh = pytest.importorskip("gsd.hoomd")
    from gui.gsd import read_frame, scene_from

    f = gh.Frame()
    f.particles.N = 4
    f.particles.position = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    f.particles.types = ["T"]
    f.particles.type_shapes = [
        {"type": "ConvexPolyhedron", "rounding_radius": 0,
         "vertices": [[0.5, 0.5, 0.5], [0.5, -0.5, -0.5],
                      [-0.5, 0.5, -0.5], [-0.5, -0.5, 0.5]]}
    ]
    f.configuration.box = [4.0, 4.0, 4.0, 0.0, 0.0, 0.0]
    with gh.open(name=str(tmp_path / "tiny.gsd"), mode="w") as t:
        t.append(f)
    g = read_frame(tmp_path / "tiny.gsd")
    s = scene_from(g, device=device)
    assert len(s.capsules) == 12  # the default radius (BOX_RADIUS_FRAC)
    assert s.capsules["r"][0] == pytest.approx(
        ittyon.geometry.BOX_RADIUS_FRAC * float(np.linalg.norm([4.0, 4.0, 4.0]))
    )
    assert len(scene_from(g, box=False, device=device).capsules) == 0
    # the DEFAULT radius is sub-pixel at a 96 px frame (0.0015 x diag ~
    # 0.01 units ~ 0.17 px): render the same frame with a VISIBLE outline
    # for the pixel check, through Scene -- scene_from's own renderer
    from gui.scene import Scene

    fat = Scene(g.pos, g.quat, g.tindex, g.templates, [(0.8, 0.6, 0.2)],
                capsules=ittyon.box_capsules(g.box, 0.1), device=device)
    view, _ = std_camera()
    img = fat.render(view, 3.0, 96, 96)
    for x, y in ((2.0, 0.0), (0.0, 2.0)):
        col, row = pixel_of(x, y, w=96, h=96, vfov=3.0)
        assert img[row, col, :3].max() < 60, (x, y, img[row, col])
    # ... and the default-radius binding still leaves a measurable mark
    thin = s.render(view, 3.0, 96, 96)
    bare = scene_from(g, box=False, device=device).render(view, 3.0, 96, 96)
    diff = thin.astype(int) - bare.astype(int)
    assert (diff[..., :3] < 0).any() and diff.min() < -8  # darker somewhere


# ------------------------------------------------------------- the examples --
@pytest.mark.skipif(not DATA.exists(), reason="268.gsd not in the checkout")
def test_pentagonal_prisms_reads_the_frame_box():
    """load_frame returns the frame's configuration.box, and the outline
    draws it (None or a flat box -- the synthetic fallback -- draws
    nothing)."""
    pp = example("pentagonal_prisms")
    rng = np.random.default_rng(0)
    pos, quat, tindex, facets, box = pp.load_frame(DATA, rng)
    assert box.shape == (6,) and box[0] == pytest.approx(29.2925396, abs=1e-5)
    cap = pp.outline_capsules(box)
    assert len(cap) == 12
    assert np.allclose(cap["p0"].min(0), -box[:3] / 2.0)  # the cell, at 0
    assert pp.outline_capsules(None) is None  # no box: no outline
    assert pp.outline_capsules([1.0, 1.0, 0, 0, 0, 0]) is None  # flat = none
