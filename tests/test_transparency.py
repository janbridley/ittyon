"""Translucency and facet-edge ink: the one-alpha physics against the NumPy
reference, and the weighted-blended-OIT render against hand-computed
exact cases (the bounds and invariants of render.py's translucent path)."""

import numpy as np
import pytest
from conftest import cube_template, prism_template, random_scene, ref_scene

import ittyon

LZ = np.array([0.0, 0.0, 1.0])
VIEW = ittyon.look_at(np.array([0.0, 0.0, 10.0]), [0, 0, 0], (0, 1, 0))
W = H = 64
VFOV = 8.0  # vertical half-extent: the frame spans [-8, 8] world units
LIGHT = np.array([0.3, -0.2, 0.927])


def px(px_width, vfov=4.0, height=96):
    """Outline widths are in SCENE units: convert an intended on-screen
    pixel width at the tests' framing (96 px over 2*vfov world units)."""
    return px_width * 2.0 * vfov / height


def scene(pos, alphas=None, colors=None, fac=None, tid=None):
    """A soup + matching all-open (occ 0, S 1) facet arrays for `pos`
    (`alphas`/`colors` are per-type, exactly as build_soup takes them)."""
    fac = cube_template() if fac is None else fac
    tid = np.zeros(len(pos), int) if tid is None else tid
    colors = [(0.8, 0.2, 0.2)] * (int(tid.max()) + 1) if colors is None else colors
    soup = ittyon.build_soup(
        pos, np.tile([1.0, 0, 0, 0], (len(pos), 1)), tid, fac, colors, alphas
    )
    return soup, np.zeros(len(pos) * fac.T), np.ones(len(pos) * fac.T)


def render(soup, occ, S, view=VIEW, vfov=VFOV, **kw):
    return ittyon.render_rgba(soup, occ, S, W, H, view, vfov, LZ, **kw)


def shade(color, lam=1.0, a=1.0, s=1.0, ls=1.0, sky=0.0):
    """The medium/full shader formula on a fully covered facet centroid."""
    lam = lam if lam > ittyon.MINCONTRIB else 0.0
    m = ittyon.MAT_AMBIENT + ittyon.MAT_DIFFUSE * (ls * ittyon.DIRECT_LIGHT_I * lam * s + sky * a)
    return np.clip(np.asarray(color, float) * m, 0.0, 1.0)


def rbyte(x):
    """The composite path's quantization: floor(255 x + 1/2), as uint8."""
    return np.clip(np.floor(np.asarray(x, float) * 255.0 + 0.5), 0, 255).astype(int)


# ------------------------------------------------------------- the physics ---
@pytest.mark.parametrize("alpha_v", [0.9, 0.5, 0.2, 0.05])
def test_alpha_physics_vs_numpy_reference(rng, device, alpha_v):
    """compute with per-body alpha agrees with the float64 reference far
    below 8-bit resolution: accessibility to 1e-4, S to 1e-6."""
    fac = prism_template(5)
    pos, quat, _ = random_scene(rng, 8, fac)
    occ_g, S_g = ittyon.compute(
        pos, quat, fac, LIGHT, 2.5, np.full(len(pos), alpha_v), device=device
    )
    occ_n, S_n = ref_scene(pos, quat, fac, LIGHT, 2.5, np.full(len(pos), alpha_v))
    acc = np.abs((1 - np.clip(occ_g, 0, 1)) - (1 - np.clip(occ_n, 0, 1))).max()
    assert acc < 1e-4
    assert np.abs(S_g - S_n).max() < 1e-6


def test_translucent_occluder_shadows_by_transparency(device):
    """Tachyon's shadowfilter (intersect.c): a translucent blocker
    transmits 1-alpha of the light, an opaque one blocks fully -- whichever
    order the blockers come in."""
    fac = cube_template()
    pos = np.array([[0.0, 0, 0], [0.0, 0, 1.1], [0.0, 0, 2.2]])
    quat = np.tile([1.0, 0, 0, 0], (3, 1))
    _, S = ittyon.compute(pos, quat, fac, LZ, alpha=[1.0, 0.25, 0.5], device=device)
    S = S.reshape(3, fac.T)
    top = [t for t in range(fac.T) if tuple(np.round(fac.tri_normal[t], 6)) == (0.0, 0.0, 1.0)]
    assert S[0, top] == pytest.approx(np.full(len(top), 0.75 * 0.5), rel=1e-6)  # both
    _, S = ittyon.compute(pos, quat, fac, LZ, alpha=[1.0, 0.25, 1.0], device=device)
    assert (S.reshape(3, fac.T)[0, top] == 0.0).all()  # opaque override


def test_lone_translucent_body_no_self_effect(device):
    """A lone translucent body neither occludes nor shadows itself."""
    fac = cube_template()
    occ, S = ittyon.compute(
        np.zeros((1, 3)),
        np.array([[1.0, 0, 0, 0]]),
        fac,
        LIGHT,
        alpha=[0.05],
        device=device,
    )
    assert occ == pytest.approx(np.zeros(fac.T), abs=1e-12)
    assert (S == 1.0).all()


def test_alpha_length_validated(rng, device):
    fac = cube_template()
    pos, quat, _ = random_scene(rng, 3, fac)
    for bad in (np.ones(2), np.ones(4)):
        with pytest.raises(ValueError):
            ittyon.compute(pos, quat, fac, LIGHT, 3.0, bad, device=device)
    with pytest.raises(ValueError):  # per-type alphas follow len(colors)
        ittyon.build_soup(pos, quat, np.zeros(3, int), fac, [(1, 1, 1)], [1.0, 0.5])


def test_alpha_none_is_bit_identical_to_all_opaque(rng, device):
    """alpha=None, all-ones alpha and no alpha at all: identical arrays and
    byte-identical renders -- the opaque path is never disturbed."""
    fac = prism_template(5)
    pos, quat, tid = random_scene(rng, 6, fac)
    colors = [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)]
    o0, S0 = ittyon.compute(pos, quat, fac, LIGHT, device=device)
    o1, S1 = ittyon.compute(pos, quat, fac, LIGHT, 3.0, None, device=device)
    o2, S2 = ittyon.compute(pos, quat, fac, LIGHT, 3.0, np.ones(len(pos)), device=device)
    assert np.array_equal(o0, o1) and np.array_equal(S0, S1)
    assert np.array_equal(o0, o2) and np.array_equal(S0, S2)
    soup0 = ittyon.build_soup(pos, quat, tid, fac, colors)
    soup2 = ittyon.build_soup(pos, quat, tid, fac, colors, [1.0, 1.0])
    img0 = ittyon.render_rgba(soup0, o0, S0, W, H, VIEW, 6.0, LIGHT)
    img2 = ittyon.render_rgba(soup2, o2, S2, W, H, VIEW, 6.0, LIGHT)
    assert (img0 == img2).all()


# ------------------------------------------------------------ exact renders ---
@pytest.mark.parametrize("alpha_v", [0.9, 0.5, 0.25, 0.05])
def test_single_translucent_layer_exact(device, alpha_v):
    """One layer over the background: straight color = the shaded color,
    alpha byte = round(255 alpha) (interior pixel, MSAA-invariant)."""
    c = (0.1, 0.1, 0.9)
    soup, occ, S = scene(np.zeros((1, 3)), [alpha_v], colors=[c])
    img = render(soup, occ, S)
    assert img[32, 32, :3].tolist() == rbyte(shade(c)).tolist()
    assert img[32, 32, 3] == rbyte(alpha_v)


def test_translucent_over_opaque_is_the_over_operator(device):
    """One translucent layer fully in front of an opaque body: the exact
    over operator alpha*c + (1-alpha)*q, alpha byte 255."""
    c_t, c_o = (0.1, 0.1, 0.9), (0.9, 0.1, 0.1)
    pos = np.array([[0.0, 0, 0.0], [0.0, 0, 1.0]])  # opaque far, ghost near
    soup, occ, S = scene(pos, [1.0, 0.25], colors=[c_o, c_t], tid=[0, 1])
    img = render(soup, occ, S)
    q = np.floor(shade(c_o) * 255) / 255  # the opaque pass truncates
    assert img[32, 32, :3].tolist() == rbyte(0.25 * shade(c_t) + 0.75 * q).tolist()
    assert img[32, 32, 3] == 255


def test_opaque_occludes_translucent_behind_exactly(device):
    """A translucent body fully behind an opaque one is depth-killed: the
    image is byte-identical to the plain opaque render of the front body."""
    c_t, c_o = (0.1, 0.1, 0.9), (0.9, 0.1, 0.1)
    pos = np.array([[0.0, 0, 0.0], [0.0, 0, 1.0]])  # ghost far, opaque near
    soup, occ, S = scene(pos, [0.25, 1.0], colors=[c_t, c_o], tid=[0, 1])
    plain, occ1, S1 = scene(pos[1:], colors=[c_o], tid=[0])
    assert (render(soup, occ, S) == render(plain, occ1, S1)).all()


def test_opaque_msaa_edge_over_translucent_regression(device):
    """Review finding #1: where an opaque body's MSAA edge overlaps
    translucent geometry behind it, alpha AND rgb are the exact per-sample
    composite through the coverages measured on separate renders --
    compositing from one revealage errs up to 64/255 here."""
    fac = cube_template(0.4375)
    c_t, a = (0.2, 0.2, 0.8), 0.25
    ang = np.pi / 8  # the OPAQUE cube turned 45 deg about z: its diamond
    quat = np.array(
        [  # silhouette edges (never pixel-aligned) cut across
            [np.cos(ang), 0, 0, np.sin(ang)],  # the axis-aligned ghost's fully
            [1.0, 0, 0, 0],  # covered interior behind it
        ]
    )
    pos = np.array([[0.0, 0, 0.0], [0.0, 0, -1.2]])
    o0, s0 = np.zeros(fac.T), np.ones(fac.T)
    vfov = 2.0  # 16 px per world unit: the ghost's fully covered interior
    q0 = ittyon.render_rgba(  # holds plenty of the diamond's edge pixels
        ittyon.build_soup(pos[:1], quat[:1], [0], fac, [(0.8, 0.2, 0.2)]),
        o0,
        s0,
        W,
        H,
        VIEW,
        vfov,
        LZ,
    )
    g0 = ittyon.render_rgba(  # the ghost alone, opaque: its per-pixel coverage
        ittyon.build_soup(pos[1:], quat[1:], [0], fac, [c_t]), o0, s0, W, H, VIEW, vfov, LZ
    )
    img = ittyon.render_rgba(
        ittyon.build_soup(pos, quat, [0, 1], fac, [(0.8, 0.2, 0.2), c_t], [1.0, a]),
        np.zeros(2 * fac.T),
        np.ones(2 * fac.T),
        W,
        H,
        VIEW,
        vfov,
        LZ,
    )
    # where the ghost fully covers (its interior: the visible facet of both
    # bodies is the front (+z) face, one color each) the composite is exact
    # per sample: opaque-covered samples show q, the rest ghost over bg
    box = np.s_[18:47, 18:47]
    inside = (g0[box][..., 3] == 255) & (q0[box][..., 3] > 0)
    # snap the opaque's resolved alpha byte back to the exact k/4 coverage
    k = np.rint(q0[box][..., 3][inside].astype(float) * 4 / 255.0)
    cov = (k / 4.0)[:, None]
    q_op = q0[box][..., :3].astype(float)[inside]
    got = img[box][inside]
    assert inside.sum() > 8
    assert ((cov > 0) & (cov < 1)).any()  # the MSAA edge case is exercised
    want_prem = cov * q_op + (1.0 - cov) * a * 255.0 * shade(c_t)
    want_a = cov[:, 0] + (1.0 - cov[:, 0]) * a
    assert (got[..., 3] == rbyte(want_a)).all()
    # want_prem is already in byte units: quantize, don't rescale
    assert (got[..., :3] == np.floor(want_prem / want_a[:, None] + 0.5)).all()


def test_translucent_render_is_order_independent(device):
    """Any permutation of the translucent bodies gives the same image (the
    accumulation is commutative; with two layers even the f16 rounding
    is), so draw-order bugs are unrepresentable."""
    colors = [(0.9, 0.1, 0.1), (0.1, 0.1, 0.9)]
    pos = np.array([[0.0, 0, 0.0], [0.0, 0, 1.0]])
    a = scene(pos, [0.3, 0.3], colors=colors, tid=[0, 1])
    swapped = scene(pos[::-1].copy(), [0.3, 0.3], colors=colors, tid=[1, 0])
    assert (render(*a) == render(*swapped)).all()


@pytest.mark.parametrize("alpha_v,bound", [(0.2, 14.2), (0.05, 3.3)])
def test_two_layers_bounded_vs_sorted(device, alpha_v, bound):
    """Two equal-alpha layers at ONE depth (equal weights): the straight
    color stays within alpha/(2(2-alpha)) * Dc of the sorted composite."""
    c1, c2 = (0.9, 0.1, 0.1), (0.1, 0.1, 0.9)
    pos = np.array([[0.0, 0, 0.0], [0.25, 0, 0.0]])  # same depth, overlapping
    soup, occ, S = scene(pos, [alpha_v, alpha_v], colors=[c1, c2], tid=[0, 1])
    img = render(soup, occ, S)
    got = img[32, 31, :3].astype(float)  # inside both silhouettes
    assert got.min() > 0  # covered by translucent geometry
    s1 = np.floor(shade(c1) * 255) / 255  # sorted, either order: check both
    s2 = np.floor(shade(c2) * 255) / 255
    for near, far in ((s1, s2), (s2, s1)):
        straight = (alpha_v * near + (1 - alpha_v) * alpha_v * far) / (
            2 * alpha_v - alpha_v**2
        )
        err = np.abs(got - 255 * straight)
        assert (err <= bound + 1.5).all(), (err, bound)


def test_two_separated_layers_within_tilt_bound(device):
    """Extreme depth separation at alpha 0.2: the 2:1 depth tilt keeps the
    color error under ~0.36 * Dc (the plan's worst case)."""
    c1, c2 = (0.9, 0.1, 0.1), (0.1, 0.1, 0.9)
    a = 0.2
    pos = np.array([[0.0, 0, 0.0], [0.0, 0, 1.4]])  # near body red, far blue
    soup, occ, S = scene(pos, [a, a], colors=[c1, c2], tid=[0, 1])
    img = render(soup, occ, S)
    got = img[32, 32, :3].astype(float)
    near = np.floor(shade(c1) * 255) / 255
    far = np.floor(shade(c2) * 255) / 255
    straight = (a * near + (1 - a) * a * far) / (2 * a - a * a)
    assert (
        np.abs(got - 255 * straight) <= 0.36 * 255 * np.abs(near - far).max() + 1.5
    ).all()


def test_empty_soup_renders_pure_background(device):
    """An empty soup renders pure background: transparent or white."""
    for opaque_bg, want in ((False, (0, 0, 0, 0)), (True, (255, 255, 255, 255))):
        img = ittyon.render_rgba(
            ittyon.build_soup(
                np.zeros((0, 3)),
                np.zeros((0, 4)),
                np.zeros(0, int),
                cube_template(),
                [],
            ),
            np.zeros(0),
            np.zeros(0),
            W,
            H,
            VIEW,
            VFOV,
            LZ,
            opaque_bg=opaque_bg,
        )
        assert (img == np.array(want, np.uint8)).all()


def test_translucent_render_is_eye_distance_invariant(device):
    """The WBOIT depth weight is normalized to the scene's own extent, so
    sliding the eye along the view axis changes no byte here either."""
    soup, occ, S = scene(
        np.array([[0.0, 0, 0.0], [0.0, 0, 1.0]]),
        [0.3, 0.3],
        colors=[(0.9, 0.1, 0.1), (0.1, 0.1, 0.9)],
        tid=[0, 1],
    )
    imgs = [
        render(soup, occ, S, view=ittyon.look_at([0.0, 0, d], [0, 0, 0], (0, 1, 0)))
        for d in (10.0, 40.0)
    ]
    assert (imgs[0] == imgs[1]).all()


# ------------------------------------------ scene-scale parity vs a painter ---
def painter_rgba(
    soup,
    occ,
    S,
    view,
    vfov,
    light,
    w,
    h,
    sub=3,
    light_scale=ittyon.AO_LIGHT_SCALE,
    sky=ittyon.AO_SKY,
):
    """The exact sorted composite (painter's algorithm) in float64: every
    triangle rasterized at sub x sub subsamples per pixel, translucent
    layers combined far-to-near with the over operator over the quantized
    opaque color -- the reference the WBOIT path is measured against."""
    light = np.asarray(light, float)
    tri = soup["p"].reshape(-1, 3, 3)
    v4 = np.concatenate([tri, np.ones((*tri.shape[:2], 1))], -1) @ np.asarray(view).T
    ndc = np.stack([v4[..., 0] / (vfov * w / h), v4[..., 1] / vfov], -1)
    px = np.stack(
        [(ndc[..., 0] * 0.5 + 0.5) * w, (1.0 - (ndc[..., 1] * 0.5 + 0.5)) * h], -1
    )  # rows top-down
    slot = soup["slot"].reshape(-1, 3)[:, 0]
    a_p = 1.0 - np.clip(occ[slot], 0, 1)
    ndl = np.abs(soup["n"].reshape(-1, 3, 3)[:, 0] @ light)
    lam = np.where(ndl > ittyon.MINCONTRIB, ndl, 0.0)
    shade = ittyon.MAT_AMBIENT + ittyon.MAT_DIFFUSE * (
        light_scale * ittyon.DIRECT_LIGHT_I * lam * S[slot] + sky * a_p
    )
    c = np.clip(soup["c"].reshape(-1, 3, 3)[:, 0] * shade[:, None], 0, 1)
    alpha = soup["a"].reshape(-1, 3)[:, 0]
    opq = alpha >= 1.0 - 1e-6
    c = np.where(opq[:, None], np.floor(c * 255) / 255, c)  # opaque: trunc
    # the translucent pass culls back faces (a closed body's far side would
    # blend too and square its alpha): keep facets facing the camera
    facing = (soup["n"].reshape(-1, 3, 3)[:, 0] @ np.asarray(view)[:3, :3].T)[:, 2] > 0

    def x2(a, b):  # the 2D scalar cross product
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    hs, ws = h * sub, w * sub
    prem = np.zeros((hs, ws, 3))
    trans = np.ones((hs, ws))  # transmittance per subsample (0 once opaque)
    for t in np.argsort(v4[..., 2].mean(1)):  # farthest first (z is negative
        # in front of the camera): the over chain runs back to front
        if not opq[t] and not facing[t]:
            continue  # back-face culled, as the translucent pass does
        v = px[t] * sub  # subsample-grid coordinates
        area = x2(v[1] - v[0], v[2] - v[0])
        if abs(area) < 1e-12:
            continue
        x0, x1 = (
            max(int(np.floor(v[:, 0].min())), 0),
            min(int(np.ceil(v[:, 0].max())) + 1, ws),
        )
        y0, y1 = (
            max(int(np.floor(v[:, 1].min())), 0),
            min(int(np.ceil(v[:, 1].max())) + 1, hs),
        )
        if x0 >= x1 or y0 >= y1:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        sv = np.stack([gx, gy], -1)
        b = [x2(v[(i + 1) % 3] - sv, v[(i + 2) % 3] - sv) for i in range(3)]
        hit = np.logical_and.reduce(
            [bb >= 0 for bb in b] if area > 0 else [bb <= 0 for bb in b]
        )
        if opq[t]:
            prem[y0:y1, x0:x1][hit] = c[t]  # an opaque surface restarts the
            trans[y0:y1, x0:x1][hit] = 0.0  # chain: nearer ghosts blend on
        else:  # the over operator, far to near
            p, tr = prem[y0:y1, x0:x1], trans[y0:y1, x0:x1]
            prem[y0:y1, x0:x1] = np.where(
                hit[..., None], alpha[t] * c[t] + (1.0 - alpha[t]) * p, p
            )
            trans[y0:y1, x0:x1] = np.where(hit, tr * (1.0 - alpha[t]), tr)
    a_px = 1.0 - trans.reshape(h, sub, w, sub).mean((1, 3))
    prem_px = prem.reshape(h, sub, w, sub, 3).mean((1, 3))
    straight = np.where(
        a_px[..., None] > 0, prem_px / np.maximum(a_px, 1e-30)[..., None], 0.0
    )
    out = np.zeros((h, w, 4))
    out[..., :3] = np.floor(np.clip(straight, 0, 1) * 255 + 0.5)
    out[..., 3] = np.floor(np.clip(a_px, 0, 1) * 255 + 0.5)
    return out, a_px


def test_scene_scale_parity_vs_sorted_painter(rng, device):
    """The plan's scene-scale check at alpha_b = 0.1: identical silhouette,
    alpha max-error 1/255, ghost-pile color differences small and bounded
    (measured on interior pixels, where subsample positions cannot differ)."""
    fac = prism_template(5)
    pos, quat, tid = random_scene(rng, 40, fac)
    colors = [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)]
    alpha_b = np.where(tid == 1, 0.1, 1.0)
    soup = ittyon.build_soup(pos, quat, tid, fac, colors, [1.0, 0.1])
    light = ittyon.key_light_dir(VIEW)
    occ, S = ittyon.compute(pos, quat, fac, light, alpha=alpha_b, device=device)
    got = ittyon.render_rgba(
        soup, occ, S, 96, 96, VIEW, 5.0, light, ittyon.AO_LIGHT_SCALE, ittyon.AO_SKY
    )
    ref, a_px = painter_rgba(soup, occ, S, VIEW, 5.0, light, 96, 96)
    fg_ref = a_px > 0
    assert 0.05 < fg_ref.mean() < 0.9  # silhouette: both agree where covered
    assert ((got[..., 3] > 0) == fg_ref).mean() > 0.985
    solid = a_px == 1.0  # erode a pixel: subsample patterns differ, so only
    interior = solid.copy()  # compare away from every boundary
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            interior &= np.roll(np.roll(solid, dy, 0), dx, 1)
    assert interior.sum() > 200
    assert np.abs(got[interior, 3].astype(int) - ref[interior, 3]).max() <= 1
    d = np.abs(got[interior, :3].astype(int) - ref[interior, :3]).max(-1)
    assert d.mean() < 6.0 and np.median(d) <= 2.0  # ghost piles: small error


def test_deep_pile_is_finite_and_converges(device):
    """The rgba16float revealage product stays finite and converges to the
    tau -> 1 limit for deep piles: 40 stacked ghosts of alpha 0.05 give
    1 - 0.95^40 = 0.87 total opacity, byte-exact up to f16 accumulation."""
    n, a = 40, 0.05
    pos = np.array([[0.0, 0, -1.1 * i] for i in range(n)])  # a stack, no overlaps
    soup, occ, S = scene(pos, [a], colors=[(0.1, 0.1, 0.9)])  # one type, alpha a
    img = render(soup, occ, S)
    assert np.isfinite(img).all()
    want = rbyte(1.0 - (1.0 - a) ** n)
    # the f16 revealage product rounds (1-a) to 2^-11 steps: 40 of them
    # compound to about one output quantum
    assert abs(int(img[32, 32, 3]) - want) <= 1
    shallow, occ, S = scene(pos[:20], [a], colors=[(0.1, 0.1, 0.9)])
    got20 = int(render(shallow, occ, S)[32, 32, 3])
    assert abs(got20 - rbyte(1.0 - (1.0 - a) ** 20)) <= 1
    assert got20 < img[32, 32, 3]  # deeper pile: more opaque (tau -> 1)


def test_edges_use_analytic_pixel_area_coverage(device):
    """The ink coverage is computed analytically (the fraction of the pixel
    inside the strip): an 8-bit ramp, not MSAA's 4 coverage levels and not
    sample-position aliasing.  It must sit close to the supersampled ground
    truth, and soft=0 must fall back to the hard pixel-center cut."""
    ang = np.radians(10.0)  # 20 deg: oblique to the 4x sample pattern
    fac = cube_template(1.2)
    soup = ittyon.build_soup(
        np.zeros((1, 3)),
        [[np.cos(ang), 0, 0, np.sin(ang)]],
        [0],
        fac,
        [(0.9, 0.7, 0.5)],
    )
    occ, S = np.zeros(fac.T), np.ones(fac.T)
    w = 96
    plain = ittyon.render_rgba(soup, occ, S, w, w, VIEW, 4.0, LZ)

    def ink_fraction(img):
        return 1.0 - img[..., :3].mean(-1) / np.maximum(plain[..., :3].mean(-1), 1)

    img = ittyon.render_rgba(
        soup, occ, S, w, w, VIEW, 4.0, LZ, edges=fac, edge_width=px(2.0)
    )  # softness defaults to 0.5: the exact box ramp
    assert (img[..., 3] == plain[..., 3]).all()  # still color-only
    frac = ink_fraction(img)
    fg = plain[..., 3] == 255
    changed = fg & (np.abs(frac) > 0.01)
    assert changed.sum() > 20
    assert np.unique(np.round(frac[changed], 2)).size > 10  # continuous ramp
    # close to the supersampled ground truth (the limit MSAA approaches)
    n = 8
    big = ittyon.render_rgba(  # scene-unit width: no scaling with the size
        soup, occ, S, w * n, w * n, VIEW, 4.0, LZ, edges=fac, edge_width=px(2.0)
    )
    ref = ink_fraction(
        big.reshape(w, n, w, n, 4)
        .astype(np.float64)
        .mean((1, 3))
        .round()
        .astype(np.uint8)
    )
    assert np.sqrt(((frac[fg] - ref[fg]) ** 2).mean()) < 0.03
    assert np.abs(frac[fg] - ref[fg]).max() < 0.13


# --------------------------------------------------------------- the edges ---
def test_edges_are_half_width_centered(device):
    """The outline is edge_width px wide CENTERED on the facet boundary:
    each facet inks only half the width inward (shared facet junctions get
    half from each side = one full line, not two).  Pinned exactly: a cube
    whose silhouette falls on the col-22 pixel boundary -- the boundary
    pixel is HALF inked and the pixel 1 px inside is untouched (the old
    full-width-inside semantics inked it fully)."""
    fac = cube_template(10.0 / 12.0)  # vfov 4 spans 8 world over 96 px:
    soup, occ, S = scene(  # 12 px/world, silhouette at cols/rows 38..57
        np.zeros((1, 3)), colors=[(0.7, 0.5, 0.3)], fac=fac
    )
    plain = ittyon.render_rgba(soup, occ, S, 96, 96, VIEW, 4.0, LZ)
    inked = ittyon.render_rgba(
        soup, occ, S, 96, 96, VIEW, 4.0, LZ, edges=fac, edge_width=px(1.0)
    )  # softness 0.5: the pixel-area ramp
    assert plain[48, 37, 3] == 0  # outside the cube
    assert plain[48, 38, 3] == 255  # the boundary is the col 37|38 edge
    half = inked[48, 38, :3].astype(float)
    full = plain[48, 38, :3].astype(float)
    assert (half > 0).all() and (half < full - 20).all()  # half-inked, not full
    assert np.allclose(half, full / 2.0, atol=2.0)  # half the pixel area inked
    assert (inked[48, 39] == plain[48, 39]).all()  # 1 px inside: untouched
    assert (inked[48, 37] == plain[48, 37]).all()  # outside: untouched


def test_edges_byte_identical_when_off(device):
    """Without edges -- or with edge_width 0 -- every pixel, alpha included,
    is bit for bit the plain render (the ink multiplies by exactly 1.0)."""
    fac = cube_template()
    soup, occ, S = scene(np.zeros((1, 3)), colors=[(0.7, 0.5, 0.3)])
    plain = render(soup, occ, S)
    assert (render(soup, occ, S) == plain).all()  # edges=None: no ink at all
    assert (render(soup, occ, S, edges=fac, edge_width=0.0) == plain).all()


def test_edges_ink_opaque_facet_boundaries(device):
    """~1 px black ink along the projected facet boundary: color only (the
    alpha channel is untouched), strictly local (the facet center keeps its
    plain bytes), and PLACED ON THE BODY -- an off-center body pins the
    projection (a y-flipped or untranslated corner table inks the middle of
    the frame instead of the mesh)."""
    center = np.array([[4.0, 3.0, 0.0]])  # far off the image center
    fac = cube_template()
    soup, occ, S = scene(center, colors=[(0.7, 0.5, 0.3)])
    plain = render(soup, occ, S, vfov=4.0)  # ~16 px across: room for ink + core
    inked = render(soup, occ, S, vfov=4.0, edges=fac, edge_width=px(2.0))
    assert (inked[..., 3] == plain[..., 3]).all()  # coverage untouched
    fg = plain[..., 3] == 255
    assert fg.any()
    ink = (inked[..., :3] != plain[..., :3]).any(-1)
    assert ink.any()
    assert fg[ink].all()  # ink lands on the body, not elsewhere
    assert np.allclose(ink.nonzero()[0].mean(), fg.nonzero()[0].mean(), atol=2)
    assert np.allclose(ink.nonzero()[1].mean(), fg.nonzero()[1].mean(), atol=2)
    yn, xn = np.nonzero(fg)
    mid = (yn.min() + yn.max()) // 2, (xn.min() + xn.max()) // 2
    assert (inked[mid] == plain[mid]).all()  # facet center untouched
    assert (inked[fg][..., :3] <= plain[fg][..., :3]).all()  # ink darkens
    assert (inked[..., :3] == 0).any()  # some fully-inked sample goes black


def test_translucent_bodies_are_never_inked(device):
    """The ink is an opaque-body feature: a translucent-only scene renders
    byte-identically with edges on (the exact-alpha composite is invariant)."""
    fac = cube_template()
    soup, occ, S = scene(np.zeros((1, 3)), alphas=[0.25], colors=[(0.2, 0.6, 0.9)])
    plain = render(soup, occ, S)
    assert (render(soup, occ, S, edges=fac, edge_width=px(3.0)) == plain).all()


def test_edges_never_ink_face_subdivisions(device):
    """The ink keys on the ORIGINAL hull polygons, so a facet's fan
    triangulation draws no edge of its own: a straight-on cube's front face
    carries a fan diagonal corner-to-corner through its center, and not one
    pixel along that diagonal (away from the facet boundary) is inked while
    the boundary itself is.  This is the one pass that still needs the
    polygons -- the regression guard for the triangle refactor."""
    fac = cube_template()  # 6 quad facets, each 2 triangles over a diagonal
    soup, occ, S = scene(np.zeros((1, 3)), colors=[(0.7, 0.5, 0.3)])
    vfov = 4.0  # a square frame: 96 px over 2*vfov world units
    plain = ittyon.render_rgba(soup, occ, S, 96, 96, VIEW, vfov, LZ)
    inked = ittyon.render_rgba(
        soup, occ, S, 96, 96, VIEW, vfov, LZ, edges=fac, edge_width=px(2.0)
    )

    def px_of(p):  # the ortho camera: world (x, y) -> pixel (col, row)
        return (
            int(round((p[0] / (vfov * 1.0) * 0.5 + 0.5) * 95)),
            int(round((1.0 - (p[1] / vfov * 0.5 + 0.5)) * 95)),
        )

    s = 0.5
    k_z = int(np.where((fac.normal == [0, 0, 1]).all(1))[0][0])
    quad = fac.verts[k_z, : fac.count[k_z]]  # the front face's CCW corners
    diag_a, diag_b = quad[0], quad[2]  # the fan's actual subdivision edge
    for t in np.linspace(0.12, 0.88, 25):  # points ON the diagonal, in-face
        p = diag_a + t * (diag_b - diag_a)
        x, y = px_of(p[:2])
        assert (inked[y, x] == plain[y, x]).all(), (t, x, y)  # no ink mid-face
    # ...while the facet boundary around it is inked (the x = +s edge)
    inked_px = 0
    for yy in np.linspace(-0.8 * s, 0.8 * s, 41):
        x, y = px_of((s, yy))
        if (inked[y, x, :3] != plain[y, x, :3]).any():
            inked_px += 1
    assert inked_px > 30  # nearly the whole edge line is darkened
