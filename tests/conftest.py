"""Test references: Monte-Carlo ground truth and a NumPy port of the exact
analytic math (the kernel's formulas in float64), used to validate the WGSL
engine.  Everything here is test-only; production code never imports it."""

import math

import numpy as np
import rowan
import pytest

import ittyon

EPS = 1e-9

# The camera (ittyon.look_at) and ittyon.key_light_dir come from the package; the
# references below are the test-only ground truth.


# ------------------------------------------------------- Monte-Carlo tools ---
def basis(n):
    """Orthonormal basis (n, u, v) around unit n."""
    n = np.asarray(n, np.float64)
    n = n / np.linalg.norm(n)
    u = np.cross(n, [0.0, 0.0, 1.0])
    if np.linalg.norm(u) < 1e-8:
        u = np.array([1.0, 0.0, 0.0])
    u = u / np.linalg.norm(u)
    return n, u, np.cross(n, u)


def cosine_hemisphere(n, count, rng):
    """Cosine-weighted directions around n (pdf = (n.w)/pi): the MC estimator
    of (1/pi) int f(w)(n.w) dw is the plain mean of f."""
    n, u, v = basis(n)
    u1, u2 = rng.random(count), rng.random(count)
    r, ph = np.sqrt(u1), 2.0 * np.pi * u2
    loc = np.stack([r * np.cos(ph), r * np.sin(ph), np.sqrt(1.0 - u1)], 1)
    return loc[:, 0:1] * u + loc[:, 1:2] * v + loc[:, 2:3] * n


def ray_tri_hit(p, dirs, tri):
    """Moller-Trumbore: which of `dirs` hit triangle `tri` (t > eps)."""
    e1, e2 = tri[1] - tri[0], tri[2] - tri[0]
    pv = np.cross(dirs, e2)
    det = pv @ e1
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    tv = np.asarray(p, np.float64) - tri[0]
    u = (pv @ tv) * inv
    qv = np.cross(tv, e1)
    v = (dirs @ qv) * inv
    t = (e2 @ qv) * inv
    return ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > EPS)


def ray_blocked_convex(num, den, eps=EPS):
    """Slab test vs a convex body's facet planes: does the ray p + t d (t > 0)
    cross it?  num = off_f - fhat.p, den = fhat.d over the K planes."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = num / den
    lo = np.maximum(np.where(den < -1e-12, t, -np.inf).max(-1), 0.0)
    hi = np.where(den > 1e-12, t, np.inf).min(-1)
    miss = ((np.abs(den) <= 1e-12) & (num < -1e-9)).any(-1)  # parallel, outside
    return (hi >= lo + eps) & ~miss


def mc_hit_convex(p, dirs, fac, R=None, center=None):
    """Visibility of one convex body for many rays (exact slab test), body
    placed at `center` with rotation R (template frame otherwise)."""
    pl = p if R is None else R.T @ (np.asarray(p) - center)
    num = np.broadcast_to(fac.offset - fac.normal @ pl, (len(dirs), fac.K))
    den = dirs @ (np.eye(3) if R is None else R) @ fac.normal.T
    return ray_blocked_convex(num, den)


def mc_stats(hit):
    """(mean, sigma) of a Bernoulli MC estimate."""
    o = hit.mean()
    return o, math.sqrt(max(o * (1.0 - o), 0.25 / len(hit)) / len(hit))


def mc_union(pos, quat, fac, points, normals, rays, rng, owner=None):
    """Exact-visibility-union MC occlusion at each (point, normal).  `owner`
    (flat facet index per point) excludes the shaded body itself: a convex
    body never self-occludes, and the slab test from a point ON its own
    facet plane misclassifies ulp-grazing rays as entering."""
    R = rowan.to_matrix(rowan.normalize(quat))
    out = np.zeros(len(points))
    for q, (p, n) in enumerate(zip(points, normals)):
        d = cosine_hemisphere(n, rays, rng)
        hit = np.zeros(rays, bool)
        for j in range(len(pos)):
            if owner is not None and j == owner[q]:
                continue
            rel = pos[j] - p
            near = (rel * rel).sum() - (rel @ d.T) ** 2 < fac.r_b**2
            m = np.flatnonzero(near)  # rays near body j's axis
            if len(m):
                pl = R[j].T @ (p - pos[j])
                num = np.broadcast_to(fac.offset - fac.normal @ pl, (len(m), fac.K))
                den = d[m] @ R[j] @ fac.normal.T
                hit[m] |= ray_blocked_convex(num, den)
        out[q] = hit.mean()
    return out


# ------------------------------------------ exact analytic math (float64) ----
def occ_sphere(rel, r, n):
    """EXACT horizon-clipped occlusion by one sphere (SPHERES.md E4/E13/
    E14/E18, the kernel formula in float64): rel = c - p, n the shaded
    normal.  Validated against cosine-weighted MC in test_spheres."""
    d = np.linalg.norm(rel)
    if d <= r:
        return 1.0  # E14: the point is enclosed
    u = rel / d
    mu = float(np.dot(n, u))
    st = r / d
    if mu >= st:
        return st * st * mu  # E4: cap fully above the horizon
    if mu <= -st:
        return 0.0  # fully below
    ct = math.sqrt(max((d - r) * (d + r), 0.0)) / d  # cos, stable
    sg = math.sqrt(max(1.0 - mu * mu, 0.0))
    lam_s = math.acos(max(-1.0, min(1.0, -(ct * mu) / (sg * st))))
    un = math.acos(max(-1.0, min(1.0, ct / sg)))  # lambda_n*
    A = sg * ct  # E18's cancellation-free assembly
    one_A = (st * st + mu * mu * ct * ct) / (1.0 + A)
    ums = un - math.sin(un)
    if un < 1e-2:
        ums = un**3 / 6.0 * (1.0 - un * un / 20.0)
    return (st * st * mu * lam_s + un * one_A + A * ums) / math.pi


def sphere_blocked(rel, r, light, eps=1e-7):
    """EXACT half-line sphere shadow test (SPHERES.md E25), the kernel's
    HIT_EPS semantics: does the ray p + tL, t > 0 cross the sphere?
    rel = c - p."""
    b = -float(np.dot(rel, light))
    per2 = float(rel @ rel) - b * b
    if per2 >= (r + 1e-9) ** 2:
        return False
    disc = r * r - per2
    if disc <= 0.0:
        return False
    sq = math.sqrt(disc)
    return (-b + sq) >= max(-b - sq, 0.0) + eps


def lambert_psa(verts, count, p, n):
    """Signed projected solid angle of padded planar polygons; front-facing
    polygons wound CCW from outside evaluate NEGATIVE (Lambert 1760)."""
    M, E, _ = verts.shape
    k = np.arange(E)[None, :]
    c = count[:, None]
    j = np.where(k + 1 == c, 0, np.minimum(k + 1, E - 1))
    rows = np.arange(M)[:, None]
    va = verts[rows, k] - p[:, None, :]
    vb = verts[rows, j] - p[:, None, :]
    va /= np.maximum(np.linalg.norm(va, axis=2, keepdims=True), 1e-12)
    vb /= np.maximum(np.linalg.norm(vb, axis=2, keepdims=True), 1e-12)
    cr = np.cross(va, vb)
    ncr = np.linalg.norm(cr, axis=2)
    beta = np.arctan2(ncr, np.einsum("mei,mei->me", va, vb))
    mhat = cr / np.maximum(ncr[:, :, None], 1e-300)
    return 0.5 * np.where(k < c, beta * np.einsum("mei,mi->me", mhat, n), 0.0).sum(1)


def clip_keep_above(verts, p, n):
    """Sutherland-Hodgman clip of ONE polygon to the horizon half-space
    H = {(x - p).n >= 0}."""
    out = []
    count = len(verts)
    for e in range(count):
        a, b = verts[e], verts[(e + 1) % count]
        da, db = (a - p) @ n, (b - p) @ n
        if da >= 0.0:
            out.append(a)
        if (da >= 0.0) != (db >= 0.0):
            out.append(a + da / (da - db) * (b - a))
    return np.array(out) if len(out) >= 3 else None


def body_occ(p_loc, n_loc, fac):
    """Exact occlusion by one convex polyhedron: the front faces clipped to
    the horizon, Lambert-summed.  p_loc/n_loc in body-local frame."""
    occ = 0.0
    for k in range(fac.K):
        if p_loc @ fac.normal[k] > fac.offset[k]:  # strict front test
            cv = clip_keep_above(fac.verts[k, : fac.count[k]], p_loc, n_loc)
            if cv is not None:
                occ -= (
                    lambert_psa(
                        cv[None], np.array([len(cv)]), p_loc[None], n_loc[None]
                    )[0]
                    / np.pi
                )
    return occ


def ref_pair_terms(pos, quat, fac, d_cut_diam=3.0):
    """Per-facet lists of per-occluder occ_j at the facet centroids (the
    engine's sample points; the occluder sum stays the POLYGON version, an
    exact independent formulation -- a fan's triangles sum to it)."""
    R = rowan.to_matrix(rowan.normalize(quat))
    d_cut = d_cut_diam * 2.0 * fac.r_b
    terms = []
    for i in range(len(pos)):
        for k in range(fac.K):
            p = pos[i] + R[i] @ fac.centroid[k]
            n = R[i] @ fac.normal[k]
            terms.append(
                [
                    body_occ(R[j].T @ (p - pos[j]), R[j].T @ n, fac)
                    for j in range(len(pos))
                    if j != i and np.linalg.norm(p - pos[j]) <= d_cut
                ]
            )
    return terms


def ref_scene(pos, quat, fac, light, d_cut_diam=3.0, alpha=None):
    """NumPy reference for ao_gpu.compute: product rule + exact slab shadows,
    sampled once per FACET centroid and replicated to the facet's fan (the
    kernel's per-triangle slots, uniform within a planar face).

    With per-body `alpha` (the one-alpha principle): each
    occluder j weights its occlusion by alpha_j (alpha <= 1e-6 occludes
    nothing) and its shadow by its transparency 1 - alpha_j, while any
    blocker with alpha >= 1-1e-6 forces S = 0 (Tachyon's shadowfilter).
    alpha=None is the all-opaque reference, value for value."""
    R = rowan.to_matrix(rowan.normalize(quat))
    light = np.asarray(light, np.float64)
    light /= np.linalg.norm(light)
    N = len(pos)
    alpha = np.ones(N) if alpha is None else np.asarray(alpha, np.float64)
    if len(alpha) != N:
        raise ValueError(f"alpha needs one entry per body ({N}), got {len(alpha)}")
    d_cut = d_cut_diam * 2.0 * fac.r_b
    occ, S = np.zeros(N * fac.K), np.ones(N * fac.K)
    q = 0
    for i in range(N):
        for k in range(fac.K):
            p = pos[i] + R[i] @ fac.centroid[k]
            n = R[i] @ fac.normal[k]
            rem = 1.0
            for j in range(N):
                if j == i:
                    continue
                if np.linalg.norm(p - pos[j]) <= d_cut:
                    t_occ = body_occ(R[j].T @ (p - pos[j]), R[j].T @ n, fac)
                    if alpha[j] > 1e-6:
                        rem *= 1.0 - min(alpha[j] * t_occ, 1.0)
                rel = pos[j] - p
                per2 = rel @ rel - (rel @ light) ** 2
                if S[q] > 0.0 and per2 < (fac.r_b + 1e-9) ** 2:
                    pl = R[j].T @ (p - pos[j])
                    if ray_blocked_convex(
                        (fac.offset - fac.normal @ pl)[None],
                        (fac.normal @ (R[j].T @ light))[None],
                    )[0]:
                        if alpha[j] >= 1.0 - 1e-6:
                            S[q] = 0.0
                        else:
                            S[q] *= 1.0 - alpha[j]
            occ[q] = 1.0 - rem
            q += 1
    # one value per facet -> every triangle slot of its fan
    return occ.reshape(N, fac.K)[:, fac.tri_facet].ravel(), S.reshape(N, fac.K)[
        :, fac.tri_facet
    ].ravel()


def ref_scene_multi(pos, quat, tindex, templates, light, d_cut_diam=3.0, alpha=None):
    """The float64 MIXED reference for ao_gpu.compute (one template or a
    list with one per type, exactly as the engine takes them): polyhedron
    facets sampled at their centroids (the polygon occluder math -- an
    independent formulation equal to the kernel's triangle fans), sphere
    occluders the exact clipped cap (occ_sphere), shadows the exact
    predicates; the fan replication and slot layout match build_soup's
    (spheres contribute no slots).  alpha=None = all opaque."""
    from ittyon.geometry import Facets, Sphere, scene_templates

    R = rowan.to_matrix(rowan.normalize(quat))
    light = np.asarray(light, np.float64)
    light /= np.linalg.norm(light)
    N = len(pos)
    tindex = np.zeros(N, np.int64) if tindex is None else np.asarray(tindex, np.int64)
    uniq, type_tmpl = scene_templates(templates, tindex, None)
    body_tmpl = type_tmpl[tindex]
    alpha = np.ones(N) if alpha is None else np.asarray(alpha, np.float64)
    kind = ["s" if isinstance(t, Sphere) else "p" for t in uniq]
    rb = np.array([t.r_b for t in uniq])
    occ, S = [], []
    for i in range(N):
        ti = body_tmpl[i]
        if kind[ti] == "s":
            continue  # spheres shade per pixel: no slots in the reference
        fac = uniq[ti]
        d_cut_i = d_cut_diam * 2.0 * rb[ti]
        for k in range(fac.K):
            p = pos[i] + R[i] @ fac.centroid[k]
            n = R[i] @ fac.normal[k]
            rem = 1.0
            s = 1.0
            for j in range(N):
                if j == i:
                    continue
                tj = body_tmpl[j]
                rel = pos[j] - p
                if np.linalg.norm(rel) <= d_cut_diam * 2.0 * rb[tj]:
                    if kind[tj] == "s":
                        t_occ = occ_sphere(rel, uniq[tj].r, n)
                    else:
                        t_occ = body_occ(R[j].T @ (p - pos[j]), R[j].T @ n, uniq[tj])
                    if alpha[j] > 1e-6:
                        rem *= 1.0 - min(alpha[j] * t_occ, 1.0)
                if s > 0.0:
                    hit = (
                        sphere_blocked(rel, uniq[tj].r, light)
                        if kind[tj] == "s"
                        else (
                            (rb[tj] + 1e-9) ** 2
                            > rel @ rel - (rel @ light) ** 2
                            and ray_blocked_convex(
                                (uniq[tj].offset - uniq[tj].normal @ R[j].T @ (p - pos[j]))[None],
                                (uniq[tj].normal @ (R[j].T @ light))[None],
                            )[0]
                        )
                    )
                    if hit:
                        if alpha[j] >= 1.0 - 1e-6:
                            s = 0.0
                        else:
                            s *= 1.0 - alpha[j]
            occ.append(1.0 - rem)
            S.append(s)
    # the fan replication, per body, in the soup's slot order
    t_slots = [t.T if isinstance(t, Facets) else 0 for t in uniq]
    occ_out, S_out = [], []
    q = 0
    for i in range(N):
        ti = body_tmpl[i]
        if kind[ti] == "s":
            continue
        fac = uniq[ti]
        for t in range(fac.T):
            occ_out.append(occ[q + fac.tri_facet[t]])
            S_out.append(S[q + fac.tri_facet[t]])
        q += fac.K
    return np.array(occ_out), np.array(S_out)


# --------------------------------------------------------------- templates ---
def prism_template(n=5, r=1.0, h=0.5):
    """Regular n-gonal prism (the reference scene's template shape)."""
    a = np.pi / 2 + np.arange(n) * (2 * np.pi / n)
    ring = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    return ittyon.extract_facets(
        np.vstack([np.c_[ring, np.full(n, h)], np.c_[ring, np.full(n, -h)]])
    )


def cube_template(s=0.5):
    v = np.array(
        [[x, y, z] for x in (-s, s) for y in (-s, s) for z in (-s, s)], np.float64
    )
    return ittyon.extract_facets(v)


def random_template(rng, n_pts=9):
    """Random convex hull template."""
    v = rng.normal(size=(n_pts, 3))
    return ittyon.extract_facets(v - v.mean(0))


def random_scene(rng, n, fac, spread=3.5):
    """n bodies on a jittered lattice (touching neighbors, no overlaps)."""
    side = int(np.ceil(n ** (1 / 3)))
    g = np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1).reshape(-1, 3)
    pitch = 2.2 * fac.r_b
    pos = (g[:n] + rng.uniform(0, 0.15, (n, 3))) * pitch
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return pos, q, (np.arange(n) % 2)


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(20260207)


@pytest.fixture(scope="session")
def device():
    try:
        return ittyon.get_device()
    except Exception as e:  # pragma: no cover
        pytest.skip(f"no wgpu adapter/device: {e}")


# ---------------------------------------------------------------- wx widgets ---
@pytest.fixture(scope="module")
def app():
    """A module-scoped wx.App, skipped when no window server exists."""
    wx = pytest.importorskip("wx")
    try:
        a = wx.App(False)
    except (SystemExit, RuntimeError) as e:  # no display / no gui session
        pytest.skip(f"no display for wx widgets: {e}")
    yield a


@pytest.fixture
def sidebar(app):
    """A mounted Sidebar in a throwaway frame."""
    import wx

    from gui import Sidebar

    frame = wx.Frame(None, title="t")
    bar = Sidebar(frame)
    frame.Show()
    yield bar
    frame.Destroy()
