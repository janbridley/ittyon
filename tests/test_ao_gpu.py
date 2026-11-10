"""The WGSL engine: vs the NumPy reference, vs Monte-Carlo unions, and its
exact invariants (monotonicity in d_cut, no self-occlusion, union bounds)."""

import numpy as np
import rowan
import pytest

import ittyon
from conftest import (
    cube_template,
    mc_union,
    prism_template,
    random_scene,
    random_template,
    ref_pair_terms,
    ref_scene,
)

RAYS = 60_000
SIGMA = 4.0
LIGHT = np.array([0.3, -0.2, 0.927])  # arbitrary oblique unit light


def mc_sigma(p, n):
    return np.sqrt(max(p * (1.0 - p), 0.25 / n) / n)


@pytest.mark.parametrize(
    "tmpl",
    [
        lambda r: prism_template(5),
        lambda r: random_template(r, 9),
        lambda r: random_template(r, 12),
    ],
)
def test_matches_numpy_reference(rng, device, tmpl):
    """GPU vs the float64 reference on random dense scenes: the rendered
    quantity (accessibility) agrees far below 8-bit resolution, exactly for
    the binary shadow decisions."""
    fac = tmpl(rng)
    pos, quat, _ = random_scene(rng, 10, fac)
    occ_g, S_g = ittyon.compute(pos, quat, fac, LIGHT, 2.5, device=device)
    occ_n, S_n = ref_scene(pos, quat, fac, LIGHT, 2.5)
    acc = np.abs((1 - np.clip(occ_g, 0, 1)) - (1 - np.clip(occ_n, 0, 1))).max()
    assert acc < 1e-4
    assert (S_g == S_n).all()
    assert (occ_g >= -1e-6).all() and (occ_g <= 1 + 1e-6).all()


def test_lone_body_has_no_self_occlusion(device):
    """A lone body neither occludes nor shadows itself (the strict front test
    and the j != i skip)."""
    fac = cube_template()
    occ, S = ittyon.compute(
        np.zeros((1, 3)),
        np.array([[1.0, 0, 0, 0]]),
        fac,
        LIGHT,
        device=device,
    )
    assert occ == pytest.approx(np.zeros(fac.T), abs=1e-12)
    assert (S == 1.0).all()


def test_empty_scene_dispatches_nothing(device):
    """An empty scene returns empty arrays (no size-0 GPU buffers)."""
    fac = cube_template()
    occ, S = ittyon.compute(
        np.zeros((0, 3)), np.zeros((0, 4)), fac, LIGHT, device=device
    )
    assert occ.shape == S.shape == (0,)
    assert ittyon.shadows(
        np.zeros((0, 3)), np.zeros((0, 4)), fac, LIGHT, device=device
    ).shape == (0,)


def test_offcenter_template_shades_the_same_world(device):
    """r_b must bound the body about its ROTATION origin (bodies are
    R @ v + pos, not R @ (v - mean) + pos), so a template may sit anywhere
    in its own coordinates: the same world geometry placed through a
    centered template and a far-shifted one (pos - R @ shift) shades
    identically, because the occluder cull, the neighbor-grid pads and the
    per-body candidate balls all key on r_b.  The regression: measuring
    r_b about the centroid underestimated those bounds, facet centroids
    landed outside the AO grid and occluders were dropped -- occ off by
    0.49 and 10 flipped shadow decisions on this scene."""
    shift = np.array([5.0, -3.0, 2.0])
    cube = cube_template()
    off = ittyon.extract_facets(cube.v + shift)
    # the bound itself: about the local origin, not the centroid
    assert off.r_b == pytest.approx(np.linalg.norm(cube.v + shift, axis=1).max())
    rng = np.random.default_rng(4)
    q = rng.normal(size=(5, 4))
    quat = q / np.linalg.norm(q, axis=1, keepdims=True)
    R = rowan.to_matrix(quat)
    g = np.stack(
        np.meshgrid(np.arange(2), np.arange(2), np.arange(2)), -1
    ).reshape(-1, 3)
    pos = np.vstack([g[:4] * 1.9 + rng.uniform(0, 0.15, (4, 3)), [[0.9, 0.9, 0.9]]])
    occ_c, S_c = ittyon.compute(pos, quat, cube, LIGHT, device=device)
    occ_o, S_o = ittyon.compute(pos - R @ shift, quat, off, LIGHT, device=device)
    acc = np.abs((1 - np.clip(occ_c, 0, 1)) - (1 - np.clip(occ_o, 0, 1))).max()
    assert acc < 1e-4  # only the f32 walk order differs between the grids
    assert (S_c == S_o).all()  # the binary shadow decisions are exact
    assert occ_c.max() > 0.05 and S_c.min() < 1.0  # nontrivial: bodies interact


@pytest.mark.parametrize(
    "tmpl",
    [
        lambda r: prism_template(5),
        lambda r: random_template(r, 9),
        lambda r: random_template(r, 12),
    ],
)
@pytest.mark.parametrize(
    "light",
    [
        np.array([0.3, -0.2, 0.927]),
        np.array([0.0, 0.0, 1.0]),  # light || z: degenerate for naive x/y binning
        np.array([0.0, 1.0, 0.0]),
    ],
)
def test_grid_candidates_cover_the_cull_balls(rng, device, tmpl, light):
    """The cell lists are supersets of the pairs the kernel's own culls
    keep, and a skipped candidate multiplies the products by exactly 1.0:
    the dispatch agrees with the float64 reference on every shadow
    decision (all-opaque; with alpha, S carries only the f32 ulp of the
    alpha upload) and on accessibility far below the 8-bit bar, for light
    directions including the ones that degenerate a naive x/y shadow
    grid.  The j != i self-skip holds in both candidate scans."""
    fac = tmpl(rng)
    pos, quat, tid = random_scene(rng, 12, fac)
    alpha = np.where(tid == 1, 0.05, 1.0)  # translucent occluders exercise
    for a in (None, alpha):  # both alpha regimes (opaque: S exact)
        occ_g, S_g = ittyon.compute(pos, quat, fac, light, 2.5, a, device=device)
        occ_n, S_n = ref_scene(pos, quat, fac, light, 2.5, a)
        acc = np.abs(
            (1 - np.clip(occ_g, 0, 1)) - (1 - np.clip(occ_n, 0, 1))
        ).max()
        assert acc < 1e-4
        if a is None:
            assert (S_g == S_n).all()
        else:
            assert np.abs(S_g - S_n).max() < 1e-6
        assert (  # the shadows-only dispatch is the same computation
            np.abs(
                ittyon.shadows(pos, quat, fac, light, 2.5, a, device=device) - S_g
            ).max()
            == 0
        )


def test_shadow_geometry_hand_case(device):
    """Cube A at the origin, cube B up and to the side, light along +z:
    exactly the facets whose shadow ray hits B are blocked (a ray grazing
    the closed body's boundary face counts as blocked), and every triangle
    of a blocked facet is blocked (the fan shares the facet's sample)."""
    fac = cube_template()
    pos = np.array([[0.0, 0, 0], [0.3, 0.3, 2.0]])
    _, S = ittyon.compute(
        pos,
        np.array([[1.0, 0, 0, 0]] * 2),
        fac,
        np.array([0.0, 0.0, 1.0]),
        device=device,
    )
    S = S.reshape(2, fac.T)[:, fac.tri_base]  # one value per facet
    key = {tuple(np.round(n, 6)): k for k, n in enumerate(fac.normal)}
    assert S[0, key[(0, 0, 1)]] == 0.0  # top/bottom/+x/+y rays hit B
    assert S[0, key[(0, 0, -1)]] == 0.0  # (their vertical lines pass
    assert S[0, key[(1, 0, 0)]] == 0.0  #  within half a unit of its
    assert S[0, key[(0, 1, 0)]] == 0.0  #  center in x-y)
    assert S[0, key[(-1, 0, 0)]] == 1.0  # -x/-y rays pass clear of B
    assert S[0, key[(0, -1, 0)]] == 1.0
    assert (S[1] == 1.0).all()  # B is the topmost body


@pytest.mark.parametrize(
    "tmpl",
    [
        lambda r: prism_template(5),
        lambda r: random_template(r, 9),
        lambda r: random_template(r, 12),
    ],
)
def test_fan_shades_uniformly(rng, device, tmpl):
    """Flat shading's contract: every triangle slot of a facet carries the
    facet's own (occ, S) -- coplanar simplices never shade differently, the
    regression guard for the per-triangle-sampling seam (the fan's two
    triangles of one quad facet otherwise render a visible diagonal)."""
    fac = tmpl(rng)
    pos, quat, _ = random_scene(rng, 8, fac)
    occ, S = ittyon.compute(pos, quat, fac, LIGHT, device=device)
    assert (occ > 0).any() and (S == 0).any()  # varying values to share
    for arr in (occ, S):
        slots = arr.reshape(len(pos), fac.T)
        facet_vals = slots[:, fac.tri_base]  # one representative per fan
        assert np.array_equal(slots, facet_vals[:, fac.tri_facet])


def test_larger_cutoff_never_darkens_less(rng, device):
    """occ is monotone in d_cut: more occluders can only occlude more."""
    fac = prism_template(5)
    pos, quat, _ = random_scene(rng, 8, fac)
    occ2, _ = ittyon.compute(pos, quat, fac, LIGHT, 1.0, device=device)
    occ8, _ = ittyon.compute(pos, quat, fac, LIGHT, 8.0, device=device)
    assert (occ8 >= occ2 - 1e-6).all()


def test_union_bounds_and_over_occlusion(rng, device):
    """Against exact-union MC on a dense cluster: the union stays below the
    clamped sum (Kontkanen & Laine 2005, sec. 4.3), the product rule stays
    within [max term, clamped sum], and the pack over-occludes on average."""
    r = np.random.default_rng(42)  # deterministic dense-cluster scene
    fac = random_template(r, 8)
    pos, quat, _ = random_scene(r, 6, fac)
    occ_g, _ = ittyon.compute(pos, quat, fac, LIGHT, 6.0, device=device)
    # the facet values (one representative fan triangle per facet)
    occ_g = occ_g.reshape(len(pos), fac.T)[:, fac.tri_base].ravel()
    R = rowan.to_matrix(rowan.normalize(quat))
    terms = ref_pair_terms(pos, quat, fac, 6.0)
    all_pts = np.array(
        [pos[i] + R[i] @ fac.centroid[k] for i in range(len(pos)) for k in range(fac.K)]
    )
    all_nrm = np.array(
        [R[i] @ fac.normal[k] for i in range(len(pos)) for k in range(fac.K)]
    )
    sel = r.choice(len(terms), size=min(12, len(terms)), replace=False)
    owner = np.arange(len(terms)) // fac.K
    union = mc_union(pos, quat, fac, all_pts[sel], all_nrm[sel], RAYS, r, owner[sel])
    err = []
    for q, i in enumerate(sel):
        t = np.array(terms[i])
        lo, hi = t.max(), min(1.0, t.sum())
        assert union[q] <= hi + SIGMA * mc_sigma(union[q], RAYS)  # union bound
        assert lo - 1e-6 <= occ_g[i] <= hi + 1e-6  # product in [max, sum]
        err.append(hi - union[q])
    assert np.mean(err) > 0  # clamped sum errs dark in tight gaps


def test_sparse_scene_matches_union_mc(rng, device):
    """With a single dominant occluder the analytic value IS the exact union:
    direct MC ground truth for the engine (sparse case)."""
    fac = cube_template()
    quat = np.array([[1.0, 0, 0, 0], [0.9, 0.1, 0.1, 0.1]])
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    pos = np.array([[0.0, 0, 0], [2.6, 0, 0.3]])
    occ_g, _ = ittyon.compute(pos, quat, fac, LIGHT, 6.0, device=device)
    occ_g = occ_g.reshape(len(pos), fac.T)[0, fac.tri_base]  # body 0's facets
    R = rowan.to_matrix(rowan.normalize(quat))
    pts = np.array([pos[0] + R[0] @ fac.centroid[k] for k in range(fac.K)])
    nrm = np.array([R[0] @ fac.normal[k] for k in range(fac.K)])
    union = mc_union(
        pos, quat, fac, pts, nrm, RAYS, rng, owner=np.zeros(fac.K, int)
    )  # all points on body 0
    away = tuple(
        np.round(fac.normal[np.argmax(fac.normal @ np.array([-1.0, 0, 0]))], 6)
    )  # the most -x facet
    for k in range(fac.K):
        if tuple(np.round(fac.normal[k], 6)) == away:  # body 1 is fully +x:
            assert occ_g[k] == pytest.approx(0.0, abs=1e-6)  # below horizon
        else:
            assert occ_g[k] == pytest.approx(
                union[k], abs=SIGMA * mc_sigma(union[k], RAYS) + 5e-3
            )
