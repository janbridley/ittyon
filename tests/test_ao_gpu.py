"""The WGSL engine: vs the float64 reference and Monte-Carlo ground truth,
plus its invariants (monotonicity in d_cut, no self-occlusion, union bounds).

Physics correctness is the contract: accessibility is compared far below
8-bit resolution, shadow transmittance to a small tolerance, and binary
opaque shadow decisions exactly where the predicate itself is exact.
"""

import numpy as np
import pytest
import rowan

import ittyon
from conftest import (
    cube_template,
    mc_union,
    prism_template,
    random_scene,
    random_template,
    ref_pair_terms,
    ref_scene,
    ref_scene_multi,
)
from helpers import LIGHT, assert_physics_close

RAYS = 60_000
SIGMA = 4.0
LIGHTS = (
    LIGHT,
    np.array([0.0, 0.0, 1.0]),  # light || z: degenerate for naive x/y binning
    np.array([0.0, 1.0, 0.0]),
)

TEMPLATES = [
    pytest.param(lambda r: prism_template(5), id="prism"),
    pytest.param(lambda r: random_template(r, 9), id="hull-9"),
    pytest.param(lambda r: random_template(r, 12), id="hull-12"),
]


def mc_sigma(p, n):
    return np.sqrt(max(p * (1.0 - p), 0.25 / n) / n)


@pytest.mark.parametrize("tmpl", TEMPLATES)
@pytest.mark.parametrize("light", LIGHTS, ids=["oblique", "along-z", "along-y"])
def test_engine_matches_reference(rng, device, tmpl, light):
    """The dispatch agrees with the float64 reference for both alpha regimes
    and every light direction, and shadows() is compute()'s S half.  The
    candidate grids are supersets, so skipped pairs multiply by exactly 1."""
    fac = tmpl(rng)
    pos, quat, tid = random_scene(rng, 12, fac)
    alpha = np.where(tid == 1, 0.05, 1.0)
    for a in (None, alpha):
        occ, S = ittyon.compute(pos, quat, fac, light, 2.5, a, device=device)
        occ_r, S_r = ref_scene(pos, quat, fac, light, 2.5, a)
        assert_physics_close(occ, S, occ_r, S_r, s=1e-6)
        S_only = ittyon.shadows(pos, quat, fac, light, 2.5, a, device=device)
        assert np.allclose(S_only, S, atol=1e-6)
        if a is None:  # no alpha is the all-opaque path
            occ1, S1 = ittyon.compute(
                pos, quat, fac, light, 2.5, np.ones(len(pos)), device=device
            )
            assert_physics_close(occ1, S1, occ, S)
    assert occ.shape == S.shape == (len(pos) * fac.T,)


@pytest.mark.parametrize("scene", ["prism-cube", "hull-sphere", "four"])
def test_mixed_templates_match_reference(rng, device, scene):
    """Mixed template lists: polygon occluders, analytic sphere occluders,
    fan replication and slot layout all match the float64 reference."""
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
    g = np.stack(
        np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1
    ).reshape(-1, 3)[:n]
    pitch = 2.3 * max(t.r_b for t in tmpls)
    pos = (g + rng.uniform(0, 0.12, (n, 3))) * pitch
    quat = rng.normal(size=(n, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    alpha = np.where(tid % 2 == 1, 0.3, 1.0)
    occ, S = ittyon.compute(
        pos, quat, tmpls, LIGHT, 2.5, alpha, tindex=tid, device=device
    )
    occ_r, S_r = ref_scene_multi(pos, quat, tid, tmpls, LIGHT, 2.5, alpha)
    assert occ.shape == occ_r.shape and S.shape == S_r.shape
    assert_physics_close(occ, S, occ_r, S_r)


@pytest.mark.parametrize("alpha", [None, 0.05], ids=["opaque", "translucent"])
def test_lone_body_has_no_self_effect(device, alpha):
    """A lone body neither occludes nor shadows itself, at any opacity."""
    fac = cube_template()
    occ, S = ittyon.compute(
        np.zeros((1, 3)),
        np.array([[1.0, 0, 0, 0]]),
        fac,
        LIGHT,
        alpha=None if alpha is None else [alpha],
        device=device,
    )
    assert np.allclose(occ, 0.0, atol=1e-12)
    assert np.allclose(S, 1.0)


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
    """r_b bounds the body about its rotation origin, so a template may sit
    anywhere in its own coordinates: the same world geometry placed through
    a centered template and a far-shifted one shades identically."""
    shift = np.array([5.0, -3.0, 2.0])
    cube = cube_template()
    off = ittyon.extract_facets(cube.v + shift)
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
    assert_physics_close(occ_c, S_c, occ_o, S_o)
    assert occ_c.max() > 0.05 and S_c.min() < 1.0  # bodies really interact


def test_shadow_geometry_hand_case(device):
    """Cube A at the origin, cube B up and to the side, light along +z:
    exactly the facets whose shadow ray hits B are blocked, and every
    triangle of a blocked facet is blocked (the fan shares its sample)."""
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
    assert S[0, key[(0, 0, -1)]] == 0.0
    assert S[0, key[(1, 0, 0)]] == 0.0
    assert S[0, key[(0, 1, 0)]] == 0.0
    assert S[0, key[(-1, 0, 0)]] == 1.0  # -x/-y rays pass clear of B
    assert S[0, key[(0, -1, 0)]] == 1.0
    assert (S[1] == 1.0).all()  # B is the topmost body


@pytest.mark.parametrize("tmpl", TEMPLATES)
def test_fan_shades_uniformly(rng, device, tmpl):
    """Every triangle slot of a facet carries the facet's own (occ, S):
    coplanar simplices never shade differently."""
    fac = tmpl(rng)
    pos, quat, _ = random_scene(rng, 8, fac)
    occ, S = ittyon.compute(pos, quat, fac, LIGHT, device=device)
    assert (occ > 0).any() and (S == 0).any()  # varying values to share
    for arr in (occ, S):
        slots = arr.reshape(len(pos), fac.T)
        facet_vals = slots[:, fac.tri_base]
        assert np.allclose(slots, facet_vals[:, fac.tri_facet], atol=1e-12)


def test_larger_cutoff_never_darkens_less(rng, device):
    """occ is monotone in d_cut: more occluders can only occlude more."""
    fac = prism_template(5)
    pos, quat, _ = random_scene(rng, 8, fac)
    occ2, _ = ittyon.compute(pos, quat, fac, LIGHT, 1.0, device=device)
    occ8, _ = ittyon.compute(pos, quat, fac, LIGHT, 8.0, device=device)
    assert (occ8 >= occ2 - 1e-6).all()


def test_union_bounds_and_over_occlusion(rng, device):
    """Against exact-union MC on a dense cluster: the union stays below the
    clamped sum, the product rule stays within [max term, clamped sum], and
    the pack over-occludes on average."""
    r = np.random.default_rng(42)  # deterministic dense-cluster scene
    fac = random_template(r, 8)
    pos, quat, _ = random_scene(r, 6, fac)
    occ_g, _ = ittyon.compute(pos, quat, fac, LIGHT, 6.0, device=device)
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
