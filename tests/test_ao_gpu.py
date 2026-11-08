"""The WGSL engine: vs the NumPy reference, vs Monte-Carlo unions, and its
exact invariants (ported AO.md 9.6 + the M3 acceptance criteria)."""
import numpy as np
import pytest

import ovmini as om
from conftest import (cube_template, mc_union, prism_template, random_scene,
                      random_template, ref_pair_terms, ref_scene)

RAYS = 60_000
SIGMA = 4.0
LIGHT = np.array([0.3, -0.2, 0.927])       # arbitrary oblique unit light


def mc_sigma(p, n):
    return np.sqrt(max(p * (1.0 - p), 0.25 / n) / n)


@pytest.mark.parametrize('tmpl', [lambda r: prism_template(5),
                                  lambda r: random_template(r, 9),
                                  lambda r: random_template(r, 12)])
def test_matches_numpy_reference(rng, device, tmpl):
    """GPU vs the float64 reference on random dense scenes: the rendered
    quantity (accessibility) agrees far below 8-bit resolution, exactly for
    the binary shadow decisions."""
    fac = tmpl(rng)
    pos, quat, _ = random_scene(rng, 10, fac)
    occ_g, S_g = om.compute(pos, quat, fac, LIGHT, 2.5, device=device)
    occ_n, S_n = ref_scene(pos, quat, fac, LIGHT, 2.5)
    acc = np.abs((1 - np.clip(occ_g, 0, 1)) - (1 - np.clip(occ_n, 0, 1))).max()
    assert acc < 1e-4
    assert (S_g == S_n).all()
    assert (occ_g >= -1e-6).all() and (occ_g <= 1 + 1e-6).all()


def test_lone_body_has_no_self_occlusion(device):
    """A lone body neither occludes nor shadows itself (the strict front test
    and the j != i skip)."""
    occ, S = om.compute(np.zeros((1, 3)), np.array([[1.0, 0, 0, 0]]),
                        cube_template(), LIGHT, device=device)
    assert occ == pytest.approx(np.zeros(6), abs=1e-12)
    assert (S == 1.0).all()


def test_shadow_geometry_hand_case(device):
    """Cube A at the origin, cube B up and to the side, light along +z:
    exactly the facets whose shadow ray hits B are blocked (a ray grazing
    the closed body's boundary face counts as blocked)."""
    fac = cube_template()
    pos = np.array([[0.0, 0, 0], [0.3, 0.3, 2.0]])
    _, S = om.compute(pos, np.array([[1.0, 0, 0, 0]] * 2), fac,
                      np.array([0.0, 0.0, 1.0]), device=device)
    S = S.reshape(2, fac.K)
    key = {tuple(np.round(n, 6)): k for k, n in enumerate(fac.normal)}
    assert S[0, key[(0, 0, 1)]] == 0.0       # top/bottom/+x/+y rays hit B
    assert S[0, key[(0, 0, -1)]] == 0.0      # (their vertical lines pass
    assert S[0, key[(1, 0, 0)]] == 0.0       #  within half a unit of its
    assert S[0, key[(0, 1, 0)]] == 0.0       #  center in x-y)
    assert S[0, key[(-1, 0, 0)]] == 1.0      # -x/-y rays pass clear of B
    assert S[0, key[(0, -1, 0)]] == 1.0
    assert (S[1] == 1.0).all()               # B is the topmost body


def test_larger_cutoff_never_darkens_less(rng, device):
    """occ is monotone in d_cut: more occluders can only occlude more."""
    fac = prism_template(5)
    pos, quat, _ = random_scene(rng, 8, fac)
    occ2, _ = om.compute(pos, quat, fac, LIGHT, 1.0, device=device)
    occ8, _ = om.compute(pos, quat, fac, LIGHT, 8.0, device=device)
    assert (occ8 >= occ2 - 1e-6).all()


def test_union_bounds_and_over_occlusion(rng, device):
    """Against exact-union MC on a dense cluster (AO.md 9.6): the union stays
    below the clamped sum (Kontkanen & Laine), the product rule stays within
    [max term, clamped sum], and the pack over-occludes on average."""
    r = np.random.default_rng(42)      # deterministic dense-cluster scene
    fac = random_template(r, 8)
    pos, quat, _ = random_scene(r, 6, fac)
    occ_g, _ = om.compute(pos, quat, fac, LIGHT, 6.0, device=device)
    R = om.quat_to_matrix(quat)
    terms = ref_pair_terms(pos, quat, fac, 6.0)
    all_pts = np.array([pos[i] + R[i] @ fac.centroid[k]
                        for i in range(len(pos)) for k in range(fac.K)])
    all_nrm = np.array([R[i] @ fac.normal[k]
                        for i in range(len(pos)) for k in range(fac.K)])
    sel = r.choice(len(terms), size=min(12, len(terms)), replace=False)
    owner = np.arange(len(terms)) // fac.K
    union = mc_union(pos, quat, fac, all_pts[sel], all_nrm[sel], RAYS, r,
                     owner[sel])
    err = []
    for q, i in enumerate(sel):
        t = np.array(terms[i])
        lo, hi = t.max(), min(1.0, t.sum())
        assert union[q] <= hi + SIGMA * mc_sigma(union[q], RAYS)  # union bound
        assert lo - 1e-6 <= occ_g[i] <= hi + 1e-6       # product in [max, sum]
        err.append(hi - union[q])
    assert np.mean(err) > 0        # clamped sum errs dark in tight gaps


def test_sparse_scene_matches_union_mc(rng, device):
    """With a single dominant occluder the analytic value IS the exact union:
    direct MC ground truth for the engine (AO.md 9.6, sparse case)."""
    fac = cube_template()
    quat = np.array([[1.0, 0, 0, 0], [0.9, 0.1, 0.1, 0.1]])
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    pos = np.array([[0.0, 0, 0], [2.6, 0, 0.3]])
    occ_g, _ = om.compute(pos, quat, fac, LIGHT, 6.0, device=device)
    R = om.quat_to_matrix(quat)
    pts = np.array([pos[0] + R[0] @ fac.centroid[k] for k in range(fac.K)])
    nrm = np.array([R[0] @ fac.normal[k] for k in range(fac.K)])
    union = mc_union(pos, quat, fac, pts, nrm, RAYS, rng,
                     owner=np.zeros(fac.K, int))       # all points on body 0
    away = tuple(np.round(fac.normal[np.argmax(
        fac.normal @ np.array([-1.0, 0, 0]))], 6))    # the most -x facet
    for k in range(fac.K):
        if tuple(np.round(fac.normal[k], 6)) == away:  # body 1 is fully +x:
            assert occ_g[k] == pytest.approx(0.0, abs=1e-6)  # below horizon
        else:
            assert occ_g[k] == pytest.approx(union[k],
                                             abs=SIGMA * mc_sigma(union[k], RAYS) + 5e-3)
