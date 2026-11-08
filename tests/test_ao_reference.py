"""The analytic math (conftest's float64 port of the kernel formulas) against
Monte-Carlo ground truth: polygon PSA, whole-hull occlusion, the closed-
surface PSA identity, and the shadow slab test."""

import numpy as np
import rowan
import pytest

import ovmini as om
from conftest import (
    basis,
    body_occ,
    cosine_hemisphere,
    lambert_psa,
    mc_hit_convex,
    mc_stats,
    prism_template,
    random_template,
    ray_blocked_convex,
    ray_tri_hit,
)

RAYS = 200_000
SIGMA = 4.0


def mc(p, n, poly, rng, rays=RAYS):
    d = cosine_hemisphere(n, rays, rng)
    mc_, sig = mc_stats(ray_tri_hit(p, d, poly))
    return mc_, sig


@pytest.mark.parametrize("seed", range(6))
def test_polygon_psa_vs_monte_carlo(rng, seed):
    """A random triangle above the horizon: -PSA/pi is its cosine-weighted
    occlusion."""
    r = np.random.default_rng(20260207 + seed)
    n, u, v = basis(r.normal(size=3))
    h = r.uniform(0.6, 3.0)  # plane height above p
    ctr = h * n + r.uniform(0.0, 1.5) * h * (
        np.cos(r.uniform(0, 2 * np.pi)) * u + np.sin(r.uniform(0, 2 * np.pi)) * v
    )
    s = r.uniform(0.3, 1.2) * h
    # descending angles: CW seen from +n = CCW seen from outside (the p side)
    poly = np.stack(
        [ctr + s * (np.cos(a) * u + np.sin(a) * v) for a in (4.2, 2.2, 0.0)]
    )
    psa = lambert_psa(poly[None], np.array([3]), np.zeros(3)[None], n[None])[0]
    assert psa < 0, "CCW-from-outside winding must evaluate negative"
    ref, sig = mc(np.zeros(3), n, poly, r)
    assert -psa / np.pi == pytest.approx(ref, abs=SIGMA * sig + 1e-4)


def test_psa_limits(rng):
    """Far-field (a small distant triangle ~ A cos/r^2) and whole-horizon
    (a triangle spanning the horizon ~ PSA = -pi) limits."""
    n, e1, e2 = basis([0.3, -0.2, 0.9])
    poly = np.stack(
        [40.0 * n + 0.1 * (np.cos(a) * e1 + np.sin(a) * e2) for a in (4.2, 2.2, 0.0)]
    )
    psa = lambert_psa(poly[None], np.array([3]), np.zeros(3)[None], n[None])[0]
    area = 0.5 * np.linalg.norm(np.cross(poly[1] - poly[0], poly[2] - poly[0]))
    assert -psa / (area / 1600.0) == pytest.approx(1.0, abs=0.02)
    big = np.array([[-3e4, -3e4, 1.0], [0.0, 6e4, 1.0], [3e4, -3e4, 1.0]])
    psa = lambert_psa(
        big[None], np.array([3]), np.zeros(3)[None], np.array([0.0, 0.0, 1.0])[None]
    )[0]
    assert -psa / np.pi == pytest.approx(1.0, abs=2e-3)


@pytest.mark.parametrize(
    "name,along,lateral",
    [
        ("fully-below", -2.2, 0.7),
        ("fully-above", 2.2, 0.5),
        ("straddling", 0.3, 1.2),
        ("oblique", 1.3, 1.6),
    ],
)
def test_body_occ_vs_monte_carlo(rng, name, along, lateral):
    """A random hull placed around the shaded point."""
    fac = random_template(rng, 9)
    n, u, v = basis([np.sin(0.3), 0.1, np.cos(0.3)])
    c = fac.r_b * (along * n + lateral * (0.6 * u + 0.8 * v))
    Rz = rowan.to_matrix([[np.cos(0.25), 0, 0, np.sin(0.25)]])[0]
    p = np.zeros(3)
    occ = body_occ(Rz.T @ (p - c), Rz.T @ n, fac)
    d = cosine_hemisphere(n, RAYS // 2, rng)
    ref, sig = mc_stats(mc_hit_convex(p, d, fac, Rz, c))
    assert occ == pytest.approx(ref, abs=SIGMA * sig + 1e-3)
    if name == "fully-below":
        assert occ == 0.0


@pytest.mark.parametrize(
    "tmpl", [lambda r: prism_template(5), lambda r: random_template(r, 11)]
)
def test_all_faces_signed_psa_identity(rng, tmpl):
    """The signed PSA over ALL faces of a closed body sums to zero."""
    fac = tmpl(rng)
    worst = 0.0
    for _ in range(4):
        p = rng.normal(size=3)
        p = p / np.linalg.norm(p) * 6.0 * fac.r_b
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        worst = max(
            worst,
            abs(
                sum(
                    lambert_psa(
                        fac.verts[k, : fac.count[k]][None],
                        np.array([fac.count[k]]),
                        p[None],
                        n[None],
                    )[0]
                    for k in range(fac.K)
                )
            ),
        )
    assert worst < 1e-9


def test_slab_blocker_test_vs_brute_force(rng):
    """Shadow slab classification vs Moller-Trumbore over all hull triangles
    : zero mismatches over 40 random configurations."""
    bad = 0
    for _ in range(40):
        fac = random_template(rng, 8)
        p = rng.normal(size=3)
        p = p / np.linalg.norm(p) * rng.uniform(2.5, 6.0) * fac.r_b
        L = rng.normal(size=3)
        L /= np.linalg.norm(L)
        slab = ray_blocked_convex(
            (fac.offset - fac.normal @ p)[None], (fac.normal @ L)[None]
        )[0]
        brute = np.zeros(1, bool)
        for tri in fac.v[fac.faces]:
            brute |= ray_tri_hit(p, L[None], tri)
        bad += slab != brute[0]
    assert bad == 0
