"""geometry.extract_facets: hull -> coplanar convex facets."""

import numpy as np
import pytest
from scipy.spatial import ConvexHull

import ittyon
from conftest import cube_template, prism_template, random_template

CASES = [
    pytest.param(lambda r: cube_template(), id="cube"),
    pytest.param(lambda r: prism_template(5), id="pentagonal-prism"),
    pytest.param(lambda r: prism_template(7, r=0.7, h=0.3), id="heptagonal-prism"),
    pytest.param(lambda r: random_template(r, 9), id="random-hull-9"),
    pytest.param(lambda r: random_template(r, 12), id="random-hull-12"),
]


@pytest.mark.parametrize("make", CASES)
def test_facets_partition_and_are_convex(rng, make):
    fac = make(rng)
    v = fac.v
    assert len(np.unique(fac.tri_facet)) == fac.K  # every facet represented
    for k in range(fac.K):
        poly = fac.verts[k, : fac.count[k]]
        assert fac.count[k] >= 3
        # planar polygon on its facet plane, unit outward normal
        assert np.allclose(poly @ fac.normal[k], fac.offset[k], atol=1e-9)
        assert abs(np.linalg.norm(fac.normal[k]) - 1.0) < 1e-12
        assert fac.normal[k] @ (fac.centroid[k] - v.mean(0)) > 0
        # convex and wound CCW seen from outside (edge crosses one-signed)
        e = np.diff(np.vstack([poly, poly[:1]]), axis=0)
        assert (np.cross(e[:-1], e[1:]) @ fac.normal[k]).min() > -1e-12
        assert (fac.verts[k, fac.count[k] :] == fac.verts[k, 0]).all()  # padding


@pytest.mark.parametrize("make", CASES)
def test_facet_area_equals_hull_surface_area(rng, make):
    fac = make(rng)
    area = sum(
        0.5 * np.linalg.norm(np.cross(p - p[0], np.roll(p, -1, 0) - p[0]), axis=1).sum()
        for p in [fac.verts[k, : fac.count[k]] for k in range(fac.K)]
    )
    assert area == pytest.approx(ConvexHull(fac.v).area, rel=1e-9)


@pytest.mark.parametrize("make", CASES)
def test_triangle_view_of_the_template(rng, make):
    """The derived triangle arrays: the fan tiles every facet exactly (same
    total area), each triangle lies on its parent facet's plane with the
    facet's unit normal, and the centroids are the vertex means."""
    fac = make(rng)
    tri = fac.v[fac.faces]
    assert fac.T == int((fac.count - 2).sum())  # the fans of the K facets
    assert np.allclose(fac.tri_centroid, tri.mean(1), atol=1e-15)
    assert np.allclose(np.linalg.norm(fac.tri_normal, axis=1), 1.0, atol=1e-12)
    facet_area = sum(
        0.5 * np.linalg.norm(np.cross(p - p[0], np.roll(p, -1, 0) - p[0]), axis=1).sum()
        for p in [fac.verts[k, : fac.count[k]] for k in range(fac.K)]
    )
    fan_area = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    ).sum()
    assert fan_area == pytest.approx(facet_area, rel=1e-12)
    for t in range(fac.T):  # on the parent plane, outward normal
        k = fac.tri_facet[t]
        assert np.allclose(tri[t] @ fac.tri_normal[t], fac.tri_offset[t], atol=1e-9)
        assert np.allclose(fac.tri_normal[t], fac.normal[k], atol=1e-12)
        assert fac.tri_offset[t] == pytest.approx(fac.offset[k], abs=1e-12)
        # CCW from outside: the fan triangle's own normal points outward
        n_t = np.cross(tri[t, 1] - tri[t, 0], tri[t, 2] - tri[t, 0])
        assert (n_t @ fac.tri_normal[t]) > 0


def test_known_shapes():
    cube = cube_template()
    assert cube.K == 6 and (cube.count == 4).all()
    assert sorted(np.round(cube.offset, 9)) == [0.5] * 6
    axes = {
        (s * a, s * b, s * c)
        for s in (-1, 1)
        for a, b, c in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    }
    assert {tuple(n) for n in np.round(cube.normal, 9)} <= axes
    assert cube.r_b == pytest.approx(np.sqrt(3) / 2)
    pent = prism_template(5)
    assert pent.K == 7  # 2 pentagons + 5 rectangles
    assert sorted(pent.count.tolist()) == [4] * 5 + [5] * 2

