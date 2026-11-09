"""Body geometry: a convex template -> coplanar facets -> a flat-shaded soup.

Bodies are translated + rotated (quaternion w, x, y, z; body -> world, via
rowan) copies of ONE convex template.  Occlusion and shadows are evaluated
per FACET (flat shading): the hull's triangles are merged into coplanar
convex polygons (a pentagonal prism's 16 triangles become 7 facets), each
with an outward normal, plane offset and centroid -- the shaded point.
A triangulated sphere simply has no coplanar neighbours and stays K = T
facets of E = 3 corners.

Multi-template scenes (planned, see the README's Scope) will hang off this
type: the kernel's slot indexing assumes one K (slot = body * K + facet),
and per-template tables would carry their own K_t / E_t strides and
r_b / d_cut -- the AO cost grows roughly quadratically in the occluder
facet count, which is why facets (not triangles) shade: a triangle-based
template measured 2.8x the dispatch cost.
"""

from dataclasses import dataclass, field

import numpy as np
import rowan
from coxeter.shapes import ConvexPolyhedron
from numpy.typing import ArrayLike
from scipy.spatial import ConvexHull


@dataclass
class Facets:
    """Coplanar facets of ONE convex template, body-local: verts (K, E, 3)
    polygons padded with vertex 0 beyond count[k] (E = max count), normal /
    offset the facet planes, centroid (K, 3) the polygon vertex mean (the
    AO/shadow sample point), v the template vertices, faces its outward fan
    triangles, tri_facet their facet indices, r_b the cull radius."""

    verts: np.ndarray  # (K, E, 3) CCW-from-outside polygons, vertex-0 padded
    count: np.ndarray  # (K,) corner counts
    normal: np.ndarray  # (K, 3) unit outward facet normals
    offset: np.ndarray  # (K,) plane supports n . v
    centroid: np.ndarray  # (K, 3) polygon vertex means (shade sample points)
    v: np.ndarray  # (P, 3) the template vertices as given
    faces: np.ndarray  # (T, 3) outward fan triangles indexing v
    tri_facet: np.ndarray  # (T,) the facet each triangle belongs to
    r_b: float  # template circumradius (the per-body cull radius)

    K: int = field(init=False)  # facet count
    E: int = field(init=False)  # max corners per facet

    def __post_init__(self):
        self.K, self.E = self.verts.shape[:2]


def extract_facets(tmpl_v: ArrayLike) -> Facets:
    """Hull the template vertices and merge coplanar hull triangles into
    convex facets (coxeter's ConvexPolyhedron: unit outward normals,
    polygons wound counter-clockwise seen from OUTSIDE the body, exactly
    coplanar triangles merged; vertices interior to the hull are ignored).
    Front-facing polygons so wound evaluate negative in the Lambert
    projected-solid-angle sum, which the occlusion formula negates."""
    v = np.asarray(tmpl_v, np.float64)
    hull_ids = np.sort(ConvexHull(v).vertices)  # coxeter takes hull points only
    poly = ConvexPolyhedron(v[hull_ids])
    eq = poly.equations  # (K, 4): unit outward normal and d, n . x + d = 0
    # a deterministic facet order (lexicographic in the plane), so scenes
    # render identically across hull implementations
    order = np.lexsort((eq[:, 3], eq[:, 2], eq[:, 1], eq[:, 0]))
    eq = eq[order]
    faces = [hull_ids[np.asarray(poly.faces[k])] for k in order]
    count = np.array([len(f) for f in faces], np.int64)
    K, E = len(faces), int(count.max())
    pad = np.empty((K, E, 3))
    for k, f in enumerate(faces):  # pad short polygons with their vertex 0
        pad[k, : count[k]] = v[f]
        pad[k, count[k] :] = v[f[0]]
    tri = np.concatenate(  # the fan (0, i, i+1) of every convex polygon
        [np.stack([np.full(len(f) - 2, f[0]), f[1:-1], f[2:]], 1) for f in faces]
    ).astype(np.int64)
    return Facets(
        pad,
        count,
        eq[:, :3],  # unit outward normals
        -eq[:, 3],  # plane supports (n . x + d = 0 -> -d)
        np.array([v[f].mean(0) for f in faces]),
        v,
        tri,
        np.repeat(np.arange(K, dtype=np.int64), count - 2),
        float(np.linalg.norm(v - v.mean(0), axis=1).max()),
    )


# interleaved vertex layout, 52 B: position, flat normal, color, facet slot,
# opacity (1 = opaque; < 1 enables the translucent path) and
# the corner's facet-plane (u, v) (body-local, rigid under the body transform)
SOUP_DTYPE = np.dtype(
    [
        ("p", "<f4", (3,)),
        ("n", "<f4", (3,)),
        ("c", "<f4", (3,)),
        ("fslot", "<u4"),
        ("a", "<f4"),
        ("uv", "<f4", (2,)),
    ]
)


def _basis(n):
    """Orthonormal in-plane basis rows (e1, e2) with e1 x e2 = n."""
    e1 = np.cross(n, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 1e-8:
        e1 = np.array([1.0, 0.0, 0.0])
    return np.stack([e1 / np.linalg.norm(e1), np.cross(n, e1)])


def facet_corner_uv(fac: Facets) -> np.ndarray:
    """Facet-plane (u, v) of each soup corner (3T, 2), in the facet's own
    basis about its centroid: interpolating it across a triangle gives the
    exact body-local plane coordinate of the shaded point."""
    uv = np.zeros((3 * len(fac.faces), 2))
    ci = np.arange(3)
    for k in range(fac.K):
        m = np.flatnonzero(fac.tri_facet == k)
        uv[(m[:, None] * 3 + ci).ravel()] = (
            (fac.v[fac.faces[m]] - fac.centroid[k]) @ _basis(fac.normal[k]).T
        ).reshape(-1, 2)
    return uv


def facet_edge_table(fac: Facets) -> np.ndarray:
    """The template facets' edge lines for the raster's facet outlines:
    per facet E_max rows of (nx, ny, support, -) -- the unit INWARD in-plane
    normal and support n.vertex of each polygon edge -- padding slots
    carrying support = -1e30 (the shader strides by E_max; short tables
    would read garbage).  Flat float32 (K * E_max * 4,) for the storage
    buffer.  Rigid facet-plane coordinates: distances in (u, v) are world
    distances on the facet, and the shader's screen gradient of the
    interpolated uv turns them into exact perpendicular pixel distances."""
    et = np.full((fac.K, fac.E, 4), -1e30, np.float32)
    for k in range(fac.K):
        P = (fac.verts[k, : fac.count[k]] - fac.centroid[k]) @ _basis(fac.normal[k]).T
        d = np.roll(P, -1, 0) - P  # CCW polygon edges
        nn = np.stack([d[:, 1], -d[:, 0]], 1) / np.linalg.norm(d, axis=1, keepdims=True)
        nn[np.einsum("ij,ij->i", nn, P.mean(0) - P) < 0] *= -1  # point inward
        et[k, : fac.count[k], :2] = nn
        et[k, : fac.count[k], 2] = np.einsum("ij,ij->i", nn, P)
    return et.ravel()


def build_soup(
    pos: ArrayLike,
    quat: ArrayLike,
    tindex: ArrayLike,
    facets: Facets,
    colors: ArrayLike,
    alphas: ArrayLike | None = None,
) -> np.ndarray:
    """Flat-shaded triangle soup; tindex picks each body's color and opacity.
    Vertex normals are the template facet normals (the planes the AO kernel
    shades); every vertex carries its facet SLOT (body * K + facet), the
    index the raster uses to look up its AO/shadow result, and its body's
    opacity alpha in [0, 1] (1 = opaque; `alphas` is per-type like `colors`,
    None = all opaque).  The one-alpha principle: the soup
    alpha drives both the display blend and, as `compute`'s per-body alpha,
    the AO/shadow physics."""
    pos = np.asarray(pos, np.float64)
    tindex = np.asarray(tindex, np.int64)
    # unit quaternions (w, x, y, z), body -> world: R @ v_body
    R = rowan.to_matrix(rowan.normalize(np.asarray(quat, np.float64)))
    corners = (
        np.einsum("nij,fkj->nfki", R, facets.v[facets.faces]) + pos[:, None, None, :]
    ).reshape(-1, 3)
    soup = np.zeros(len(corners), SOUP_DTYPE)
    soup["p"] = corners
    soup["n"] = np.repeat(
        np.einsum("nij,fj->nfi", R, facets.normal[facets.tri_facet]).reshape(-1, 3),
        3,
        axis=0,
    )
    soup["c"] = np.repeat(
        np.asarray(colors, np.float64).reshape(-1, 3)[tindex],
        3 * len(facets.faces),
        axis=0,
    )
    soup["fslot"] = np.repeat(
        (np.arange(len(pos))[:, None] * facets.K + facets.tri_facet[None, :]).ravel(), 3
    )
    alphas = np.ones(len(colors)) if alphas is None else np.asarray(alphas, np.float64)
    if len(alphas) != len(colors):
        raise ValueError(
            f"alphas needs one entry per color/type ({len(colors)}), got {len(alphas)}"
        )
    soup["a"] = np.repeat(np.clip(alphas[tindex], 0.0, 1.0), 3 * len(facets.faces))
    # per-corner plane coords: identical for every body (uv is body-local),
    # tiled along the body axis to match the body-major corner order above
    soup["uv"] = np.tile(facet_corner_uv(facets), (len(pos), 1))
    return soup
