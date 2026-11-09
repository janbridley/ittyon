"""Body geometry: a convex template -> triangles + their parent facets.

Bodies are translated + rotated (quaternion w, x, y, z; body -> world, via
rowan) copies of ONE convex template.  The template is carried as a
TRIANGLE set (the hull facets' outward fans) with each triangle's parent
facet: the occluder/blocker geometry and the soup's shading slots are all
triangles, while flat shading samples ONE point per coplanar facet (its
centroid) and replicates the value across the facet's whole fan -- two fan
triangles of one planar face must never shade differently.  The polygons
themselves (verts/count) feed exactly one pass, the edge ink, which keys
on the original hull facets so a facet's fan subdivision draws no edge of
its own.  The polygons are also what the hull's coplanar merge produces
(a pentagonal prism: 16 triangles in 7 facets); a triangulated sphere
simply has no coplanar neighbours and stays K = T facets of E = 3 corners
(each "fan" one triangle, sampled at its own centroid).

Multi-template scenes (planned, see the README's Scope) hang off this
type: the kernel's slot indexing assumes one T (slot = body * T + tri),
and per-template tables would carry their own T_t strides and r_b / d_cut.
Spheres (also planned) never enter here at all: they shade analytically
and are never meshed.
"""

from dataclasses import dataclass, field

import numpy as np
import rowan
from coxeter.shapes import ConvexPolyhedron
from numpy.typing import ArrayLike
from scipy.spatial import ConvexHull


@dataclass
class Facets:
    """Triangles and parent facets of ONE convex template, body-local:
    verts (K, E, 3) polygons padded with vertex 0 beyond count[k]
    (E = max count) with normal / offset the facet planes and centroid
    (K, 3) the polygon vertex mean (the FLAT-SHADING SAMPLE POINT and the
    ink's plane-coordinate origin); faces (T, 3) the outward fan triangles
    indexing v, tri_facet (T,) their parent facets, and -- derived in
    __post_init__ -- tri_base (K,) the fan starts, tri_centroid (T, 3)
    the triangle vertex means, tri_normal (T, 3) / tri_offset (T,) the
    triangle planes, r_b the cull radius."""

    verts: np.ndarray  # (K, E, 3) CCW-from-outside polygons, vertex-0 padded
    count: np.ndarray  # (K,) corner counts
    normal: np.ndarray  # (K, 3) unit outward facet normals
    offset: np.ndarray  # (K,) plane supports n . v
    centroid: np.ndarray  # (K, 3) polygon vertex means (ink uv origins)
    v: np.ndarray  # (P, 3) the template vertices as given
    faces: np.ndarray  # (T, 3) outward fan triangles indexing v
    tri_facet: np.ndarray  # (T,) the facet each triangle belongs to
    r_b: float  # template circumradius (the per-body cull radius)

    K: int = field(init=False)  # facet count (the ink polygons)
    E: int = field(init=False)  # max corners per facet
    T: int = field(init=False)  # triangle count (the shading slots)

    def __post_init__(self):
        self.K, self.E = self.verts.shape[:2]
        self.T = len(self.faces)
        # the triangle view of the template: each fan triangle's plane is
        # its parent facet's plane (coplanar by construction).  The kernel
        # samples the FACET centroids (ao.wgsl facet_pass) and replicates
        # across the fan; the triangle centroids below are a derived
        # quantity (tests and probes index them)
        self.tri_normal = self.normal[self.tri_facet]
        self.tri_offset = self.offset[self.tri_facet]
        self.tri_centroid = self.v[self.faces].mean(axis=1)
        # the fan of facet k is the contiguous triangle range starting at
        # tri_base[k] (the fans are concatenated in facet order): the
        # kernel writes each facet's shade to its whole fan, so coplanar
        # simplices shade identically (flat shading's contract).  The
        # upload appends T as the CSR sentinel (fan k ends at tri_base[k+1])
        base = np.flatnonzero(np.concatenate(([True], np.diff(self.tri_facet) != 0)))
        if not np.array_equal(self.tri_facet[base], np.arange(self.K)):
            raise ValueError(
                "tri_facet must list each facet's triangles contiguously, in "
                "facet order (the fans' concatenation order)"
            )
        self.tri_base = base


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


# interleaved vertex layout, 56 B: position, flat normal, color, triangle
# slot, opacity (1 = opaque; < 1 enables the translucent path), the
# corner's facet-plane (u, v) (body-local, rigid under the body transform)
# and the corner's TEMPLATE FACET id -- the ink's polygon, the one pass
# that still works in facet coordinates
SOUP_DTYPE = np.dtype(
    [
        ("p", "<f4", (3,)),
        ("n", "<f4", (3,)),
        ("c", "<f4", (3,)),
        ("slot", "<u4"),
        ("a", "<f4"),
        ("uv", "<f4", (2,)),
        ("facet", "<u4"),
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
    Vertex normals are the triangle normals (the planes the AO kernel
    shades); every vertex carries its triangle SLOT (body * T + triangle),
    the index the raster uses to look up its AO/shadow result, its body's
    opacity alpha in [0, 1] (1 = opaque; `alphas` is per-type like `colors`,
    None = all opaque), and its facet's template id for the ink pass.  The
    one-alpha principle: the soup alpha drives both the display blend and,
    as `compute`'s per-body alpha, the AO/shadow physics."""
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
        np.einsum("nij,fj->nfi", R, facets.tri_normal).reshape(-1, 3),
        3,
        axis=0,
    )
    soup["c"] = np.repeat(
        np.asarray(colors, np.float64).reshape(-1, 3)[tindex],
        3 * facets.T,
        axis=0,
    )
    soup["slot"] = np.repeat(
        (np.arange(len(pos))[:, None] * facets.T + np.arange(facets.T)[None, :]).ravel(), 3
    )
    alphas = np.ones(len(colors)) if alphas is None else np.asarray(alphas, np.float64)
    if len(alphas) != len(colors):
        raise ValueError(
            f"alphas needs one entry per color/type ({len(colors)}), got {len(alphas)}"
        )
    soup["a"] = np.repeat(np.clip(alphas[tindex], 0.0, 1.0), 3 * facets.T)
    # per-corner facet coords: identical for every body (uv/facet are
    # body-local), tiled along the body axis to match the body-major corner
    # order above
    soup["uv"] = np.tile(facet_corner_uv(facets), (len(pos), 1))
    soup["facet"] = np.tile(np.repeat(facets.tri_facet, 3), len(pos))
    return soup
