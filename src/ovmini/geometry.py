"""Body geometry: a convex template -> coplanar facets -> a flat-shaded soup.

Bodies are translated + rotated (quaternion w, x, y, z; body -> world)
copies of ONE convex template.  Occlusion and shadows are evaluated per
FACET (flat shading): the hull's triangles are merged into coplanar convex
polygons (a pentagonal prism's 16 triangles become 7 facets), each with an
outward normal, plane offset and centroid — the shaded point.
"""

import numpy as np
from scipy.spatial import ConvexHull


class Facets:
    """Coplanar facets of ONE convex template, body-local: verts (K, E, 3)
    polygons padded with vertex 0 beyond count[k] (E = max count), normal /
    offset the facet planes, centroid (K, 3) the polygon vertex mean (the
    AO/shadow sample point), v the template vertices, faces its outward
    hull triangles, tri_facet their facet indices, r_b the cull radius."""

    def __init__(
        self, verts, count, normal, offset, centroid, v, faces, tri_facet, r_b
    ):
        self.verts, self.count = verts, count
        self.normal, self.offset, self.centroid = normal, offset, centroid
        self.v, self.faces, self.tri_facet = v, faces, tri_facet
        self.r_b = r_b
        self.K, self.E = verts.shape[0], verts.shape[1]


def quat_to_matrix(quat):
    """Unit-quaternion (w, x, y, z) rotation matrices R, v_world = R @ v_body."""
    q = np.asarray(quat, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.empty(q.shape[:-1] + (3, 3), np.float64)
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - w * z)
    m[..., 0, 2] = 2 * (x * z + w * y)
    m[..., 1, 0] = 2 * (x * y + w * z)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - w * x)
    m[..., 2, 0] = 2 * (x * z - w * y)
    m[..., 2, 1] = 2 * (y * z + w * x)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def extract_facets(tmpl_v, coplanar_tol=1e-6):
    """Hull the template vertices and merge coplanar triangles into convex
    facets (scipy's hull does not guarantee winding, slivers are
    dropped).  Facets are wound counter-clockwise seen from OUTSIDE the
    body, so front-facing polygons evaluate negative in the Lambert
    projected-solid-angle sum, which the occlusion formula negates."""
    v = np.asarray(tmpl_v, np.float64)
    tf = ConvexHull(v).simplices.astype(np.int64)
    c = v[tf]
    fn = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    flip = np.einsum("fi,fi->f", fn, c.mean(1) - v.mean(0)) < 0
    tf[flip] = tf[flip][:, ::-1]  # outward winding
    keep = 0.5 * np.linalg.norm(fn, axis=1) > 1e-9  # drop slivers
    tf, tri = tf[keep], v[tf[keep]]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    off = np.einsum("fi,fi->f", fn, tri[:, 0])
    key = np.round(np.concatenate([fn, off[:, None]], 1) / coplanar_tol).astype(
        np.int64
    )
    _, tri_facet = np.unique(key, axis=0, return_inverse=True)
    K = int(tri_facet.max()) + 1
    polys, counts, normals, offsets = [], [], [], []
    for k in range(K):
        m = tri_facet == k
        n = fn[m][0]
        if not (n @ (tri[m].mean((0, 1)) - v.mean(0)) > 0):
            raise ValueError("inward facet normal (hull winding bug?)")
        pts = np.unique(np.round(tri[m].reshape(-1, 3), 9), axis=0)
        e1 = np.cross(n, [0.0, 0.0, 1.0])  # facet basis, e1 x e2 = n
        if np.linalg.norm(e1) < 1e-8:
            e1 = np.array([1.0, 0.0, 0.0])
        e1 = e1 / np.linalg.norm(e1)
        rel = pts - pts.mean(0)
        polys.append(pts[np.argsort(np.arctan2(rel @ np.cross(n, e1), rel @ e1))])
        counts.append(len(pts))  # CCW from outside
        normals.append(n)
        offsets.append(float(n @ pts[0]))
    E = max(counts)
    pad = np.empty((len(polys), E, 3))
    for k, p in enumerate(polys):
        pad[k, : counts[k]] = p
        pad[k, counts[k] :] = p[0]  # harmless duplicates
    r_b = float(np.linalg.norm(v - v.mean(0), axis=1).max())
    cents = np.array([p.mean(0) for p in polys])
    return Facets(
        pad,
        np.array(counts, np.int64),
        np.array(normals),
        np.array(offsets),
        cents,
        v,
        tf,
        tri_facet,
        r_b,
    )


# interleaved vertex layout, 52 B: position, flat normal, color, facet slot,
# opacity (1 = opaque; < 1 enables the TRANSPARENCY.md translucent path) and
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
    """Orthonormal in-plane basis rows (e1, e2) with e1 x e2 = n -- the same
    basis extract_facets sorts its polygons in."""
    e1 = np.cross(n, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 1e-8:
        e1 = np.array([1.0, 0.0, 0.0])
    return np.stack([e1 / np.linalg.norm(e1), np.cross(n, e1)])


def facet_corner_uv(fac):
    """Facet-plane (u, v) of each soup corner (3F, 2), in the facet's own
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


def facet_edge_table(fac):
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


def build_soup(pos, quat, tindex, facets, colors, alphas=None):
    """Flat-shaded triangle soup; tindex picks each body's color and opacity.
    Vertex normals are the template facet normals (the planes the AO kernel
    shades); every vertex carries its facet SLOT (body * K + facet), the
    index the raster uses to look up its AO/shadow result, and its body's
    opacity alpha in [0, 1] (1 = opaque; `alphas` is per-type like `colors`,
    None = all opaque).  The one-alpha principle (TRANSPARENCY.md): the soup
    alpha drives both the display blend and, as `compute`'s per-body alpha,
    the AO/shadow physics."""
    pos = np.asarray(pos, np.float64)
    tindex = np.asarray(tindex, np.int64)
    R = quat_to_matrix(quat)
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
