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
and are never meshed.  Capsules (bonds, cell outlines) never enter here
either -- each has its own endpoints, so like the sprites they are a flat
array; and they carry no physics at all, so they are decoration only.
"""

import itertools
from collections.abc import Sequence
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
    triangle planes, r_b the cull radius: the circumradius about the LOCAL
    ORIGIN (the rotation center, bodies being R @ v + pos), which bounds
    every surface point's distance from the body position however far the
    template's own centroid sits off that origin."""

    verts: np.ndarray  # (K, E, 3) CCW-from-outside polygons, vertex-0 padded
    count: np.ndarray  # (K,) corner counts
    normal: np.ndarray  # (K, 3) unit outward facet normals
    offset: np.ndarray  # (K,) plane supports n . v
    centroid: np.ndarray  # (K, 3) polygon vertex means (ink uv origins)
    v: np.ndarray  # (P, 3) the template vertices as given
    faces: np.ndarray  # (T, 3) outward fan triangles indexing v
    tri_facet: np.ndarray  # (T,) the facet each triangle belongs to
    r_b: float  # circumradius about the local origin (the per-body cull radius)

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


@dataclass
class Sphere:
    """An ANALYTIC sphere template of radius r -- never meshed, for any
    pass: occlusion is the exact horizon-clipped cap closed form and the
    shadow the exact quadratic (SPHERES.md E13/E14/E25), the raster draws
    the exact orthographic disk with analytic coverage (E27-E30), and the
    AO/shadows are evaluated per pixel (a sphere has no flat-shaded
    facets: T = 0 shading slots -- every surface point has its own shade).
    A sphere's orientation is physically irrelevant; `r_b = r`."""

    r: float

    def __post_init__(self):
        if not float(self.r) > 0.0:
            raise ValueError(f"the sphere radius must be > 0, got {self.r!r}")

    @property
    def r_b(self) -> float:
        return float(self.r)

    @property
    def K(self) -> int:  # no facets, no fans -- nothing to flat-shade
        return 0

    @property
    def T(self) -> int:  # no shading slots -- spheres shade per pixel
        return 0


Template = (Facets, Sphere)


def sphere(r: float) -> Sphere:
    """An analytic sphere template of radius r (SPHERES.md: never meshed --
    exact clipped-cap occlusion, exact quadratic shadows, exact
    rasterization; orientation-independent, T = 0 shading slots)."""
    return Sphere(r)


def scale_template(t: "Facets | Sphere", s: float) -> "Facets | Sphere":
    """`t` grown (or shrunk) by the factor `s` about its LOCAL ORIGIN -- the
    rotation center, so a body at `pos` keeps its center: every surface
    point moves along its own ray from the origin.  A scaled copy is again
    one congruent template (its bodies one family), so the exact pair
    physics needs no kernel changes: a Facets keeps its combinatorics
    (faces, corner counts, unit normals -- offsets, centroids and r_b
    scale) and a Sphere becomes `sphere(r * s)`; scaling is exact, not a
    re-hull, though the two agree (tests assert it field for field).  This
    is the whole mechanism behind per-BODY scale: split the bodies into
    (template, scale) groups, one such copy each, and the scene stays
    congruent-body exact at every size."""
    s = float(s)
    if not s > 0.0 or not np.isfinite(s):
        raise ValueError(f"the scale factor must be a finite > 0 number, got {s!r}")
    if isinstance(t, Sphere):
        return Sphere(t.r * s)
    if isinstance(t, Facets):
        return Facets(
            t.verts * s,
            t.count,
            t.normal,  # unit normals: unchanged by a similarity about the origin
            t.offset * s,
            t.centroid * s,
            t.v * s,
            t.faces,
            t.tri_facet,
            t.r_b * s,
        )
    raise TypeError(f"templates are Facets or Sphere, got {t!r}")


def scene_templates(templates, tindex=None, n_types=None):
    """Normalize a scene's template argument: (uniq, type_tmpl).

    `templates` is ONE Facets/Sphere (every body uses it -- the classic
    single-template scene) or a sequence with ONE ENTRY PER TYPE (body b
    uses templates[tindex[b]]; several types may share one object -- it is
    uploaded once).  Returns the unique templates in first-use order and
    each type's index into them; the caller maps bodies through
    type_tmpl[tindex]."""
    if isinstance(templates, Template):
        n_types = n_types or (1 if tindex is None or not len(tindex) else int(np.max(tindex)) + 1)
        uniq, type_tmpl = [templates], np.zeros(n_types, np.int64)
    else:
        seq = list(templates)
        if not seq:
            raise ValueError("the scene needs at least one template")
        if n_types is None:  # a list IS the per-type mapping
            n_types = len(seq)
        if len(seq) != n_types:
            raise ValueError(
                f"one template per type ({n_types}), got {len(seq)}"
            )
        if tindex is not None and len(tindex) and int(np.max(tindex)) >= n_types:
            raise ValueError(
                f"tindex {int(np.max(tindex))} exceeds the {n_types} templates"
            )
        uniq, type_tmpl = [], np.empty(len(seq), np.int64)
        for i, t in enumerate(seq):
            if not isinstance(t, Template):
                raise TypeError(f"templates[{i}] is no Facets or Sphere: {t!r}")
            at = next((j for j, u in enumerate(uniq) if u is t), None)
            type_tmpl[i] = len(uniq) if at is None else at  # alias dedup
            if at is None:
                uniq.append(t)
    return uniq, type_tmpl


def extract_facets(tmpl_v: ArrayLike) -> Facets:
    """Hull the template vertices and merge coplanar hull triangles into
    convex facets (coxeter's ConvexPolyhedron: unit outward normals,
    polygons wound counter-clockwise seen from OUTSIDE the body, exactly
    coplanar triangles merged; vertices interior to the hull are ignored).
    Front-facing polygons so wound evaluate negative in the Lambert
    projected-solid-angle sum, which the occlusion formula negates.  The
    template may sit anywhere in its own coordinates: r_b is measured from
    the local origin (the rotation center), so a body placed at pos with
    rotation R stays inside every cull ball and grid pad however far the
    template's centroid sits off that origin."""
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
        # about the LOCAL ORIGIN (the rotation center), not the centroid:
        # bodies are R @ v + pos, so this is what bounds every surface
        # point's distance from the body position -- a template whose
        # centroid sits off the origin stays inside its cull balls
        float(np.linalg.norm(v, axis=1).max()),
    )


def scene_bounds(
    points: ArrayLike | None = None,
    sprites: np.ndarray | None = None,
    capsules: np.ndarray | None = None,
) -> tuple:
    """(corners, center, diag, points, pad) of a scene's bounding box --
    the ONE extent definition, shared by the Viewer's framing and the
    Raster's depth bracket.

    `points` gathers every extreme POINT: the caller's own (a plain
    (n, 3) array -- the soup's vertices; None/empty = none), the sphere
    CENTERS and both capsule ENDPOINTS.  `pad` is how far a surface may
    reach beyond its point (the largest sprite/capsule radius).
    `corners` are the 8 box corners of the points grown by pad, `center`
    the box center and `diag` its diagonal (a Viewer frames on center and
    diag; the depth bracket runs over points and pad)."""
    n_sprites = 0 if sprites is None else len(sprites)
    n_capsules = 0 if capsules is None else len(capsules)
    pts = []
    if points is not None and len(points):
        pts.append(np.asarray(points, np.float64))
    if n_sprites:
        pts.append(np.asarray(sprites["p"], np.float64))
    if n_capsules:
        pts.append(np.vstack([np.asarray(capsules["p0"], np.float64),
                              np.asarray(capsules["p1"], np.float64)]))
    pad = max(
        float(sprites["r"].max()) if n_sprites else 0.0,
        float(capsules["r"].max()) if n_capsules else 0.0,
    )
    if not pts:
        return np.zeros((8, 3)), np.zeros(3), 0.0, np.zeros((0, 3)), pad
    allp = np.vstack(pts)
    lo, hi = allp.min(0) - pad, allp.max(0) + pad
    corners = np.array(
        [
            [x, y, z]
            for x in (lo[0], hi[0])
            for y in (lo[1], hi[1])
            for z in (lo[2], hi[2])
        ]
    )
    return corners, 0.5 * (lo + hi), float(np.linalg.norm(hi - lo)), allp, pad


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


def _facet_uv(fac: Facets, k: int, pts: ArrayLike) -> np.ndarray:
    """`pts` (n, 3) in facet k's OWN basis about its centroid (n, 2):
    the one projection behind both the soup's per-corner (u, v) and the
    ink's edge lines."""
    return (np.asarray(pts, np.float64) - fac.centroid[k]) @ _basis(fac.normal[k]).T


def facet_corner_uv(fac: Facets) -> np.ndarray:
    """Facet-plane (u, v) of each soup corner (3T, 2), in the facet's own
    basis about its centroid: interpolating it across a triangle gives the
    exact body-local plane coordinate of the shaded point."""
    uv = np.zeros((3 * len(fac.faces), 2))
    ci = np.arange(3)
    for k in range(fac.K):
        m = np.flatnonzero(fac.tri_facet == k)
        uv[(m[:, None] * 3 + ci).ravel()] = (
            _facet_uv(fac, k, fac.v[fac.faces[m]])
        ).reshape(-1, 2)
    return uv


def facet_edge_table(fac: Facets, E: int | None = None) -> np.ndarray:
    """Facet-plane edge lines for the raster's facet outlines: per facet
    `E` rows of (nx, ny, support, -) -- the unit INWARD in-plane normal and
    support n.vertex of each polygon edge -- padding slots carrying support
    = -1e30 (the shader strides by E; short tables, and the padding columns
    a template with fewer corners than E adds, would read garbage; the
    shader skips any row whose support is < -1e29).  `E` None is the
    template's own `fac.E`; pass a wider stride to lay several templates'
    tables end to end (one `edge_tab`, the soup's global facet ids already
    running over templates in uniq order).  Flat float32 (K * E * 4,) for
    the storage buffer.  Rigid facet-plane coordinates: distances in (u, v)
    are world distances on the facet, and the shader's screen gradient of
    the interpolated uv turns them into exact perpendicular pixel
    distances."""
    if E is None:
        E = fac.E
    E = int(E)
    if E < fac.E:
        raise ValueError(f"the edge-table stride E must be >= {fac.E}, got {E}")
    et = np.full((fac.K, E, 4), -1e30, np.float32)
    for k in range(fac.K):
        P = _facet_uv(fac, k, fac.verts[k, : fac.count[k]])
        d = np.roll(P, -1, 0) - P  # CCW polygon edges
        nn = np.stack([d[:, 1], -d[:, 0]], 1) / np.linalg.norm(d, axis=1, keepdims=True)
        nn[np.einsum("ij,ij->i", nn, P.mean(0) - P) < 0] *= -1  # point inward
        et[k, : fac.count[k], :2] = nn
        et[k, : fac.count[k], 2] = np.einsum("ij,ij->i", nn, P)
    return et.ravel()


def _scene_arrays(pos, tindex, colors, alphas, templates):
    """The scene inputs `build_soup`/`build_sprites` share, normalized:
    pos (N, 3) float64, tindex (N,) int64, colors (T, 3) float64, alphas
    (T,) float64 clipped to [0, 1] (None = all opaque, one per color and
    type), and the template tables (uniq, body_tmpl) of scene_templates."""
    pos = np.asarray(pos, np.float64)
    tindex = np.asarray(tindex, np.int64)
    colors = np.asarray(colors, np.float64).reshape(-1, 3)
    uniq, type_tmpl = scene_templates(templates, tindex, len(colors))
    if alphas is None:
        alphas = np.ones(len(colors))
    else:
        alphas = np.asarray(alphas, np.float64)
        if len(alphas) != len(colors):
            raise ValueError(
                f"alphas needs one entry per color/type ({len(colors)}), "
                f"got {len(alphas)}"
            )
        alphas = np.clip(alphas, 0.0, 1.0)
    return pos, tindex, colors, alphas, uniq, type_tmpl[tindex]


def build_soup(
    pos: ArrayLike,
    quat: ArrayLike,
    tindex: ArrayLike,
    facets: Facets | Sphere | Sequence,
    colors: ArrayLike,
    alphas: ArrayLike | None = None,
) -> np.ndarray:
    """Flat-shaded triangle soup of the scene's POLYHEDRON bodies (sphere
    bodies contribute no triangles -- they render analytically, see
    build_sprites); tindex picks each body's color, opacity and (when
    `facets` is a sequence) its template.  Vertex normals are the triangle
    normals (the planes the AO kernel shades); every vertex carries its
    triangle SLOT (the index the raster looks up its AO/shadow result
    through -- slot bases run over the polyhedron bodies in body order),
    and its facet's GLOBAL template-facet id for the ink pass.  The
    one-alpha principle: the soup alpha drives both the display blend and,
    as `compute`'s per-body alpha, the AO/shadow physics."""
    pos, tindex, colors, alphas, uniq, body_tmpl = _scene_arrays(
        pos, tindex, colors, alphas, facets
    )
    poly = [(t, u) for u, t in enumerate(uniq) if isinstance(t, Facets)]
    if not poly:
        return np.zeros(0, SOUP_DTYPE)  # all spheres: no triangles at all
    # unit quaternions (w, x, y, z), body -> world: R @ v_body
    R = rowan.to_matrix(rowan.normalize(np.asarray(quat, np.float64)))
    # per-body corner blocks: 3 * T_t corners for each polyhedron body, in
    # body order (spheres leave no gap -- the soup holds only polyhedra)
    t_slots = np.array([t.T if isinstance(t, Facets) else 0 for t in uniq], np.int64)
    sizes = 3 * t_slots[body_tmpl]
    starts = np.concatenate(([0], np.cumsum(sizes)))[:-1]
    slot_base = np.concatenate(([0], np.cumsum(t_slots[body_tmpl])))[:-1]
    soup = np.zeros(int(sizes.sum()), SOUP_DTYPE)
    facet_base = 0  # the ink's global facet ids: polyhedron facets, uniq order
    for fac, u in poly:
        sel = np.flatnonzero(body_tmpl == u)  # bodies of this template
        n_tri = fac.T
        idx = (starts[sel][:, None] + np.arange(3 * n_tri)).ravel()
        corners = (
            np.einsum("nij,fkj->nfki", R[sel], fac.v[fac.faces]) + pos[sel][:, None, None, :]
        ).reshape(-1, 3)
        soup["p"][idx] = corners
        soup["n"][idx] = np.einsum("nij,tj->nti", R[sel], fac.tri_normal).repeat(
            3, axis=1
        ).reshape(-1, 3)
        soup["c"][idx] = np.repeat(colors[tindex[sel]], 3 * n_tri, axis=0)
        soup["slot"][idx] = np.repeat(
            slot_base[sel][:, None] + np.arange(n_tri), 3
        ).ravel()
        soup["a"][idx] = np.repeat(alphas[tindex[sel]], 3 * n_tri)
        soup["uv"][idx] = np.tile(facet_corner_uv(fac), (len(sel), 1))
        soup["facet"][idx] = np.tile(
            np.repeat(fac.tri_facet + facet_base, 3), len(sel)
        )
        facet_base += fac.K
    return soup


# interleaved sprite layout, 40 B: the sphere's world center, radius,
# color, opacity and BODY index (the per-pixel AO/shadow pass needs the
# body it shades, for the j == i self-skip and its alpha)
SPRITE_DTYPE = np.dtype(
    [
        ("p", "<f4", (3,)),
        ("r", "<f4"),
        ("c", "<f4", (3,)),
        ("a", "<f4"),
        ("id", "<u4"),
    ]
)


def build_sprites(
    pos: ArrayLike,
    tindex: ArrayLike,
    templates: Facets | Sphere | Sequence,
    colors: ArrayLike,
    alphas: ArrayLike | None = None,
) -> np.ndarray:
    """The scene's SPHERE bodies as analytic sprites (SPRITE_DTYPE, in body
    order; empty when the scene has none): the raster draws each as the
    exact orthographic disk (never a mesh) and shades it per pixel with
    the exact pair equations (SPHERES.md F).  `tindex`/`colors`/`alphas`
    exactly as build_soup takes them."""
    pos, tindex, colors, alphas, uniq, body_tmpl = _scene_arrays(
        pos, tindex, colors, alphas, templates
    )
    n = sum(int((body_tmpl == ui).sum()) for ui, t in enumerate(uniq)
            if isinstance(t, Sphere))
    sprites = np.zeros(n, SPRITE_DTYPE)
    i = 0  # the sphere bodies, in body order, one block per template
    for ui, tmpl in enumerate(uniq):
        if not isinstance(tmpl, Sphere):
            continue
        sel = np.flatnonzero(body_tmpl == ui)
        s = sprites[i : i + len(sel)]
        s["p"] = pos[sel]
        s["r"] = tmpl.r
        s["c"] = colors[tindex[sel]]
        s["a"] = alphas[tindex[sel]]
        s["id"] = sel  # the BODY index (not the within-template index)
        i += len(sel)
    return sprites


# interleaved capsule layout, 40 B: the two world axis ENDPOINTS, the
# radius and the color.  Capsules are not template copies (each has its
# own endpoints), so like the sprites they are one flat per-instance
# array -- and opaque decoration only: no body id, no physics buffers
CAPSULE_DTYPE = np.dtype(
    [("p0", "<f4", (3,)), ("p1", "<f4", (3,)), ("r", "<f4"), ("c", "<f4", (3,))]
)


def build_capsules(p0, p1, radius, colors) -> np.ndarray:
    """The scene's CAPSULES (spherocylinders) as a flat (M,) array in input
    order: bonds, the simulation cell's outline -- opaque decoration the
    raster draws analytically (the exact orthographic
    ray-spherocylinder hit, never a mesh) at a(p) = S(p) = 1: no AO, no
    shadows, no dispatch, occlusion through the depth test only.  `p0`/`p1`
    the matching (M, 3) endpoints, `radius` a scalar or (M,) (each > 0),
    `colors` one RGB triple or (M, 3)."""
    p0 = np.asarray(p0, np.float64)
    p1 = np.asarray(p1, np.float64)
    if p0.ndim != 2 or p0.shape[-1] != 3 or p1.shape != p0.shape:
        raise ValueError(f"p0/p1 need matching (M, 3) endpoint arrays, "
                         f"got {p0.shape} and {p1.shape}")
    M = len(p0)
    rad = np.asarray(radius, np.float64).reshape(-1)
    colors = np.asarray(colors, np.float64).reshape(-1, 3)
    if len(rad) not in (1, M) or not (rad > 0.0).all():
        raise ValueError(f"radius needs one entry per capsule ({M}) or a "
                         f"scalar, all > 0, got {rad.tolist()}")
    if len(colors) not in (1, M):
        raise ValueError(f"colors needs one RGB triple or one per capsule "
                         f"({M}), got {len(colors)}")
    cap = np.zeros(M, CAPSULE_DTYPE)
    cap["p0"], cap["p1"] = p0, p1
    cap["r"] = np.broadcast_to(rad, (M,))
    cap["c"] = np.broadcast_to(colors, (M, 3))
    return cap


# the default cell-outline radius: this fraction of the space diagonal, so
# the outline keeps its share of the frame at any box size
BOX_RADIUS_FRAC = 0.0015


def box_capsules(box, radius=None, color=(0.0, 0.0, 0.0),
                 center=(0.0, 0.0, 0.0)) -> np.ndarray:
    """The 12 cell edges as capsules: `box` the GSD `configuration/box`
    6-vector [Lx, Ly, Lz, xy, xz, yz] (the spec,
    https://gsd.readthedocs.io/en/v5.0.1/python-module-gsd.hoomd.html) --
    the lattice vectors a1 = (Lx, 0, 0), a2 = (xy Ly, Ly, 0),
    a3 = (xz Lz, yz Lz, Lz), the corners center + (+-a1 +-a2 +-a3)/2
    (corner index bit i set = the + sign of a_{i+1}) and the edges the
    corner pairs differing in exactly one sign.  `radius` None defaults to
    BOX_RADIUS_FRAC times the space diagonal; `center` shifts the cell."""
    box = np.asarray(box, np.float64).reshape(-1)
    if box.shape != (6,) or not (box[:3] > 0.0).all():
        raise ValueError(f"the GSD box is the 6-vector [Lx, Ly, Lz, xy, xz, yz] "
                         f"with positive lengths (a 2D frame carries Lz = 0), "
                         f"got {box}")
    a1 = np.array([box[0], 0.0, 0.0])
    a2 = np.array([box[3] * box[1], box[1], 0.0])
    a3 = np.array([box[4] * box[2], box[5] * box[2], box[2]])
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))[:, ::-1]
    corners = np.asarray(center, np.float64) + signs @ np.array([a1, a2, a3]) / 2.0
    radius = BOX_RADIUS_FRAC * float(np.linalg.norm(a1 + a2 + a3)) \
        if radius is None else float(radius)
    if not radius > 0.0:
        raise ValueError(f"the box-outline radius must be > 0, got {radius!r}")
    edges = [(i, i | (1 << j)) for i in range(8) for j in range(3)
             if not i & (1 << j)]  # the pairs differing in exactly one sign
    return build_capsules(corners[[i for i, _ in edges]],
                          corners[[j for _, j in edges]], radius, color)
