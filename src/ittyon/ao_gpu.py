"""Exact analytic ambient occlusion + key-light shadows as GPU dispatches,
for MIXED scenes of convex polyhedra and analytic spheres.

Polyhedra flat-shade: one thread per (body, facet) sample point in
`facet_pass`, the facet's (occ, S) replicated across its fan's triangle
slots (the polygon engine's contract, unchanged).  Spheres have no facets
and no slots (T = 0): their AO/shadows are evaluated PER FRAGMENT in
raster.wgsl, at each sphere fragment's exact hit point, using the pair
steps shared from pairs.wgsl (SPHERES.md C/F) -- on a sphere every
surface point has its own shade.  Per pair, the
occluder branch picks the exact closed form: the horizon-clipped cap
E13/E14 for a sphere (never meshed), the clipped Lambert triangle fan for
a polyhedron (a fan sums to its polygon); the shadow test picks the exact
quadratic E25 or the triangle-plane slab test.  Occluders cull at their
OWN bound d_cut_d * 2 r_j (E20: occ_j < (r_j/d)^2); the neighbor grids
query at the scene maxima -- a superset, so every result stays exact
(neighbors.wgsl is unchanged and template-agnostic).  The multi-occluder
product rule and its [max term, clamped sum] bracket are Kontkanen &
Laine 2005, "Ambient Occlusion Fields", sec. 4.3.  `shadows` runs the
facet dispatch with the occlusion half skipped (occ is light-independent;
S follows OVITO's camera-locked key light).  Validation: the float64
reference and Monte-Carlo unions in tests/conftest.py; timings with
`bench/ao_neighbors.py`.

The two consumers need different QUERIES, and that is the whole of the
sphere path's cost model.  A facet dispatch has one thread per facet, so
walking the 3D AO cell block (`ao_scan`) is cheap; a sphere fragment is one
thread per PIXEL -- millions of them -- and the same walk re-derives the
same ~1000-body block for every one, of which only the ~150 bodies inside
the pair cull can contribute.  So `PixelScene` also RESOLVES the block walk
once per BODY into a compact CSR list (`_ao_candidates`, bindings 10-11,
`ao_body_scan` in neighbors.wgsl): the same bodies in the walk's own order,
with every candidate that is provably a factor of exactly 1.0 dropped.  It
is light-independent (built once, on the first sphere draw) and bit-exact
(skipping a 1.0 multiply changes nothing; the order is the walk's).  The
shadow half still queries the 2D light-plane grid per fragment: its block
is 7x7 cells holding a handful of bodies, so a per-body list would be a
wider superset of something already cheap.  `set_light` therefore stays a
~0.3 ms uniform+grid rewrite -- the live view's per-frame cost is the
counters, not the tables."""

import numpy as np
import rowan
import wgpu
from numpy.typing import ArrayLike

from .geometry import Facets, Sphere, _basis, scene_templates
from ._layout import _packed
from .render import _buf, _entry, get_device, load_wgsl

WGSL = load_wgsl("ao.wgsl")

# grid geometry (measured insensitive within d_cut/1.5..d_cut/3 for AO):
# half the cull radius per AO cell, half a body radius per shadow cell.
AO_CELL_D_CUT = 0.5
SH_CELL_RB = 0.5
CELL_SLACK = 1e-3  # 0.1% on the block half-width, for f32 cell-index jitter

# the WGSL uniform structs as packed dtypes (u32/f32 scalars, vec3s at
# 16-byte alignment; offsets mirror the comments in ao.wgsl/neighbors.wgsl
# and are pinned there by tests/test_shaders.py; _packed lives in _layout
# beside the raster's own Uniforms struct)
_F, _U, _V3, _W3 = np.float32, np.uint32, (np.float32, (3,)), (np.uint32, (3,))


PARAMS = _packed([
    ("n_bodies", _U, 0), ("n_slots", _U, 4), ("n_threads", _U, 8),
    ("n_tris", _U, 12), ("n_facets", _U, 16), ("n_tmpl", _U, 20),
    ("rb_max", _F, 24), ("d_cut_d", _F, 28), ("ao", _U, 32),
    ("light", _V3, 48),
], 64)
GRIDS = _packed([
    ("ao_m", _U, 0), ("ao_lo", _V3, 16), ("ao_c", _F, 28), ("ao_n", _W3, 32),
    ("sh_e1", _V3, 48), ("sh_c", _F, 60), ("sh_e2", _V3, 64),
    ("sh_nx", _U, 76), ("sh_ny", _U, 80), ("sh_m", _U, 84),
    ("sh_lou", _F, 88), ("sh_lov", _F, 92),
], 96)
assert PARAMS.itemsize == 64 and GRIDS.itemsize == 96, (
    PARAMS.itemsize, GRIDS.itemsize
)

_PIPES = {}  # device -> {entry: compute pipeline}: the auto layouts never
# change and a fresh compile costs tens of ms (Metal then caches by source
# hash, so re-creating per call is merely wasteful, not slow)


def _pipeline(device):
    if device not in _PIPES:
        shader = device.create_shader_module(code=WGSL)
        _PIPES[device] = device.create_compute_pipeline(
            layout="auto", compute={"module": shader, "entry_point": "facet_pass"}
        )
    return _PIPES[device]


def _cell_lists(pts, cell, pad):
    """CSR cell list over `pts` (n, d) float64: (lo, dims, starts, ids).

    `lo`/`dims` cover the points grown by `pad + cell`, so query points
    offset from pts by at most `pad` (the facet centroids and the sphere
    surface points sit up to r_b from their body centers, r_b measuring
    the template about its local ORIGIN -- the rotation center) still land
    inside the grid unclamped.  `starts` has prod(dims) + 1 entries; `ids`
    are the point indices sorted by cell, ascending within a cell."""
    d = pts.shape[1]
    lo = pts.min(0) - (pad + cell)
    dims = np.maximum(
        np.ceil((pts.max(0) + (pad + cell) - lo) / cell).astype(np.int64), 1
    )
    ci = np.clip(np.floor((pts - lo) / cell).astype(np.int64), 0, dims - 1)
    lin = np.zeros(len(pts), np.int64)
    for a in range(d):
        lin = lin * dims[a] + ci[:, a]
    order = np.argsort(lin, kind="stable")
    starts = np.zeros(int(np.prod(dims)) + 1, np.uint32)
    starts[1:] = np.cumsum(np.bincount(lin, minlength=int(np.prod(dims))))
    return lo, dims, starts, order.astype(np.uint32)


def _ao_candidates(pos, rad, d_cut, lo, dims, cell_edge):
    """The AO block walk resolved per BODY: (starts, ids), CSR over bodies.

    For body i the candidates are the bodies whose centers lie within
    `d_cut + r_i` of its center: every point of body i is at most r_i from
    that center, so a candidate outside the ball is farther than d_cut from
    EVERY one of its surface points and `occ_by` returns exactly 0.0 there
    -- the packed pair would multiply the product by exactly 1.0.  The list
    is therefore a strict superset of the pairs any of its fragments can
    keep, and dropping the rest changes no bit (ao_gpu's docstring).

    Two properties matter beyond the superset:

    * ORDER.  Within one body the ids come in the CELL WALK's own order --
      cell-major, ascending id inside a cell, exactly the (du, dv, dw) nest
      of `ao_scan` (its linear cell index is monotone in that nest).  The
      product `1 - Π(1 - occ_j)` is not associative, so reproducing the
      walk's order keeps every fragment's f32 product identical to the
      scan's, bit for bit.
    * COST.  One `query_ball_point` over the scene (scipy's k-d tree, no
      grid walk in Python) plus one lexsort: ~48 ms and 1.1 MB at the FCC's
      1 688 bodies (167 candidates on average, 249 at the densest), once per
      scene -- `PixelScene` builds it on the first sphere draw, never per
      frame, and a scene without spheres gets an empty CSR and nothing to
      build.
    """
    from scipy.spatial import cKDTree

    n = len(pos)
    starts = np.zeros(n + 1, np.uint32)
    if not n:
        return starts, np.zeros(0, np.uint32)
    # a conservative radius: the packed f32 query must not lose a candidate
    # the walk's own f32 cell math would have kept
    ball = (d_cut + rad) * (1.0 + CELL_SLACK) + 1e-9
    near = cKDTree(pos).query_ball_point(pos, ball, workers=-1)
    counts = np.fromiter((len(x) for x in near), np.int64, n)
    starts[1:] = np.cumsum(counts)
    if not counts.sum():
        return starts, np.zeros(0, np.uint32)
    ids = np.concatenate([np.asarray(x, np.int64) for x in near])
    body = np.repeat(np.arange(n, dtype=np.int64), counts)
    # the cell each candidate sits in, in the AO grid's own linear order
    ci = np.clip(np.floor((pos - lo) / cell_edge).astype(np.int64), 0, dims - 1)
    lin = (ci[:, 0] * dims[1] + ci[:, 1]) * dims[2] + ci[:, 2]
    order = np.lexsort((ids, lin[ids], body))
    return starts, ids[order].astype(np.uint32)


class PixelScene:
    """One mixed scene on the GPU, bound for the two physics dispatches.

    The geometry buffers (bodies, template tables, the AO grid and the
    per-body AO candidate lists) are built once; `set_light` rewrites only
    the light-dependent tables (the 2D shadow grid and the uniform's
    light) -- the interactive view turns OVITO's camera-locked key light,
    and the per-pixel sphere pass must follow.  `dispatch_facets` is
    `compute`'s half (flat-shading the polyhedra, occlusion optional);
    `pass_buffers` binds the raster's sphere fragments, which run the pair
    physics per pixel themselves (SPHERES.md F)."""

    def __init__(self, pos, quat, templates, tindex, alpha, light,
                 d_cut_diam=3.0, device=None):
        pos = np.asarray(pos, np.float64)
        N = len(pos)
        if N == 0:
            raise ValueError("the scene needs at least one body")
        uniq, type_tmpl = scene_templates(templates, tindex, None)
        tindex = np.zeros(N, np.int64) if tindex is None else np.asarray(tindex, np.int64)
        body_tmpl = type_tmpl[tindex]
        self.n_bodies, self.uniq = N, uniq
        if alpha is None:
            alpha = np.ones(N)
        else:
            alpha = np.asarray(alpha, np.float64).ravel()
            if len(alpha) != N:
                raise ValueError(f"alpha needs one entry per body ({N}), got {len(alpha)}")
            alpha = np.clip(alpha, 0.0, 1.0)
        # the concatenated template tables: polyhedron triangles and facets
        # in uniq order; a sphere contributes a radius and a tag only
        rads = np.array([t.r_b for t in uniq], np.float64)
        is_sph = np.array([isinstance(t, Sphere) for t in uniq], np.float64)
        t_tris = np.array([t.T if isinstance(t, Facets) else 0 for t in uniq], np.int64)
        t_faces = np.array([t.K if isinstance(t, Facets) else 0 for t in uniq], np.int64)
        tri0 = np.concatenate(([0], np.cumsum(t_tris)))  # (P+1,) CSR starts
        fac0 = np.concatenate(([0], np.cumsum(t_faces)))
        names = ("tv", "tn", "to", "fn", "fc", "fan0", "fan1")
        acc = {n: [] for n in names}
        for t in uniq:
            if not isinstance(t, Facets):
                continue
            acc["tv"].append(t.v[t.faces].ravel())       # (T, 3, 3) corners
            acc["tn"].append(t.tri_normal.ravel())       # (T, 3) normals
            acc["to"].append(t.tri_offset)               # (T,) supports
            acc["fn"].append(t.normal.ravel())           # (K, 3) facet normals
            acc["fc"].append(t.centroid.ravel())         # (K, 3) centroids
            acc["fan0"].append(t.tri_base)               # (K,) fan starts
            acc["fan1"].append(np.append(t.tri_base[1:], t.T))  # fan ends
        self.tmpl = np.concatenate(
            [np.concatenate(acc[n]) if acc[n] else np.zeros(0) for n in names]
            + [tri0, fac0, rads, is_sph]
        ).astype(np.float32)
        self.n_tris, self.n_facets = int(tri0[-1]), int(fac0[-1])
        # per-body tables: template ids; slot bases (the polyhedron
        # triangles, in body order); the facet threads (body, gfacet)
        slots_body = t_tris[body_tmpl]
        slot0 = np.concatenate(([0], np.cumsum(slots_body)))[:-1]
        poly = np.flatnonzero(slots_body)
        gfac = np.concatenate(
            [fac0[body_tmpl[b]] + np.arange(t_faces[body_tmpl[b]]) for b in poly]
        ) if len(poly) else np.zeros(0, np.int64)
        tbody = np.repeat(poly, t_faces[body_tmpl[poly]])
        self.n_threads, self.n_slots = int(len(tbody)), int(slots_body.sum())
        R = rowan.to_matrix(rowan.normalize(np.asarray(quat, np.float64)))
        self.bodies = np.concatenate(
            [pos.ravel(), R.ravel(), alpha, body_tmpl, slot0, tbody, gfac]
        ).astype(np.float32)
        # the grids query at the scene MAXIMA (a superset of every body's
        # own cull ball; the per-pair culls are exact)
        self.rb_max = float(rads.max())
        self.d_cut_diam = float(d_cut_diam)
        self.d_cut = d_cut_diam * 2.0 * self.rb_max
        self._pos = pos
        self._rad = rads[body_tmpl]          # per-body cull radius r_i
        self._spheres = bool(is_sph.any())   # any sphere body at all
        self.device = device or get_device()
        self._bufs = {  # the scene geometry, uploaded once
            "bodies": _buf(self.device, self.bodies.tobytes(), wgpu.BufferUsage.STORAGE),
            "tmpl": _buf(self.device, self.tmpl.tobytes(), wgpu.BufferUsage.STORAGE),
        }
        self._binds = {}      # (entry, key) -> bind group
        self.light = None     # set by set_light below (its early-out reads it)
        self._ao_grid = None  # the light-independent AO cell list, built once
        self._ao_cands = None  # the per-body AO candidates, built once
        self.set_light(light)

    # ------------------------------------------------------------ lights
    def set_light(self, light) -> None:
        """Rewrite the light-dependent tables (the 2D shadow grid, the
        uniform's light); the geometry and the AO grid never move.  The
        SAME light returns at once, rebuilding nothing -- the interactive
        view refreshes the tables every frame it navigates, and a 4D drag
        turns the data without turning the camera-locked key light at all
        (≈14 ms of shadow grid at 100 000 bodies, for nothing)."""
        # out of place: the caller keeps its array, so the same-light test
        # below always compares DISTINCT objects (an in-place normalize
        # would make an aliased caller array compare equal to itself)
        light = np.asarray(light, np.float64) / np.linalg.norm(light)
        if self.light is not None and np.array_equal(light, self.light):
            return
        self.light = light
        pos, rb, d_cut = self._pos, self.rb_max, self.d_cut
        ao_cell = AO_CELL_D_CUT * d_cut
        if not ao_cell > 0:  # d_cut 0 culls every occluder; keep a sane cell
            ao_cell = max(rb, 1.0)
        if self._ao_grid is None:  # light-independent: built once, reused
            lo, dims, starts, ids = _cell_lists(pos, ao_cell, rb)
            self._ao_grid = (starts, ids, lo, dims, ao_cell,
                             int(np.floor(d_cut * (1.0 + CELL_SLACK) / ao_cell)) + 1)
        ao_start, ao_body, lo, dims, cell, m = self._ao_grid
        g = np.zeros(1, GRIDS)
        g["ao_lo"], g["ao_c"], g["ao_n"], g["ao_m"] = lo, cell, dims, m
        e1, e2 = _basis(light)  # the light plane's orthonormal basis
        sh_cell = SH_CELL_RB * rb
        sh_pts = np.stack([pos @ e1, pos @ e2], 1)
        sh_lo, sh_n, sh_start, sh_body = _cell_lists(sh_pts, sh_cell, rb)
        g["sh_e1"], g["sh_e2"], g["sh_c"] = e1, e2, sh_cell
        g["sh_nx"], g["sh_ny"] = sh_n[0], sh_n[1]
        g["sh_lou"], g["sh_lov"] = sh_lo[0], sh_lo[1]
        g["sh_m"] = int(np.floor(rb * (1.0 + CELL_SLACK) / sh_cell)) + 1
        p = np.zeros(1, PARAMS)
        (p["n_bodies"], p["n_slots"], p["n_threads"], p["n_tris"],
         p["n_facets"], p["n_tmpl"]) = (
            self.n_bodies, self.n_slots, self.n_threads, self.n_tris,
            self.n_facets, len(self.uniq))
        p["rb_max"], p["d_cut_d"], p["ao"] = self.rb_max, self.d_cut_diam, 1
        p["light"] = light
        self._g, self._p = g, p
        d, q = self.device, self.device.queue
        writes = [
            ("grids", g.tobytes(), wgpu.BufferUsage.UNIFORM),
            ("params", p.tobytes(), wgpu.BufferUsage.UNIFORM),
            ("sh_start", sh_start.tobytes(), wgpu.BufferUsage.STORAGE),
            ("sh_body", sh_body.tobytes(), wgpu.BufferUsage.STORAGE),
            ("ao_start", ao_start.tobytes(), wgpu.BufferUsage.STORAGE),
            ("ao_body", ao_body.tobytes(), wgpu.BufferUsage.STORAGE),
        ]
        for name, data, usage in writes:
            if name not in self._bufs or self._bufs[name].size != len(data):
                # a turned light can resize the projected shadow grid
                self._bufs[name] = _buf(d, data, usage)
            else:
                q.write_buffer(self._bufs[name], 0, data)
        self._binds.clear()  # fresh uniforms; the buffer objects persist

    # ---------------------------------------------------------- bindings
    def facet_bind(self, rbuf):
        """The bind group for `facet_pass` (rbuf = the results buffer)."""
        key = ("facet_pass", rbuf.size)
        if key not in self._binds:
            b = self._bufs
            entries = [
                _entry(1, b["params"]),
                _entry(2, b["bodies"]),
                _entry(3, b["tmpl"]),
                _entry(4, rbuf),
            ] + [
                _entry(5 + i, b[n])
                for i, n in enumerate(
                    ["ao_start", "ao_body", "sh_start", "sh_body", "grids"])
            ]
            self._binds[key] = self.device.create_bind_group(
                layout=_pipeline(self.device).get_bind_group_layout(0),
                entries=entries)
        return self._binds[key]

    def pass_buffers(self):
        """The buffers the raster's sphere fragments bind (pairs.wgsl's
        Params/bodies/tmpl at 1-3, neighbors.wgsl's shadow grid at 7-9 and
        the per-body AO candidates at 10-11)."""
        self._ensure_cands()
        b = self._bufs
        return [(1, b["params"]), (2, b["bodies"]), (3, b["tmpl"]),
                (7, b["sh_start"]), (8, b["sh_body"]), (9, b["grids"]),
                (10, b["ao_cs"]), (11, b["ao_ci"])]

    def _ensure_cands(self):
        """Build the per-body AO candidate CSR on first use (light- and
        frame-independent, so once per scene) and upload it.  `compute`'s
        dispatch -- the polyhedra path -- never asks for it, so a scene
        without sphere fragments pays nothing."""
        if self._ao_cands is not None:
            return
        _, _, lo, dims, cell, _ = self._ao_grid
        if self._spheres:
            cands = _ao_candidates(self._pos, self._rad, self.d_cut, lo, dims, cell)
        else:  # no sphere fragments: an empty CSR (the loop never runs)
            cands = (np.zeros(self.n_bodies + 1, np.uint32), np.zeros(0, np.uint32))
        self._ao_cands = cands
        for name, data in zip(("ao_cs", "ao_ci"), cands):
            self._bufs[name] = _buf(self.device, data.tobytes(),
                                    wgpu.BufferUsage.STORAGE)

    # --------------------------------------------------------- dispatches
    def dispatch_facets(self, enc, rbuf, ao=True):
        """Record the flat-shading dispatch into `enc` (ao=False skips the
        occlusion half: shadows only)."""
        self._p["ao"] = 1 if ao else 0
        self.device.queue.write_buffer(self._bufs["params"], 0, self._p.tobytes())
        cp = enc.begin_compute_pass()
        cp.set_pipeline(_pipeline(self.device))
        cp.set_bind_group(0, self.facet_bind(rbuf))
        cp.dispatch_workgroups((self.n_threads + 127) // 128)
        cp.end()



def compute(
    pos: ArrayLike,
    quat: ArrayLike,
    templates: Facets | Sphere | list,
    light: ArrayLike,
    d_cut_diam: float = 3.0,
    alpha: ArrayLike | None = None,
    tindex: ArrayLike | None = None,
    device=None,
) -> tuple[np.ndarray, np.ndarray]:
    """AO + shadow transmittance for the POLYHEDRON shading slots: pos
    (N, 3), quat (N, 4) (w, x, y, z), one template or one per type (see
    scene_templates; `tindex` selects each body's TYPE, None = one type),
    light = unit vector toward the light, d_cut = d_cut_diam * 2 r_b
    (per OCCLUDER), alpha = per-body opacities in [0, 1] (None = all
    opaque; the one-alpha principle).  Spheres have no slots (they shade
    per pixel): an all-sphere scene returns two empty arrays, and the
    raster takes over (PixelScene).  Each coplanar facet is sampled once
    at its centroid, the value replicated across its fan.  Returns (occ,
    S), flat float64 arrays of length n_slots in the soup's body-major
    triangle-slot order, uniform within every facet."""
    return _dispatch(templates, light, d_cut_diam, alpha, True,
                     pos=pos, quat=quat, tindex=tindex, device=device)


def shadows(
    pos: ArrayLike,
    quat: ArrayLike,
    templates: Facets | Sphere | list,
    light: ArrayLike,
    d_cut_diam: float = 3.0,
    alpha: ArrayLike | None = None,
    tindex: ArrayLike | None = None,
    device=None,
) -> np.ndarray:
    """Shadow transmittance only (S, in compute's order and sense): occ is
    light-independent, so an interactive view computes it once and
    refreshes only S as the camera-locked key light turns.  `alpha` and
    `tindex` as in compute."""
    return _dispatch(templates, light, d_cut_diam, alpha, False,
                     pos=pos, quat=quat, tindex=tindex, device=device)[1]


def _dispatch(templates, light, d_cut_diam, alpha, ao, *, pos, quat, tindex, device):
    pos = np.asarray(pos, np.float64)
    N = len(pos)
    if N == 0:  # WebGPU forbids size-0 buffers: no threads, no results
        return np.zeros(0), np.zeros(0)
    if d_cut_diam < 0:
        raise ValueError(f"d_cut_diam must be >= 0, got {d_cut_diam!r}")
    scene = PixelScene(pos, quat, templates, tindex, alpha, light,
                       d_cut_diam, device)
    if scene.n_threads == 0:  # all spheres: the raster shades per pixel
        return np.zeros(0), np.zeros(0)
    device = scene.device
    NS = scene.n_slots
    rbuf = device.create_buffer(  # the results, between the two groups
        size=2 * NS * 4, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
    )
    enc = device.create_command_encoder()
    scene.dispatch_facets(enc, rbuf, ao)
    readbuf = device.create_buffer(
        size=rbuf.size, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ
    )
    enc.copy_buffer_to_buffer(rbuf, 0, readbuf, 0, rbuf.size)
    device.queue.submit([enc.finish()])
    readbuf.map_sync(wgpu.MapMode.READ)
    got = np.frombuffer(readbuf.read_mapped(), np.float32).copy()
    readbuf.unmap()
    return got[:NS].astype(np.float64), got[NS : 2 * NS].astype(np.float64)
