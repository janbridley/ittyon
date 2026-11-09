"""Exact analytic ambient occlusion + key-light shadows as one GPU dispatch.

Per (body, facet) sample point, in closed form (math and validation in the
README) — no Monte-Carlo: occlusion occ = 1 - prod_j (1 - occ_j) over
occluders within d_cut (each occ_j the Lambert 1760 edge sum of the body's
front TRIANGLES clipped to the shaded point's horizon half-space; a facet
fan's triangles sum to its polygon exactly), and shadow S = 0 iff some
body crosses p + tL, t > 0 (exact slab test over the body's triangle
planes).  Flat shading samples each coplanar facet once, at its centroid,
and the kernel replicates that value to every triangle of the facet's fan
-- the soup's per-triangle slots stay uniform within a planar face.  The
multi-occluder product rule and its [max term, clamped sum] bracket are
Kontkanen & Laine 2005, "Ambient Occlusion Fields", sec. 4.3 (links in the
README).  `shadows` runs the same dispatch with the occlusion half skipped
(occ does not depend on the light; S does, through OVITO's camera-locked
key light).

Neighbor scan: the candidate pairs come from uniform-grid cell lists
(ao.wgsl includes neighbors.wgsl, the query; this module builds the grids)
— one argsort + bincount per grid, ~3 ms and ~1 MB at 13 824 bodies,
supersets of the pairs the kernel's own culls keep, so a skipped candidate
multiplies the products by exactly 1.0 and changes no result.  Correctness
is anchored the way the rest of the engine is: against the float64 NumPy
reference and Monte-Carlo unions (tests/conftest.py), to < 1e-4 on
accessibility (8-bit output resolves ~4e-3) and exactly on every shadow
decision.  Reproduce with `bench/ao_neighbors.py`.
"""

import numpy as np
import rowan
from numpy.typing import ArrayLike

from .geometry import Facets, _basis
from .render import _bind, _buf, get_device, load_wgsl

WGSL = load_wgsl("ao.wgsl")

# grid geometry (measured insensitive within d_cut/1.5..d_cut/3 for AO):
# half the cull radius per AO cell, half a body radius per shadow cell.
AO_CELL_D_CUT = 0.5
SH_CELL_RB = 0.5
CELL_SLACK = 1e-3  # 0.1% on the block half-width, for f32 cell-index jitter

# the two WGSL uniform structs as packed dtypes (u32/f32 scalars, vec3s at
# 16-byte alignment; offsets mirror the comments in ao.wgsl/neighbors.wgsl,
# and the asserts pin the WGSL round-struct-size rule)
_F, _U, _V3, _W3 = np.float32, np.uint32, (np.float32, (3,)), (np.uint32, (3,))


def _packed(fields, itemsize):
    return np.dtype({
        "names": [f[0] for f in fields],
        "formats": [f[1] for f in fields],
        "offsets": [f[2] for f in fields],
        "itemsize": itemsize,
    })


PARAMS = _packed([
    ("n_bodies", _U, 0), ("n_tris", _U, 4), ("n_facets", _U, 8),
    ("rb", _F, 12), ("d_cut", _F, 16),
    ("ao", _U, 20), ("light", _V3, 32),
], 48)
GRIDS = _packed([
    ("ao_m", _U, 0), ("ao_lo", _V3, 16), ("ao_c", _F, 28), ("ao_n", _W3, 32),
    ("sh_e1", _V3, 48), ("sh_c", _F, 60), ("sh_e2", _V3, 64),
    ("sh_nx", _U, 76), ("sh_ny", _U, 80), ("sh_m", _U, 84),
    ("sh_lou", _F, 88), ("sh_lov", _F, 92),
], 96)
assert PARAMS.itemsize == 48 and GRIDS.itemsize == 96, (
    PARAMS.itemsize, GRIDS.itemsize
)

_PIPES = {}  # device -> compute pipeline: the auto layout never changes
# and a fresh compile costs tens of ms (Metal then caches by source hash,
# so re-creating per call is merely wasteful, not slow)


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
    offset from pts by at most `pad` (the facet centroids sit up to r_b
    from their body centers) still land inside the grid unclamped.
    `starts` has prod(dims) + 1 entries; `ids` are the point indices
    sorted by cell, ascending within a cell."""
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


def compute(
    pos: ArrayLike,
    quat: ArrayLike,
    facets: Facets,
    light: ArrayLike,
    d_cut_diam: float = 3.0,
    alpha: ArrayLike | None = None,
    device=None,
) -> tuple[np.ndarray, np.ndarray]:
    """AO + shadow transmittance for the soup's shading slots: pos (N, 3),
    quat (N, 4) (w, x, y, z), the scene's ONE template, light = unit vector
    toward the light, d_cut = d_cut_diam * 2 r_b, alpha = per-body
    opacities in [0, 1] (None = all opaque; the one-alpha principle:
    occluder j weights the occlusion product by alpha_j and shadows by its
    transparency 1 - alpha_j, an alpha >= 1-1e-6 blocker fully blocks).
    Each coplanar facet is sampled once at its centroid and the value
    replicated across its fan.  Returns (occ, S), flat float64 arrays of
    length N*T in body-major triangle-slot order (the slots render_rgba
    looks up per vertex), uniform within every facet."""
    return _dispatch(pos, quat, facets, light, d_cut_diam, alpha, True, device)


def shadows(
    pos: ArrayLike,
    quat: ArrayLike,
    facets: Facets,
    light: ArrayLike,
    d_cut_diam: float = 3.0,
    alpha: ArrayLike | None = None,
    device=None,
) -> np.ndarray:
    """Shadow transmittance only (S, in compute's order and sense): occ is
    light-independent, so an interactive view computes it once and refreshes
    only S as the camera-locked key light turns (the dispatch skips the
    occlusion half).  `alpha` as in compute."""
    return _dispatch(pos, quat, facets, light, d_cut_diam, alpha, False, device)[1]


def _dispatch(pos, quat, facets, light, d_cut_diam, alpha, ao, device):
    import wgpu

    pos = np.asarray(pos, np.float64)
    N = len(pos)
    if N == 0:  # WebGPU forbids size-0 buffers: no threads, no results
        return np.zeros(0), np.zeros(0)
    if d_cut_diam < 0:
        raise ValueError(f"d_cut_diam must be >= 0, got {d_cut_diam!r}")
    if alpha is None:
        alpha = np.ones(N)
    else:
        alpha = np.asarray(alpha, np.float64).ravel()
        if len(alpha) != N:
            raise ValueError(f"alpha needs one entry per body ({N}), got {len(alpha)}")
        alpha = np.clip(alpha, 0.0, 1.0)
    NF = N * facets.K  # one thread per (body, facet) sample point
    NS = N * facets.T  # one result per (body, triangle) shading slot
    r_b, d_cut = facets.r_b, d_cut_diam * 2.0 * facets.r_b
    R = rowan.to_matrix(rowan.normalize(np.asarray(quat, np.float64)))
    bodies = np.concatenate([pos.ravel(), R.ravel(), alpha]).astype(np.float32)
    # the template, TRIANGLE-major (corners and planes -- the one layout
    # the occluder and slab loops walk) plus the facet sample tables: the
    # shading points/normals and the fans they replicate into
    tmpl = np.concatenate(
        [
            facets.v[facets.faces].ravel(),  # (T, 3, 3) triangle corners
            facets.tri_normal.ravel(),  # (T, 3) plane normals
            facets.tri_offset,  # (T,) plane supports
            facets.normal.ravel(),  # (K, 3) facet normals (sample points')
            facets.centroid.ravel(),  # (K, 3) facet centroids (the samples)
            np.append(facets.tri_base, facets.T).astype(np.float64),  # (K+1,)
        ]
    ).astype(np.float32)
    light = np.asarray(light, np.float64)
    light /= np.linalg.norm(light)
    e1, e2 = _basis(light)  # the light plane's orthonormal basis

    p = np.zeros(1, PARAMS)  # the physics uniform (ao.wgsl)
    p["n_bodies"], p["n_tris"], p["n_facets"] = N, facets.T, facets.K
    p["rb"], p["d_cut"], p["ao"], p["light"] = r_b, d_cut, 1 if ao else 0, light
    dummy = np.zeros(1, np.uint32)  # _buf pads size-0 arrays to 4 bytes
    g = np.zeros(1, GRIDS)  # the query uniform (neighbors.wgsl)
    if N:
        # AO grid: 3D world-space cells over body centers; the query points
        # (facet centroids, the kernel's samples) sit within r_b of them.
        ao_cell = AO_CELL_D_CUT * d_cut
        if not ao_cell > 0:
            # d_cut 0 culls every occluder; the grid still needs a sane
            # cell, and the block shrinks to the query point's own cell
            ao_cell = max(r_b, 1.0)
        ao_lo, ao_n, ao_start, ao_body = _cell_lists(pos, ao_cell, r_b)
        g["ao_lo"], g["ao_c"], g["ao_n"] = ao_lo, ao_cell, ao_n
        g["ao_m"] = int(np.floor(d_cut * (1.0 + CELL_SLACK) / ao_cell)) + 1
        # shadow grid: 2D cells of body centers projected on the light plane
        sh_cell = SH_CELL_RB * r_b
        sh_pts = np.stack([pos @ e1, pos @ e2], 1)
        sh_lo, sh_n, sh_start, sh_body = _cell_lists(sh_pts, sh_cell, r_b)
        g["sh_e1"], g["sh_e2"], g["sh_c"] = e1, e2, sh_cell
        g["sh_nx"], g["sh_ny"] = sh_n[0], sh_n[1]
        g["sh_lou"], g["sh_lov"] = sh_lo[0], sh_lo[1]
        g["sh_m"] = int(np.floor(r_b * (1.0 + CELL_SLACK) / sh_cell)) + 1
    else:  # empty scene: no threads, the scans never run
        ao_start = ao_body = sh_start = sh_body = dummy
    device = device or get_device()
    bufs = [  # one entry per binding number (see ao.wgsl / neighbors.wgsl)
        _buf(device, d.tobytes(), u)
        for d, u in [
            (p, wgpu.BufferUsage.UNIFORM),  # 0: Params (physics)
            (bodies, wgpu.BufferUsage.STORAGE),  # 1: centers/rotations/alphas
            (tmpl, wgpu.BufferUsage.STORAGE),  # 2: the template's triangles
            (ao_start, wgpu.BufferUsage.STORAGE),  # 4: AO grid CSR
            (ao_body, wgpu.BufferUsage.STORAGE),
            (sh_start, wgpu.BufferUsage.STORAGE),  # 6: shadow grid CSR
            (sh_body, wgpu.BufferUsage.STORAGE),
            (g, wgpu.BufferUsage.UNIFORM),  # 8: Grids (the query)
        ]
    ]
    rbuf = device.create_buffer(  # 3: the results, between the two groups
        size=2 * NS * 4, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
    )
    pipe = _pipeline(device)
    bind = _bind(device, pipe.get_bind_group_layout(0), [*bufs[:3], rbuf, *bufs[3:]])
    enc = device.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipe)
    cp.set_bind_group(0, bind)
    cp.dispatch_workgroups((NF + 127) // 128)
    cp.end()
    readbuf = device.create_buffer(
        size=rbuf.size, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ
    )
    enc.copy_buffer_to_buffer(rbuf, 0, readbuf, 0, rbuf.size)
    device.queue.submit([enc.finish()])
    readbuf.map_sync(wgpu.MapMode.READ)
    got = np.frombuffer(readbuf.read_mapped(), np.float32).copy()
    readbuf.unmap()
    return got[:NS].astype(np.float64), got[NS : 2 * NS].astype(np.float64)
