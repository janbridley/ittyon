"""Exact analytic ambient occlusion + key-light shadows as one GPU dispatch.

Per (body, facet) centroid, in closed form (math and validation in the
README) — no Monte-Carlo: occlusion occ = 1 - prod_j (1 - occ_j) over
occluders within d_cut (each occ_j the Lambert 1760 edge sum of the front
faces clipped to the shaded point's horizon half-space), and shadow S = 0
iff some body crosses p + tL, t > 0 (exact slab test).  The multi-occluder
product rule and its [max term, clamped sum] bracket are Kontkanen & Laine
2005, "Ambient Occlusion Fields", sec. 4.3 (links in the README).
`shadows` runs the same dispatch with the occlusion half skipped (occ does
not depend on the light; S does, through OVITO's camera-locked key light).

Neighbor scan: by default the candidate pairs come from uniform-grid cell
lists built in NumPy (one argsort + bincount per grid, ~3 ms and ~1 MB at
13 824 bodies) and uploaded as CSR arrays; the shader walks only the cells
covering its cull ball and keeps its own cull, so a list pair the kernel
would drop still multiplies by exactly 1.0 — S comes out bit-identical to
the plain O(N^2) loop (`neighbors="brute"`, kept as the auditable
reference), occ within the float reorder of the product (measured max
1.1e-6, 100x inside the validation bar).  The light is directional, so the
shadow candidates live in a 2D grid over the plane perpendicular to the
light — the column of bodies over a disk of radius r_b, unbounded forward.
Measured on the 13 824-body GSD frame (Apple M1 Pro, wgpu 0.33): compute
289 -> 222 ms, shadows 53 -> 9.2 ms wall; roughly half of compute is the
per-occluder Lambert/slab math no neighbor structure can remove, so 2x is
its hard ceiling.  Below ~4k bodies both scans sit on the same 1.3-1.5 ms
launch/readback floor.  The full measurement set is reproducible with
`bench/ao_neighbors.py`.
"""

from pathlib import Path

import numpy as np
import rowan
from numpy.typing import ArrayLike

from .geometry import Facets, _basis
from .render import _bind, _buf, get_device

WGSL = (Path(__file__).with_name("ao.wgsl")).read_text(encoding="utf-8")

# grid geometry (measured insensitive within d_cut/1.5..d_cut/3 for AO):
# half the cull radius per AO cell, half a body radius per shadow cell.
AO_CELL_D_CUT = 0.5
SH_CELL_RB = 0.5
CELL_SLACK = 1e-3  # 0.1% on the block half-width, for f32 cell-index jitter

# the WGSL Params struct as a packed dtype (u32/f32 scalars, vec3s at
# 16-byte alignment; offsets mirror the comments in ao.wgsl)
_F, _U, _V3, _W3 = np.float32, np.uint32, (np.float32, (3,)), (np.uint32, (3,))
_FIELDS = [
    ("n_bodies", _U, 0), ("n_facets", _U, 4), ("n_tfacs", _U, 8),
    ("max_verts", _U, 12), ("rb", _F, 16), ("d_cut", _F, 20),
    ("ao", _U, 24), ("mode", _U, 28), ("light", _V3, 32), ("ao_m", _U, 44),
    ("ao_lo", _V3, 48), ("ao_c", _F, 60), ("ao_n", _W3, 64),
    ("sh_e1", _V3, 80), ("sh_c", _F, 92), ("sh_e2", _V3, 96),
    ("sh_nx", _U, 108), ("sh_ny", _U, 112), ("sh_m", _U, 116),
    ("sh_lou", _F, 120), ("sh_lov", _F, 124),
]
PARAMS = np.dtype({
    "names": [f[0] for f in _FIELDS],
    "formats": [f[1] for f in _FIELDS],
    "offsets": [f[2] for f in _FIELDS],
    "itemsize": 128,
})

_PIPES = {}  # device -> (shader module, compute pipeline): the auto layout
# never changes and a fresh compile costs tens of ms (Metal then caches by
# source hash, so re-creating per call is merely wasteful, not slow)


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
    neighbors: str = "grid",
) -> tuple[np.ndarray, np.ndarray]:
    """AO + shadow transmittance for every (body, facet) centroid: pos (N, 3),
    quat (N, 4) (w, x, y, z), the scene's ONE template, light = unit vector
    toward the light, d_cut = d_cut_diam * 2 r_b, alpha = per-body opacities
    in [0, 1] (None = all opaque; the one-alpha principle:
    occluder j weights the occlusion product by alpha_j and shadows by its
    transparency 1 - alpha_j, an alpha >= 1-1e-6 blocker fully blocks).
    `neighbors` picks the candidate scan: "grid" (default; cell lists,
    exact per the module docstring) or "brute" (the O(N^2) reference).
    Returns (occ, S), flat float64 arrays of length N*K in body-major
    facet-slot order (the slots render_rgba looks up per vertex)."""
    return _dispatch(
        pos, quat, facets, light, d_cut_diam, alpha, True, device, neighbors
    )


def shadows(
    pos: ArrayLike,
    quat: ArrayLike,
    facets: Facets,
    light: ArrayLike,
    d_cut_diam: float = 3.0,
    alpha: ArrayLike | None = None,
    device=None,
    neighbors: str = "grid",
) -> np.ndarray:
    """Shadow transmittance only (S, in compute's order and sense): occ is
    light-independent, so an interactive view computes it once and refreshes
    only S as the camera-locked key light turns (the dispatch skips the
    occlusion half).  `alpha` and `neighbors` as in compute."""
    return _dispatch(
        pos, quat, facets, light, d_cut_diam, alpha, False, device, neighbors
    )[1]


def _dispatch(pos, quat, facets, light, d_cut_diam, alpha, ao, device, neighbors):
    import wgpu

    if neighbors not in ("grid", "brute"):
        raise ValueError(f"neighbors must be 'grid' or 'brute', got {neighbors!r}")
    pos = np.asarray(pos, np.float64)
    N = len(pos)
    if alpha is None:
        alpha = np.ones(N)
    else:
        alpha = np.asarray(alpha, np.float64).ravel()
        if len(alpha) != N:
            raise ValueError(f"alpha needs one entry per body ({N}), got {len(alpha)}")
        alpha = np.clip(alpha, 0.0, 1.0)
    E, NF = int(facets.count.max()), N * facets.K
    r_b, d_cut = facets.r_b, d_cut_diam * 2.0 * facets.r_b
    R = rowan.to_matrix(rowan.normalize(np.asarray(quat, np.float64)))
    bodies = np.concatenate([pos.ravel(), R.ravel(), alpha]).astype(np.float32)
    tmpl = np.concatenate(
        [
            facets.verts.ravel(),
            facets.normal.ravel(),
            facets.offset,
            facets.count.astype(np.float64),
            facets.centroid.ravel(),
        ]
    ).astype(np.float32)
    light = np.asarray(light, np.float64)
    light /= np.linalg.norm(light)

    b = np.zeros(1, PARAMS)  # the WGSL Params struct, 128 bytes
    b["n_bodies"], b["n_facets"], b["n_tfacs"], b["max_verts"] = N, NF, facets.K, E
    b["rb"], b["d_cut"] = r_b, d_cut
    b["ao"], b["light"] = 1 if ao else 0, light
    b["mode"] = 0 if neighbors == "brute" else 1
    e1, e2 = _basis(light)  # the light plane's orthonormal basis
    b["sh_e1"], b["sh_e2"] = e1, e2
    dummy = np.zeros(1, np.uint32)  # _buf pads size-0 arrays to 4 bytes
    if neighbors == "grid" and N:
        # AO: 3D world-space grid of body centers; the query points (facet
        # centroids) sit within r_b of them, hence the pad.
        ao_cell = AO_CELL_D_CUT * d_cut
        ao_lo, ao_n, ao_start, ao_body = _cell_lists(pos, ao_cell, r_b)
        b["ao_lo"], b["ao_c"], b["ao_n"] = ao_lo, ao_cell, ao_n
        b["ao_m"] = int(np.floor(d_cut * (1.0 + CELL_SLACK) / ao_cell)) + 1
        # shadows: 2D grid of body centers projected on the light plane
        sh_cell = SH_CELL_RB * r_b
        sh_pts = np.stack([pos @ e1, pos @ e2], 1)
        sh_lo, sh_n, sh_start, sh_body = _cell_lists(sh_pts, sh_cell, r_b)
        b["sh_c"], b["sh_nx"], b["sh_ny"] = sh_cell, sh_n[0], sh_n[1]
        b["sh_lou"], b["sh_lov"] = sh_lo[0], sh_lo[1]
        b["sh_m"] = int(np.floor(r_b * (1.0 + CELL_SLACK) / sh_cell)) + 1
    else:
        b["ao_m"] = b["sh_m"] = b["sh_nx"] = b["sh_ny"] = 0
        b["ao_c"] = b["sh_c"] = 1.0
        ao_start = ao_body = sh_start = sh_body = dummy
    device = device or get_device()
    bufs = [
        _buf(device, d.tobytes(), u)
        for d, u in [
            (b, wgpu.BufferUsage.UNIFORM),
            (bodies, wgpu.BufferUsage.STORAGE),
            (tmpl, wgpu.BufferUsage.STORAGE),
            (ao_start, wgpu.BufferUsage.STORAGE),
            (ao_body, wgpu.BufferUsage.STORAGE),
            (sh_start, wgpu.BufferUsage.STORAGE),
            (sh_body, wgpu.BufferUsage.STORAGE),
        ]
    ]
    rbuf = device.create_buffer(
        size=2 * NF * 4, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
    )
    pipe = _pipeline(device)
    bind = _bind(device, pipe.get_bind_group_layout(0), [*bufs, rbuf])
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
    return got[:NF].astype(np.float64), got[NF : 2 * NF].astype(np.float64)
