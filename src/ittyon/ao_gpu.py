"""Exact analytic ambient occlusion + key-light shadows as one GPU dispatch.

Per (body, facet) centroid, in closed form (math and validation in the
README) — no Monte-Carlo: occlusion occ = 1 - prod_j (1 - occ_j) over
occluders within d_cut (each occ_j the Lambert 1760 edge sum of the front
faces clipped to the shaded point's horizon half-space), and shadow S = 0
iff some body crosses p + tL, t > 0 (exact slab test).  Neighbor scans are
plain O(N^2) loops — auditable and exact; the multi-occluder product rule
and its [max term, clamped sum] bracket are Kontkanen & Laine 2005,
"Ambient Occlusion Fields", sec. 4.3 (links in the README).  `shadows` runs
the same dispatch with the occlusion half skipped (occ does not depend on
the light; S does, through OVITO's camera-locked key light).
"""

from pathlib import Path

import numpy as np
import rowan
from numpy.typing import ArrayLike

from .geometry import Facets
from .render import _bind, _buf, get_device

WGSL = (Path(__file__).with_name("ao.wgsl")).read_text(encoding="utf-8")


def compute(
    pos: ArrayLike,
    quat: ArrayLike,
    facets: Facets,
    light: ArrayLike,
    d_cut_diam: float = 3.0,
    alpha: ArrayLike | None = None,
    device=None,
) -> tuple[np.ndarray, np.ndarray]:
    """AO + shadow transmittance for every (body, facet) centroid: pos (N, 3),
    quat (N, 4) (w, x, y, z), the scene's ONE template, light = unit vector
    toward the light, d_cut = d_cut_diam * 2 r_b, alpha = per-body opacities
    in [0, 1] (None = all opaque; the one-alpha principle:
    occluder j weights the occlusion product by alpha_j and shadows by its
    transparency 1 - alpha_j, an alpha >= 1-1e-6 blocker fully blocks).
    Returns (occ, S), flat float64 arrays of length N*K in body-major
    facet-slot order (the slots render_rgba looks up per vertex)."""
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
    if alpha is None:
        alpha = np.ones(N)
    else:
        alpha = np.asarray(alpha, np.float64).ravel()
        if len(alpha) != N:
            raise ValueError(f"alpha needs one entry per body ({N}), got {len(alpha)}")
        alpha = np.clip(alpha, 0.0, 1.0)
    E, NF = int(facets.count.max()), N * facets.K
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
    b = np.zeros(12, np.float32)  # the WGSL Params struct, 48 bytes
    b.view(np.uint32)[0:4] = np.array([N, NF, facets.K, E], np.uint32)
    b[4:6] = [facets.r_b, d_cut_diam * 2.0 * facets.r_b]
    b.view(np.uint32)[6] = 1 if ao else 0
    b[8:11] = light
    device = device or get_device()
    bufs = [
        _buf(device, d.tobytes(), u)
        for d, u in [
            (b, wgpu.BufferUsage.UNIFORM),
            (bodies, wgpu.BufferUsage.STORAGE),
            (tmpl, wgpu.BufferUsage.STORAGE),
        ]
    ]
    rbuf = device.create_buffer(
        size=2 * NF * 4, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
    )
    shader = device.create_shader_module(code=WGSL)
    pipe = device.create_compute_pipeline(
        layout="auto", compute={"module": shader, "entry_point": "facet_pass"}
    )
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
