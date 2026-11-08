"""Exact analytic ambient occlusion + key-light shadows as one GPU dispatch.

Per (body, facet) centroid, in closed form (math and validation in the
README) — no Monte-Carlo: occlusion occ = 1 - prod_j (1 - occ_j) over
occluders within d_cut (each occ_j the Lambert 1760 edge sum of the front
faces clipped to the shaded point's horizon half-space), and shadow S = 0
iff some body crosses p + tL, t > 0 (exact slab test).  Neighbor scans are
plain O(N^2) loops — auditable and exact; the multi-occluder product rule
and its [max term, clamped sum] bracket are Kontkanen & Laine 2005,
"Ambient Occlusion Fields", sec. 4.3 (links in the README).
"""

import numpy as np

from .geometry import quat_to_matrix
from .render import _buf, get_device

WGSL = r"""
const PI: f32 = 3.14159274;
struct Params {
    n_bodies : u32,        // 0    body count N
    n_facets : u32,        // 4    facet slots = N * K
    n_tfacs  : u32,        // 8    template facets K
    max_verts: u32,        // 12   facet vertex/edge stride E
    rb       : f32,        // 16   template circumradius
    d_cut    : f32,        // 20   AO cutoff radius
    light    : vec3<f32>,  // 32   unit vector toward the light
};
@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read> bodies : array<f32>;  // [c 3N][R 9N]
// tmpl = [verts 3KE][normals 3K][offset K][count K][centroid 3K]
@group(0) @binding(2) var<storage, read> tmpl : array<f32>;
@group(0) @binding(3) var<storage, read_write> res : array<f32>;  // [occ NF][S NF]
fn body_center(i: u32) -> vec3<f32> { let b = 3u * i;
    return vec3<f32>(bodies[b], bodies[b + 1u], bodies[b + 2u]); }
// mat3x3 columns are the uploaded ROWS of R, so m * v == R^T * v (local frame)
fn body_rotT(i: u32) -> mat3x3<f32> { let o = 3u * P.n_bodies + 9u * i;
    return mat3x3<f32>(vec3<f32>(bodies[o], bodies[o+1u], bodies[o+2u]),
                       vec3<f32>(bodies[o+3u], bodies[o+4u], bodies[o+5u]),
                       vec3<f32>(bodies[o+6u], bodies[o+7u], bodies[o+8u])); }
fn o_norm() -> u32 { return 3u * P.n_tfacs * P.max_verts; }
fn o_off()  -> u32 { return o_norm() + 3u * P.n_tfacs; }
fn o_cnt()  -> u32 { return o_off() + P.n_tfacs; }
fn o_cent() -> u32 { return o_cnt() + P.n_tfacs; }
fn t_vert(g: u32, e: u32) -> vec3<f32> { let o = 3u * (g * P.max_verts + e);
    return vec3<f32>(tmpl[o], tmpl[o + 1u], tmpl[o + 2u]); }
fn t_norm(g: u32) -> vec3<f32> { let o = o_norm() + 3u * g;
    return vec3<f32>(tmpl[o], tmpl[o + 1u], tmpl[o + 2u]); }
fn t_off(g: u32) -> f32 { return tmpl[o_off() + g]; }
fn t_cnt(g: u32) -> u32 { return u32(tmpl[o_cnt() + g] + 0.5); }
fn t_cent(g: u32) -> vec3<f32> { let o = o_cent() + 3u * g;
    return vec3<f32>(tmpl[o], tmpl[o + 1u], tmpl[o + 2u]); }
// one Lambert edge term (Lambert 1760 polygon formula): beta * (mhat . n) for edge a -> b
fn edge_term(a : vec3<f32>, b : vec3<f32>, pl : vec3<f32>, nl : vec3<f32>) -> f32 {
    let va = (a - pl) / max(length(a - pl), 1e-20);
    let vb = (b - pl) / max(length(b - pl), 1e-20);
    let cr = cross(va, vb);
    let ncr = length(cr);
    if (ncr <= 1e-20) { return 0.0; }
    return atan2(ncr, dot(va, vb)) * dot(cr / ncr, nl);
}
// Exact occlusion of ONE front facet: clip to the horizon
// half-space {(x - pl).nl >= 0} and Lambert-sum the result.  A convex
// polygon crossed by a plane keeps one entry and one exit crossing, so the
// clipped sum is the surviving edges plus the single horizon chord xout ->
// xin: no polygon buffer, no dynamic indexing.
fn facet_occ(g : u32, pl : vec3<f32>, nl : vec3<f32>) -> f32 {
    let cnt = t_cnt(g);
    var prev = t_vert(g, cnt - 1u);
    var dprev = dot(prev - pl, nl);
    var prev_in = dprev >= 0.0;
    var psa = 0.0;
    var xin = vec3<f32>(0.0);
    var xout = vec3<f32>(0.0);
    var n_in = false;
    var n_out = false;
    var any_in = false;
    for (var e = 0u; e < cnt; e = e + 1u) {
        let cur = t_vert(g, e);
        let dcur = dot(cur - pl, nl);
        let cur_in = dcur >= 0.0;
        if (prev_in && cur_in) { psa = psa + edge_term(prev, cur, pl, nl); any_in = true; }
        if (prev_in != cur_in) {           // horizon crossing at x
            let x = prev + (dprev / (dprev - dcur)) * (cur - prev);
            if (prev_in) { psa = psa + edge_term(prev, x, pl, nl); xout = x; n_out = true; }
            else { psa = psa + edge_term(x, cur, pl, nl); xin = x; n_in = true; any_in = true; }
        }
        prev = cur; dprev = dcur; prev_in = cur_in;
    }
    if (!any_in) { return 0.0; }
    if (n_in != n_out) { return 0.0; }    // degenerate numerics: skip facet
    if (n_in && n_out) { psa = psa + edge_term(xout, xin, pl, nl); }
    return -0.5 * psa / PI;
}
// exact occlusion of shaded point p (normal n_hat) by body j: the sum of its
// front-facing facets clipped to the horizon
fn occ_by(j : u32, p : vec3<f32>, n_hat : vec3<f32>) -> f32 {
    let pl = body_rotT(j) * (p - body_center(j));   // p in j's local frame
    if (dot(pl, pl) > P.d_cut * P.d_cut) { return 0.0; }   // cull: a body of radius r_b at distance d occludes < (r_b/d)^2
    let nl = body_rotT(j) * n_hat;
    var occ_j = 0.0;
    for (var g = 0u; g < P.n_tfacs; g = g + 1u) {
        // strict front test: excludes facets of p's own body too
        if (dot(t_norm(g), pl) > t_off(g)) { occ_j = occ_j + facet_occ(g, pl, nl); }
    }
    return min(occ_j, 1.0);
}
// does body j block the ray p + tL, t > 0?  Exact slab test against the
// convex body's facet planes
fn blocks(j : u32, p : vec3<f32>) -> bool {
    let rel = body_center(j) - p;
    let per2 = dot(rel, rel) - dot(rel, P.light) * dot(rel, P.light);
    if (per2 >= (P.rb + 1e-9) * (P.rb + 1e-9)) { return false; }  // off the ray
    let pl = body_rotT(j) * (p - body_center(j));
    let Ll = body_rotT(j) * P.light;
    var lo_t = 0.0;
    var hi_t = 1e30;
    var miss = false;
    for (var g = 0u; g < P.n_tfacs; g = g + 1u) {   // interval overlap of slabs
        let den = dot(t_norm(g), Ll);
        let num = t_off(g) - dot(t_norm(g), pl);
        if (den < -1e-12) { let t = num / den; if (t > lo_t) { lo_t = t; } }
        else if (den > 1e-12) { let t = num / den; if (t < hi_t) { hi_t = t; } }
        else if (num < -1e-9) { miss = true; }      // parallel plane, outside
    }
    return (!miss) && (hi_t >= lo_t + 1e-7);        // HIT_EPS skips touching
}
@compute @workgroup_size(128)
fn facet_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gi = gid.x;
    let NF = P.n_facets;
    if (gi >= NF) { return; }
    let i = gi / P.n_tfacs;              // body = facet slot / K
    let g = gi % P.n_tfacs;              // its facet
    let Ri = transpose(body_rotT(i));    // local -> world
    let p = body_center(i) + Ri * t_cent(g);      // facet centroid = shaded point
    let n_hat = Ri * t_norm(g);
    var rem = 1.0;                       // prod_j (1 - occ_j)
    var S = 1.0;
    for (var j = 0u; j < P.n_bodies; j = j + 1u) {
        if (j == i) { continue; }
        rem = rem * (1.0 - occ_by(j, p, n_hat));
        if (S == 1.0 && blocks(j, p)) { S = 0.0; }
    }
    res[gi] = 1.0 - rem;
    res[NF + gi] = S;
}
"""


def compute(pos, quat, facets, light, d_cut_diam=3.0, device=None):
    """AO + shadow transmittance for every (body, facet) centroid: pos (N, 3),
    quat (N, 4) (w, x, y, z), the scene's ONE template, light = unit vector
    toward the light, d_cut = d_cut_diam * 2 r_b.  Returns (occ, S), flat
    float64 arrays of length N*K in body-major facet-slot order (the slots
    render_rgba looks up per vertex)."""
    import wgpu

    pos = np.asarray(pos, np.float64)
    N = len(pos)
    fac = facets
    E, NF = int(fac.count.max()), N * fac.K
    R = quat_to_matrix(quat)
    bodies = np.concatenate([pos.ravel(), R.ravel()]).astype(np.float32)
    tmpl = np.concatenate(
        [
            fac.verts.ravel(),
            fac.normal.ravel(),
            fac.offset,
            fac.count.astype(np.float64),
            fac.centroid.ravel(),
        ]
    ).astype(np.float32)
    light = np.asarray(light, np.float64)
    light /= np.linalg.norm(light)
    b = np.zeros(12, np.float32)  # the WGSL Params struct, 48 bytes
    b.view(np.uint32)[0:4] = np.array([N, NF, fac.K, E], np.uint32)
    b[4:6] = [fac.r_b, d_cut_diam * 2.0 * fac.r_b]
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
    bind = device.create_bind_group(
        layout=pipe.get_bind_group_layout(0),
        entries=[
            {"binding": i, "resource": {"buffer": bb, "offset": 0, "size": bb.size}}
            for i, bb in enumerate([*bufs, rbuf])
        ],
    )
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
