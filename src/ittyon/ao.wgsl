
const PI: f32 = 3.14159274;
// P.mode picks the neighbor scan that enumerates candidate pairs (the
// per-pair math is identical in both):
//   0 = the plain O(N^2) loop -- the auditable reference (and the A/B
//       baseline of the grid measurements in the README)
//   1 = uniform-grid cell lists, built in NumPy and uploaded as CSR
//       (starts + sorted body ids); the shader walks only the cells that
//       cover its cull ball.  The lists are SUPERSETS of the pairs that
//       survive the kernel's own culls, and a skipped pair multiplies
//       both products by exactly 1.0, so mode 1 reproduces mode 0 (S bit
//       for bit; occ within float reorder of the product, because grid
//       candidates arrive in cell order, not ascending j).
struct Params {
    n_bodies : u32,        // 0    body count N
    n_facets : u32,        // 4    facet slots = N * K
    n_tfacs  : u32,        // 8    template facets K
    max_verts: u32,        // 12   facet vertex/edge stride E
    rb       : f32,        // 16   template circumradius
    d_cut    : f32,        // 20   AO cutoff radius
    ao       : u32,        // 24   0 = shadows only (occ is light-independent)
    mode     : u32,        // 28   0 = O(N^2) loop, 1 = grid cell lists
    light    : vec3<f32>,  // 32   unit vector toward the light
    ao_m     : u32,        // 44   AO grid: block half-width in cells
    ao_lo    : vec3<f32>,  // 48   AO grid origin (world)
    ao_c     : f32,        // 60   AO cell edge (world units)
    ao_n     : vec3<u32>,  // 64   AO grid dims (cells per axis)
    sh_e1    : vec3<f32>,  // 80   shadow plane basis: u axis (light frame)
    sh_c     : f32,        // 92   shadow cell edge (world units)
    sh_e2    : vec3<f32>,  // 96   shadow plane basis: v axis
    sh_nx    : u32,        // 108  shadow grid dims (u cells)
    sh_ny    : u32,        // 112  shadow grid dims (v cells)
    sh_m     : u32,        // 116  shadow grid: block half-width in cells
    sh_lou   : f32,        // 120  shadow grid origin (u)
    sh_lov   : f32,        // 124  shadow grid origin (v)
};
@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read> bodies : array<f32>;  // [c 3N][R 9N][alpha N]
// tmpl = [verts 3KE][normals 3K][offset K][count K][centroid 3K]
@group(0) @binding(2) var<storage, read> tmpl : array<f32>;
// AO grid cell lists, CSR: starts has prod(ao_n)+1 entries, ao_body the
// body ids sorted by cell (starts[cell]..starts[cell+1])
@group(0) @binding(3) var<storage, read> ao_start : array<u32>;
@group(0) @binding(4) var<storage, read> ao_body : array<u32>;
// shadow grid cell lists, CSR over the light plane (dims sh_nx * sh_ny)
@group(0) @binding(5) var<storage, read> sh_start : array<u32>;
@group(0) @binding(6) var<storage, read> sh_body : array<u32>;
@group(0) @binding(7) var<storage, read_write> res : array<f32>;  // [occ NF][S NF]
fn body_center(i: u32) -> vec3<f32> { let b = 3u * i;
    return vec3<f32>(bodies[b], bodies[b + 1u], bodies[b + 2u]); }
// body opacity alpha_j in [0, 1] (1 = opaque; the one-alpha principle)
fn body_alpha(i: u32) -> f32 { return bodies[12u * P.n_bodies + i]; }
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
    // cull on world-space distance FIRST (rotation-invariant): the 9-float
    // rotation load and mat mul below are paid only by survivors
    let rel = p - body_center(j);
    if (dot(rel, rel) > P.d_cut * P.d_cut) { return 0.0; }   // cull: a body of radius r_b at distance d occludes < (r_b/d)^2
    let pl = body_rotT(j) * rel;   // p in j's local frame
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
// ---- one candidate pair each, factored out of the scans (identical
// arithmetic to the fused loop).  The j == i skip lives in BOTH: a facet
// must never occlude or shadow its own body.
fn ao_step(j : u32, i : u32, p : vec3<f32>, n_hat : vec3<f32>, rem : f32) -> f32 {
    if (j == i) { return rem; }
    let aj = body_alpha(j);
    if (aj > 1e-6) { return rem * (1.0 - min(aj * occ_by(j, p, n_hat), 1.0)); }
    return rem;
}
fn sh_step(j : u32, i : u32, S : f32, p : vec3<f32>) -> f32 {
    if (j == i || S <= 0.0) { return S; }
    let aj = body_alpha(j);
    if (blocks(j, p)) { return select(0.0, S * (1.0 - aj), aj < 1.0 - 1e-6); }
    return S;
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
    var rem = 1.0;                       // prod_j (1 - alpha_j*occ_j)
    var S = 1.0;
    if (P.mode == 0u) {                 // the O(N^2) reference scan
        for (var j = 0u; j < P.n_bodies; j = j + 1u) {
            if (j == i) { continue; }
            let aj = body_alpha(j);
            // translucent occluders shadow by their transparency (Tachyon's
            // shadowfilter multiplies (1 - opacity) per hit), an opaque blocker
            // (alpha >= 1-1e-6) fully blocks; alpha <= 1e-6 blocks nothing.
            if (P.ao != 0u && aj > 1e-6) {
                rem = rem * (1.0 - min(aj * occ_by(j, p, n_hat), 1.0));
            }
            if (S > 0.0 && blocks(j, p)) {
                S = select(0.0, S * (1.0 - aj), aj < 1.0 - 1e-6);
            }
        }
    } else {                             // grid cell lists
        if (P.ao != 0u) {                // AO: 3D block around p's cell
            let inv = 1.0 / P.ao_c;
            let ci = vec3<i32>(max(floor((p - P.ao_lo) * inv), vec3<f32>(0.0)));
            let m = i32(P.ao_m);
            let dc2 = P.d_cut * P.d_cut;
            for (var du = -m; du <= m; du = du + 1) {
             for (var dv = -m; dv <= m; dv = dv + 1) {
              for (var dw = -m; dw <= m; dw = dw + 1) {
                let cc = ci + vec3<i32>(du, dv, dw);
                if (cc.x < 0 || cc.y < 0 || cc.z < 0) { continue; }
                if (cc.x >= i32(P.ao_n.x) || cc.y >= i32(P.ao_n.y) || cc.z >= i32(P.ao_n.z)) { continue; }
                // skip cells whose whole box lies outside the cull ball
                let blo = P.ao_lo + vec3<f32>(cc) * P.ao_c;
                let d = max(blo - p, max(p - (blo + vec3<f32>(P.ao_c)), vec3<f32>(0.0)));
                if (dot(d, d) > dc2) { continue; }
                let cell = u32(cc.x) * P.ao_n.y * P.ao_n.z + u32(cc.y) * P.ao_n.z + u32(cc.z);
                for (var k = ao_start[cell]; k < ao_start[cell + 1u]; k = k + 1u) {
                    rem = ao_step(ao_body[k], i, p, n_hat, rem);
                }
              }
             }
            }
        }
        // shadows: the light is DIRECTIONAL, so every ray is a parallel line
        // and the candidate set is the column of bodies over a disk of
        // radius r_b in the plane through p perpendicular to the light --
        // unbounded forward, which a 2D grid over (x.e1, x.e2) captures
        // exactly, for any light direction including light parallel to z.
        let q = vec2<f32>(dot(p, P.sh_e1), dot(p, P.sh_e2));
        let cu = vec2<i32>(max(floor((q - vec2<f32>(P.sh_lou, P.sh_lov)) / P.sh_c), vec2<f32>(0.0)));
        let ms = i32(P.sh_m);
        for (var du = -ms; du <= ms; du = du + 1) {
         for (var dv = -ms; dv <= ms; dv = dv + 1) {
            let cc = cu + vec2<i32>(du, dv);
            if (cc.x < 0 || cc.y < 0) { continue; }
            if (cc.x >= i32(P.sh_nx) || cc.y >= i32(P.sh_ny)) { continue; }
            let cell = u32(cc.x) * P.sh_ny + u32(cc.y);
            for (var k = sh_start[cell]; k < sh_start[cell + 1u]; k = k + 1u) {
                S = sh_step(sh_body[k], i, S, p);
            }
         }
        }
    }
    res[gi] = 1.0 - rem;
    res[NF + gi] = S;
}
