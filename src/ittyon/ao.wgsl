
const PI: f32 = 3.14159274;
// The AO + shadow physics: one compute pass, one (body, facet) sample
// point per thread, exact closed-form per-pair math (README,
// "Mathematics").  Which bodies are worth testing at all is the neighbor
// QUERY, included below from neighbors.wgsl -- template-agnostic cell
// lists -- so this file owns only what a pair MEANS: the Lambert
// occlusion of a clipped front TRIANGLE, the slab shadow test, and their
// alpha weighting.  The occluder/blocker geometry is carried as triangles
// only (the fan of every hull facet): the occluder loop and the slab test
// both run over triangle planes, one triangle-major layout, and nothing
// here knows a polygon.  The SHADED points are the coplanar facets'
// centroids (flat shading: one value per planar face), and each thread
// writes its facet's value to every triangle of the fan -- coplanar
// simplices never shade differently -- in the soup's own slot order
// (body * T + triangle).  Only the raster's ink pass keeps the original
// polygons (raster.wgsl).
struct Params {
    n_bodies : u32,        // 0    body count N
    n_tris   : u32,        // 4    template triangles T
    n_facets : u32,        // 8    template facets K (the sample points)
    rb       : f32,        // 12   template circumradius
    d_cut    : f32,        // 16   AO cutoff radius
    ao       : u32,        // 20   0 = shadows only (occ is light-independent)
    light    : vec3<f32>,  // 32   unit vector toward the light (align 16)
};
@group(0) @binding(0) var<uniform> P : Params;
@group(0) @binding(1) var<storage, read> bodies : array<f32>;  // [c 3N][R 9N][alpha N]
// tmpl = [tri verts 9T][tri normals 3T][tri offsets T][facet normals 3K]
//        [facet centroids 3K][fan starts K+1]
@group(0) @binding(2) var<storage, read> tmpl : array<f32>;
@group(0) @binding(3) var<storage, read_write> res : array<f32>;  // [occ NS][S NS], NS = N*T
fn body_center(i: u32) -> vec3<f32> { let b = 3u * i;
    return vec3<f32>(bodies[b], bodies[b + 1u], bodies[b + 2u]); }
// body opacity alpha_j in [0, 1] (1 = opaque; the one-alpha principle)
fn body_alpha(i: u32) -> f32 { return bodies[12u * P.n_bodies + i]; }
// mat3x3 columns are the uploaded ROWS of R, so m * v == R^T * v (local frame)
fn body_rotT(i: u32) -> mat3x3<f32> { let o = 3u * P.n_bodies + 9u * i;
    return mat3x3<f32>(vec3<f32>(bodies[o], bodies[o+1u], bodies[o+2u]),
                       vec3<f32>(bodies[o+3u], bodies[o+4u], bodies[o+5u]),
                       vec3<f32>(bodies[o+6u], bodies[o+7u], bodies[o+8u])); }
fn o_norm() -> u32 { return 9u * P.n_tris; }
fn o_off() -> u32 { return o_norm() + 3u * P.n_tris; }
fn o_fnorm() -> u32 { return o_off() + P.n_tris; }
fn o_fcent() -> u32 { return o_fnorm() + 3u * P.n_facets; }
fn o_tbase() -> u32 { return o_fcent() + 3u * P.n_facets; }
fn t_vert(g: u32, c: u32) -> vec3<f32> { let o = 9u * g + 3u * c;
    return vec3<f32>(tmpl[o], tmpl[o + 1u], tmpl[o + 2u]); }
fn t_norm(g: u32) -> vec3<f32> { let o = o_norm() + 3u * g;
    return vec3<f32>(tmpl[o], tmpl[o + 1u], tmpl[o + 2u]); }
fn t_off(g: u32) -> f32 { return tmpl[o_off() + g]; }
fn f_norm(k: u32) -> vec3<f32> { let o = o_fnorm() + 3u * k;
    return vec3<f32>(tmpl[o], tmpl[o + 1u], tmpl[o + 2u]); }
fn f_cent(k: u32) -> vec3<f32> { let o = o_fcent() + 3u * k;
    return vec3<f32>(tmpl[o], tmpl[o + 1u], tmpl[o + 2u]); }
fn t_base(k: u32) -> u32 { return u32(tmpl[o_tbase() + k] + 0.5); }
// one Lambert edge term (Lambert 1760 polygon formula): beta * (mhat . n) for edge a -> b
fn edge_term(a : vec3<f32>, b : vec3<f32>, pl : vec3<f32>, nl : vec3<f32>) -> f32 {
    let va = (a - pl) / max(length(a - pl), 1e-20);
    let vb = (b - pl) / max(length(b - pl), 1e-20);
    let cr = cross(va, vb);
    let ncr = length(cr);
    if (ncr <= 1e-20) { return 0.0; }
    return atan2(ncr, dot(va, vb)) * dot(cr / ncr, nl);
}
// Exact occlusion of ONE front triangle: clip to the horizon half-space
// {(x - pl).nl >= 0} and Lambert-sum the result.  A triangle crossed by a
// plane keeps one entry and one exit crossing, so the clipped sum is the
// surviving edges plus the single horizon chord xout -> xin: no polygon
// buffer, no dynamic indexing, three vertices exactly (the specialized
// triangle-triangle term; a fan's triangles sum to their facet's polygon).
fn tri_occ(g : u32, pl : vec3<f32>, nl : vec3<f32>) -> f32 {
    var prev = t_vert(g, 2u);
    var dprev = dot(prev - pl, nl);
    var prev_in = dprev >= 0.0;
    var psa = 0.0;
    var xin = vec3<f32>(0.0);
    var xout = vec3<f32>(0.0);
    var n_in = false;
    var n_out = false;
    var any_in = false;
    for (var e = 0u; e < 3u; e = e + 1u) {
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
    if (n_in != n_out) { return 0.0; }    // degenerate numerics: skip triangle
    if (n_in && n_out) { psa = psa + edge_term(xout, xin, pl, nl); }
    return -0.5 * psa / PI;
}
// exact occlusion of shaded point p (normal n_hat) by body j: the sum of
// its front-facing triangles clipped to the horizon
fn occ_by(j : u32, p : vec3<f32>, n_hat : vec3<f32>) -> f32 {
    // cull on world-space distance FIRST (rotation-invariant): the 9-float
    // rotation load and mat mul below are paid only by survivors
    let rel = p - body_center(j);
    if (dot(rel, rel) > P.d_cut * P.d_cut) { return 0.0; }   // cull: a body of radius r_b at distance d occludes < (r_b/d)^2
    let pl = body_rotT(j) * rel;   // p in j's local frame
    let nl = body_rotT(j) * n_hat;
    var occ_j = 0.0;
    for (var g = 0u; g < P.n_tris; g = g + 1u) {
        // strict front test: excludes triangles of p's own body too
        if (dot(t_norm(g), pl) > t_off(g)) { occ_j = occ_j + tri_occ(g, pl, nl); }
    }
    return min(occ_j, 1.0);
}
// does body j block the ray p + tL, t > 0?  Exact slab test against the
// convex body's triangle planes (each hull facet's plane, once per fan
// triangle -- repeated planes leave the interval overlap unchanged)
fn blocks(j : u32, p : vec3<f32>) -> bool {
    let rel = body_center(j) - p;
    let per2 = dot(rel, rel) - dot(rel, P.light) * dot(rel, P.light);
    if (per2 >= (P.rb + 1e-9) * (P.rb + 1e-9)) { return false; }  // off the ray
    let pl = body_rotT(j) * (p - body_center(j));
    let Ll = body_rotT(j) * P.light;
    var lo_t = 0.0;
    var hi_t = 1e30;
    var miss = false;
    for (var g = 0u; g < P.n_tris; g = g + 1u) {   // interval overlap of slabs
        let den = dot(t_norm(g), Ll);
        let num = t_off(g) - dot(t_norm(g), pl);
        if (den < -1e-12) { let t = num / den; if (t > lo_t) { lo_t = t; } }
        else if (den > 1e-12) { let t = num / den; if (t < hi_t) { hi_t = t; } }
        else if (num < -1e-9) { miss = true; }      // parallel plane, outside
    }
    return (!miss) && (hi_t >= lo_t + 1e-7);        // HIT_EPS skips touching
}
// ---- one candidate pair each, called by the scans below (and by any
// future candidate source).  The j == i skip lives in BOTH: a facet must
// never occlude or shadow its own body.
fn ao_step(j : u32, i : u32, p : vec3<f32>, n_hat : vec3<f32>, rem : f32) -> f32 {
    // translucent occluders weight the occlusion product by alpha; an
    // alpha <= 1e-6 occludes nothing
    if (j == i) { return rem; }
    let aj = body_alpha(j);
    if (aj > 1e-6) { return rem * (1.0 - min(aj * occ_by(j, p, n_hat), 1.0)); }
    return rem;
}
fn sh_step(j : u32, i : u32, S : f32, p : vec3<f32>) -> f32 {
    // translucent occluders shadow by their transparency (Tachyon's
    // shadowfilter multiplies (1 - opacity) per hit); an opaque blocker
    // (alpha >= 1-1e-6) fully blocks
    if (j == i || S <= 0.0) { return S; }
    let aj = body_alpha(j);
    if (blocks(j, p)) { return select(0.0, S * (1.0 - aj), aj < 1.0 - 1e-6); }
    return S;
}

// the cell-list query (ao_scan/sh_scan), expanded by ittyon.load_wgsl;
// it needs the pair steps above declared before it
// #include "neighbors.wgsl"

@compute @workgroup_size(128)
fn facet_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gi = gid.x;
    let NF = P.n_bodies * P.n_facets;   // one thread per (body, facet)
    if (gi >= NF) { return; }
    let i = gi / P.n_facets;            // body = sample / K
    let k = gi % P.n_facets;            // its facet (the sample point)
    let Ri = transpose(body_rotT(i));   // local -> world
    let p = body_center(i) + Ri * f_cent(k);     // facet centroid = shaded point
    let n_hat = Ri * f_norm(k);
    var rem = 1.0;                      // prod_j (1 - alpha_j*occ_j)
    if (P.ao != 0u) {
        rem = ao_scan(i, p, n_hat, rem, P.d_cut);
    }
    var S = sh_scan(i, p, 1.0);
    // one shade per facet, written to EVERY triangle of its fan: the
    // soup's slots are per triangle, and coplanar simplices shade
    // identically (flat shading's contract)
    let occ = 1.0 - rem;
    let NS = P.n_bodies * P.n_tris;
    for (var t = t_base(k); t < t_base(k + 1u); t = t + 1u) {
        let slot = i * P.n_tris + t;
        res[slot] = occ;
        res[NS + slot] = S;
    }
}
