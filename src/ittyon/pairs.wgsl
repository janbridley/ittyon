// The pair physics, shared verbatim by the AO compute pass (ao.wgsl) and
// the sphere raster (raster.wgsl): every closed form a (shaded sample
// point, occluder body) pair needs.  Bindings: 1 = Params (the physics
// uniform), 2 = bodies, 3 = tmpl; the raster's own Uniforms sits at 0, so
// both modules can include this file unchanged.  The neighbor query
// (neighbors.wgsl, bindings 5-9) includes NEXT, after these pair steps.
const PI: f32 = 3.14159274;
struct Params {
    n_bodies  : u32,        // 0    body count N
    n_slots   : u32,        // 4    polyhedron shading slots (the result size)
    n_threads : u32,        // 8    facet sample threads = sum of K over bodies
    n_tris    : u32,        // 12   template triangles T_tot
    n_facets  : u32,        // 16   template facets K_tot
    n_tmpl    : u32,        // 20   unique templates P
    rb_max    : f32,        // 24   scene-max cull radius (the grids' query)
    d_cut_d   : f32,        // 28   d_cut in occluder DIAMETERS (per pair: * 2 r_j)
    ao        : u32,        // 32   0 = shadows only (occ is light-independent)
    light     : vec3<f32>,  // 48   unit vector toward the light (align 16)
};
@group(0) @binding(1) var<uniform> P : Params;
// bodies = [c 3N][R 9N][alpha N][tmpl N][slot0 N][thread body NT][thread gfacet NT]
@group(0) @binding(2) var<storage, read> bodies : array<f32>;
// tmpl = [tri verts 9T][tri norms 3T][tri offs T][facet norms 3K][facet cents 3K]
//        [fan starts K][fan ends K][tri0 P+1][fac0 P+1][radius P][is_sphere P]
@group(0) @binding(3) var<storage, read> tmpl : array<f32>;
fn body_center(i: u32) -> vec3<f32> { let b = 3u * i;
    return vec3<f32>(bodies[b], bodies[b + 1u], bodies[b + 2u]); }
// body opacity alpha_j in [0, 1] (1 = opaque; the one-alpha principle)
fn body_alpha(i: u32) -> f32 { return bodies[12u * P.n_bodies + i]; }
// the body's template index (into the concatenated tables)
fn body_tmpl(i: u32) -> u32 { return u32(bodies[13u * P.n_bodies + i] + 0.5); }
// the body's first shading slot (its template's fan triangles, local)
fn body_slot0(i: u32) -> u32 { return u32(bodies[14u * P.n_bodies + i] + 0.5); }
// facet threads: (body, global facet) per thread, both as +0.5 floats
fn thread_body(gi: u32) -> u32 { return u32(bodies[15u * P.n_bodies + gi] + 0.5); }
fn thread_gfacet(gi: u32) -> u32 {
    return u32(bodies[15u * P.n_bodies + P.n_threads + gi] + 0.5); }
// mat3x3 columns are the uploaded ROWS of R, so m * v == R^T * v (local frame)
fn body_rotT(i: u32) -> mat3x3<f32> { let o = 3u * P.n_bodies + 9u * i;
    return mat3x3<f32>(vec3<f32>(bodies[o], bodies[o+1u], bodies[o+2u]),
                       vec3<f32>(bodies[o+3u], bodies[o+4u], bodies[o+5u]),
                       vec3<f32>(bodies[o+6u], bodies[o+7u], bodies[o+8u])); }
fn o_norm() -> u32 { return 9u * P.n_tris; }
fn o_off() -> u32 { return o_norm() + 3u * P.n_tris; }
fn o_fnorm() -> u32 { return o_off() + P.n_tris; }
fn o_fcent() -> u32 { return o_fnorm() + 3u * P.n_facets; }
fn o_fan0() -> u32 { return o_fcent() + 3u * P.n_facets; }
fn o_fan1() -> u32 { return o_fan0() + P.n_facets; }
fn o_tri0() -> u32 { return o_fan1() + P.n_facets; }
fn o_fac0() -> u32 { return o_tri0() + P.n_tmpl + 1u; }
fn o_rad() -> u32 { return o_fac0() + P.n_tmpl + 1u; }
fn o_sph() -> u32 { return o_rad() + P.n_tmpl; }
fn t_vert(g: u32, c: u32) -> vec3<f32> { let o = 9u * g + 3u * c;
    return vec3<f32>(tmpl[o], tmpl[o + 1u], tmpl[o + 2u]); }
fn t_norm(g: u32) -> vec3<f32> { let o = o_norm() + 3u * g;
    return vec3<f32>(tmpl[o], tmpl[o + 1u], tmpl[o + 2u]); }
fn t_off(g: u32) -> f32 { return tmpl[o_off() + g]; }
fn f_norm(k: u32) -> vec3<f32> { let o = o_fnorm() + 3u * k;
    return vec3<f32>(tmpl[o], tmpl[o + 1u], tmpl[o + 2u]); }
fn f_cent(k: u32) -> vec3<f32> { let o = o_fcent() + 3u * k;
    return vec3<f32>(tmpl[o], tmpl[o + 1u], tmpl[o + 2u]); }
fn f_fan0(k: u32) -> u32 { return u32(tmpl[o_fan0() + k] + 0.5); }
fn f_fan1(k: u32) -> u32 { return u32(tmpl[o_fan1() + k] + 0.5); }
fn t_tri0(t: u32) -> u32 { return u32(tmpl[o_tri0() + t] + 0.5); }
fn t_rad(t: u32) -> f32 { return tmpl[o_rad() + t]; }
fn t_is_sphere(t: u32) -> bool { return tmpl[o_sph() + t] > 0.5; }

// ---- the sphere pair equations (SPHERES.md A; every E* cited) ---------
// exact cosine-weighted, horizon-clipped occlusion of the shaded point
// (p with normal n_hat) by ONE sphere at rel = c_j - p of radius r
fn occ_sphere(rel : vec3<f32>, r : f32, n_hat : vec3<f32>) -> f32 {
    let d = length(rel);
    if (d <= r) { return 1.0; }              // E14: the point is enclosed
    let u = rel / d;                          // axis toward the sphere
    let mu = dot(n_hat, u);
    let st = r / d;                           // sin(theta): the disk radius
    if (mu >= st) { return st * st * mu; }    // E4: cap fully above
    if (mu <= -st) { return 0.0; }            // E14: fully below
    let ct = sqrt(max((d - r) * (d + r), 0.0)) / d;  // cos(theta), stable
    let sg = sqrt(max(1.0 - mu * mu, 0.0));   // sin(gamma), gamma = n^u
    let lam_s = acos(clamp(-(ct * mu) / (sg * st), -1.0, 1.0));  // E12
    let un = acos(clamp(ct / sg, -1.0, 1.0)); // lambda_n*, the horizon arc
    // E18: lambda_n* - sin(gamma) cos(theta) s = u(1-A) + A(u - sin u),
    // with u = lambda_n*, A = sin(gamma) cos(theta) -- no cancellation
    let A = sg * ct;
    let one_A = (st * st + mu * mu * ct * ct) / (1.0 + A);
    var ums = un - sin(un);                   // u - sin u, series when tiny
    if (un < 1e-2) { ums = un * un * un * (1.0 / 6.0) * (1.0 - un * un / 20.0); }
    return (st * st * mu * lam_s + un * one_A + A * ums) / PI;
}
// does sphere j block the ray p + tL, t > 0?  The exact quadratic E25,
// with the slab test's HIT_EPS semantics (touching contacts skipped)
fn sphere_blocks(rel : vec3<f32>, r : f32) -> bool {
    // rel = c_j - p;  per2 = |rel|^2 - (rel.L)^2 (the caller already
    // tested it against r) -- here the half-line interval
    let b = -dot(rel, P.light);
    let disc = r * r - (dot(rel, rel) - b * b);
    if (disc <= 0.0) { return false; }
    let sq = sqrt(disc);
    let t_out = -b + sq;
    return t_out >= max(-b - sq, 0.0) + 1e-7;
}

// ---- the convex-polyhedron pair equations (unchanged math) ------------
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
// {(x - pl).nl >= 0} and Lambert-sum the result (three vertices exactly;
// a fan's triangles sum to their facet's polygon).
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
// exact occlusion of shaded point p (normal n_hat) by body j: the front
// triangles of j's template clipped to the horizon (sphere: E13/E14)
fn occ_by(j : u32, p : vec3<f32>, n_hat : vec3<f32>) -> f32 {
    let tj = body_tmpl(j);
    let rj = t_rad(tj);
    // cull FIRST on world-space distance, at the OCCLUDER's own bound
    // (SPHERES.md E20: occ_j < (r_j/d)^2 for every configuration)
    let rel = p - body_center(j);
    let dc = P.d_cut_d * 2.0 * rj;
    if (dot(rel, rel) > dc * dc) { return 0.0; }
    if (t_is_sphere(tj)) { return occ_sphere(-rel, rj, n_hat); }
    let pl = body_rotT(j) * rel;   // p in j's local frame
    let nl = body_rotT(j) * n_hat;
    var occ_j = 0.0;
    let t0 = t_tri0(tj);
    let t1 = t_tri0(tj + 1u);
    for (var g = t0; g < t1; g = g + 1u) {
        // strict front test: excludes triangles of p's own body too
        if (dot(t_norm(g), pl) > t_off(g)) { occ_j = occ_j + tri_occ(g, pl, nl); }
    }
    return min(occ_j, 1.0);
}
// does body j block the ray p + tL, t > 0?  Exact slab test against a
// polyhedron's triangle planes / a sphere's quadratic (E25)
fn blocks(j : u32, p : vec3<f32>) -> bool {
    let tj = body_tmpl(j);
    let rj = t_rad(tj);
    let rel = body_center(j) - p;
    let dl = dot(rel, P.light);
    let per2 = dot(rel, rel) - dl * dl;
    if (per2 >= (rj + 1e-9) * (rj + 1e-9)) { return false; }  // off the ray
    if (t_is_sphere(tj)) { return sphere_blocks(rel, rj); }
    let pl = body_rotT(j) * (p - body_center(j));
    let Ll = body_rotT(j) * P.light;
    var lo_t = 0.0;
    var hi_t = 1e30;
    var miss = false;
    let t0 = t_tri0(tj);
    let t1 = t_tri0(tj + 1u);
    for (var g = t0; g < t1; g = g + 1u) {   // interval overlap of slabs
        let den = dot(t_norm(g), Ll);
        let num = t_off(g) - dot(t_norm(g), pl);
        if (den < -1e-12) { let t = num / den; if (t > lo_t) { lo_t = t; } }
        else if (den > 1e-12) { let t = num / den; if (t < hi_t) { hi_t = t; } }
        else if (num < -1e-9) { miss = true; }      // parallel plane, outside
    }
    return (!miss) && (hi_t >= lo_t + 1e-7);        // HIT_EPS skips touching
}
// ---- one candidate pair each, called by the scans below (and by the
// per-pixel pass).  The j == i skip lives in BOTH: a body must never
// occlude or shadow its own sample point.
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

