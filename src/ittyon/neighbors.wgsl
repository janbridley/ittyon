// The neighbor query: uniform-grid cell lists for the AO/shadow candidate
// pairs (built in NumPy by ao_gpu._cell_lists, uploaded as CSR starts +
// sorted body ids).  This file is the QUERY only -- which bodies are worth
// testing at all -- and knows nothing about what a body IS: it bins body
// CENTERS, so it is template-agnostic and carries over unchanged when a
// scene grows several different convex templates (planned; see the
// README's Scope): per-template radii then enter as the MAX over the
// scene, which only widens the candidate superset -- the kernel's own
// culls keep every result exact.
//
// Composition: ao.wgsl includes this file (a // #include line expanded by
// ittyon.load_wgsl) AFTER pairs.wgsl declared Params and the per-pair
// steps, so the scans below may call ao_step/sh_step and take the cull
// radii as parameters.  Binding numbers: 5-9 (the grids) and 10-11 (the
// per-body AO candidates), past pairs.wgsl's 1-3 and the raster's own
// uniform at 0 (raster.wgsl includes both files too); a pipeline that does
// not call a query drops its bindings from wgpu's auto layout.  Everything
// else here is self-declared: the list bindings and the Grids uniform.
//
// Two grids (ao_gpu builds both from the same body centers):
//   AO: 3D world-space cells; a shaded point walks the block of cells
//       whose boxes can touch its d_cut cull ball, boxes outside skipped.
//   shadows: 2D cells over centers projected on the plane through the
//       origin perpendicular to the light.  The light is DIRECTIONAL, so
//       every ray p + tL is a parallel line: the candidates are the
//       column of bodies over a disk of radius rb around p's projection,
//       unbounded forward -- captured exactly in 2D, for any light
//       direction (the basis comes with the grid).
// The lists are SUPERSETS of the pairs the kernel's own culls keep, and a
// skipped candidate multiplies both products by exactly 1.0, so the query
// changes no result, only the enumeration cost.
//
// The facet dispatch queries the AO grid per sample point (facet_pass has
// one thread per facet, so a block walk is cheap).  The SPHERE fragments
// cannot afford it: one fragment per pixel, millions of them, and the block
// around a surface point holds ~thousands of bodies of which ~150 can
// actually occlude.  So ao_gpu also RESOLVES the AO block walk once per BODY
// into a compact CSR candidate list (`ao_body_scan` below, bindings 10-11):
// the same bodies the walk would have visited for any point of that body,
// in the walk's own order (cell-major, ascending id within a cell), with
// every candidate that cannot reach a single one of its surface points
// dropped -- |c_j - c_i| > d_cut + r_i implies |p - c_j| > d_cut for every
// p on the body, where occ_by returns exactly 0.0 and ao_step multiplies by
// exactly 1.0.  Dropping a factor of 1.0 is exact, so the list changes no
// bit of the result; it only stops the fragment from re-deriving it.
// The AO list is LIGHT-INDEPENDENT (built once); the shadow half still
// queries the 2D grid per fragment -- its block is 7x7 cells with only a
// handful of bodies in it, so a per-body list would be a wider superset
// (r_i + rb instead of rb) of something already cheap.

struct Grids {
    ao_m   : u32,         // 0    AO block half-width (cells)
    ao_lo  : vec3<f32>,   // 16   AO grid origin (world)
    ao_c   : f32,         // 28   AO cell edge (world units)
    ao_n   : vec3<u32>,   // 32   AO grid dims (cells per axis)
    sh_e1  : vec3<f32>,   // 48   shadow plane basis: u axis (light frame)
    sh_c   : f32,         // 60   shadow cell edge (world units)
    sh_e2  : vec3<f32>,   // 64   shadow plane basis: v axis
    sh_nx  : u32,         // 76   shadow grid dims (u cells)
    sh_ny  : u32,         // 80   shadow grid dims (v cells)
    sh_m   : u32,         // 84   shadow block half-width (cells)
    sh_lou : f32,         // 88   shadow grid origin (u)
    sh_lov : f32,         // 92   shadow grid origin (v)
};
@group(0) @binding(5) var<storage, read> ao_start : array<u32>;  // CSR starts
@group(0) @binding(6) var<storage, read> ao_body : array<u32>;   // ids sorted by cell
@group(0) @binding(7) var<storage, read> sh_start : array<u32>;
@group(0) @binding(8) var<storage, read> sh_body : array<u32>;
@group(0) @binding(9) var<uniform> G : Grids;
// the AO block walk RESOLVED PER BODY (ao_gpu._ao_candidates): ao_cs[i] ..
// ao_cs[i + 1] are the candidates of body i, in the walk's own order
@group(0) @binding(10) var<storage, read> ao_cs : array<u32>;    // CSR starts (N+1)
@group(0) @binding(11) var<storage, read> ao_ci : array<u32>;    // candidate ids

// rem' = prod over the candidates of rem * (1 - min(alpha*occ, 1)): every
// body whose center cell block can reach p's d_cut ball, in cell order.
fn ao_scan(i : u32, p : vec3<f32>, n_hat : vec3<f32>, rem : f32, d_cut : f32) -> f32 {
    let inv = 1.0 / G.ao_c;
    let ci = vec3<i32>(max(floor((p - G.ao_lo) * inv), vec3<f32>(0.0)));
    let m = i32(G.ao_m);
    let dc2 = d_cut * d_cut;
    var r = rem;
    for (var du = -m; du <= m; du = du + 1) {
     for (var dv = -m; dv <= m; dv = dv + 1) {
      for (var dw = -m; dw <= m; dw = dw + 1) {
        let cc = ci + vec3<i32>(du, dv, dw);
        if (cc.x < 0 || cc.y < 0 || cc.z < 0) { continue; }
        if (cc.x >= i32(G.ao_n.x) || cc.y >= i32(G.ao_n.y) || cc.z >= i32(G.ao_n.z)) { continue; }
        // skip cells whose whole box lies outside the cull ball
        let blo = G.ao_lo + vec3<f32>(cc) * G.ao_c;
        let d = max(blo - p, max(p - (blo + vec3<f32>(G.ao_c)), vec3<f32>(0.0)));
        if (dot(d, d) > dc2) { continue; }
        let cell = u32(cc.x) * G.ao_n.y * G.ao_n.z + u32(cc.y) * G.ao_n.z + u32(cc.z);
        for (var k = ao_start[cell]; k < ao_start[cell + 1u]; k = k + 1u) {
            r = ao_step(ao_body[k], i, p, n_hat, r);
        }
      }
     }
    }
    return r;
}

// The same product over the per-body list: body i's own candidates only, so
// a sphere fragment iterates ~150 entries instead of visiting ~340 cells and
// testing ~1 000 bodies (the ones it skips are exactly the ones ao_step
// would have multiplied by 1.0).  The per-pair culls inside ao_step/occ_by
// still decide every pair.
fn ao_body_scan(i : u32, p : vec3<f32>, n_hat : vec3<f32>, rem : f32) -> f32 {
    var r = rem;
    for (var k = ao_cs[i]; k < ao_cs[i + 1u]; k = k + 1u) {
        r = ao_step(ao_ci[k], i, p, n_hat, r);
    }
    return r;
}

// S' = the shadow state after every body in the light-plane block around
// p's projection (each candidate's own slab test decides; the block square
// bounds the rb disk, so no further cull is needed here).
fn sh_scan(i : u32, p : vec3<f32>, S : f32) -> f32 {
    let q = vec2<f32>(dot(p, G.sh_e1), dot(p, G.sh_e2));
    let cu = vec2<i32>(max(floor((q - vec2<f32>(G.sh_lou, G.sh_lov)) / G.sh_c), vec2<f32>(0.0)));
    let m = i32(G.sh_m);
    var s = S;
    for (var du = -m; du <= m; du = du + 1) {
     for (var dv = -m; dv <= m; dv = dv + 1) {
        let cc = cu + vec2<i32>(du, dv);
        if (cc.x < 0 || cc.y < 0) { continue; }
        if (cc.x >= i32(G.sh_nx) || cc.y >= i32(G.sh_ny)) { continue; }
        let cell = u32(cc.x) * G.sh_ny + u32(cc.y);
        for (var k = sh_start[cell]; k < sh_start[cell + 1u]; k = k + 1u) {
            s = sh_step(sh_body[k], i, s, p);
            // an opaque blocker drove S to exactly 0: sh_step returns its
            // S untouched from there on (0 * (1 - a) = 0, the alpha-1 branch
            // answers 0.0), so stopping early is the same product
            if (s <= 0.0) { return s; }
        }
     }
    }
    return s;
}
