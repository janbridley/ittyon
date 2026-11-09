// The AO + shadow physics for MIXED scenes of convex polyhedra and
// analytic spheres: see pairs.wgsl (the shared closed forms), included
// below with its neighbor query.  This file owns the two DISPATCH SHAPES:
// the facet pass (one thread per polygon facet sample point; flat shading,
// the fan replicated across triangle slots) and -- for the analytic
// spheres -- nothing at all: their AO/shadows are evaluated PER FRAGMENT
// in raster.wgsl, where each sphere's exact hit point is known.
@group(0) @binding(4) var<storage, read_write> res : array<f32>;  // [occ NS][S NS]

// the pair physics and its cell-list query, expanded by ittyon.load_wgsl
// #include "pairs.wgsl"
// #include "neighbors.wgsl"

// ---- the flat-shading samples (polyhedron facets only) ----------------
@compute @workgroup_size(128)
fn facet_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let gi = gid.x;
    if (gi >= P.n_threads) { return; }
    let i = thread_body(gi);            // the body
    let gf = thread_gfacet(gi);         // its facet (global template index)
    let Ri = transpose(body_rotT(i));   // local -> world
    let p = body_center(i) + Ri * f_cent(gf);    // facet centroid = shaded point
    let n_hat = Ri * f_norm(gf);
    var rem = 1.0;                      // prod_j (1 - alpha_j*occ_j)
    if (P.ao != 0u) {
        rem = ao_scan(i, p, n_hat, rem, P.d_cut_d * 2.0 * P.rb_max);
    }
    var S = sh_scan(i, p, 1.0);
    // one shade per facet, written to EVERY triangle of its fan: the
    // soup's slots are per triangle, and coplanar simplices shade
    // identically (flat shading's contract)
    let occ = 1.0 - rem;
    let base = body_slot0(i);
    for (var t = f_fan0(gf); t < f_fan1(gf); t = t + 1u) {
        res[base + t] = occ;
        res[P.n_slots + base + t] = S;
    }
}
