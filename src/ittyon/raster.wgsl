struct Uniforms {
    view_proj : mat4x4<f32>,  // ortho view-projection (w row = identity: c.w == 1)
    light     : vec4<f32>,    // xyz: world unit vector TO the light; w: light_scale
    ao        : vec4<f32>,    // x: sky brightness (0 = AO off)
    view      : vec4<f32>,    // z: HALF outline width in SCENE units
                              //     (<= 0: outlines off); x,y,w unused
    geom      : vec4<f32>,    // x: edge-table stride E (max polygon corners);
                              // y unused; z,w: clip.z -> scene-depth map
    bg        : vec4<f32>,    // xyz: background color; w: 1 = opaque background
};
@group(0) @binding(0) var<uniform> u : Uniforms;
// per shading slot (body * T + triangle), written by ao_gpu: [occ NS][S NS]
// with NS = N * T slots
@group(0) @binding(1) var<storage, read> facet : array<f32>;
// per TEMPLATE facet: E rows of (nx, ny, support, -), the unit INWARD
// in-plane normal and support of each polygon edge line (geometry's
// facet_edge_table; padding rows carry support = -1e30).  Keyed by the
// ORIGINAL hull polygons, so a facet's fan subdivision draws no ink.
@group(0) @binding(2) var<storage, read> edge_tab : array<f32>;
struct VSIn {
    @location(0) position : vec3<f32>, @location(1) normal : vec3<f32>,
    @location(2) color : vec3<f32>,    @location(3) slot : u32,
    @location(4) alpha : f32,          @location(5) uv : vec2<f32>,
    @location(6) facet_id : u32,
};
struct VSOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) normal : vec3<f32>, @location(1) color : vec3<f32>,
    @location(2) ao : f32,            @location(3) shadow : f32,
    @location(4) alpha : f32,         @location(5) uv : vec2<f32>,
    @location(6) @interpolate(flat) slot : u32,
    @location(7) @interpolate(flat) facet_id : u32,
};
@vertex
fn vs(in : VSIn) -> VSOut {
    var out : VSOut;
    out.clip = u.view_proj * vec4<f32>(in.position, 1.0);
    out.normal = in.normal;
    out.color = in.color;
    out.ao = 1.0 - clamp(facet[in.slot], 0.0, 1.0);    // accessibility a(p)
    out.shadow = facet[arrayLength(&facet) / 2u + in.slot];  // S(p)
    out.alpha = in.alpha;
    out.slot = in.slot;
    out.uv = in.uv;
    out.facet_id = in.facet_id;
    return out;
}
// Tachyon shading shared by every fragment path (see render.py for constants)
fn shaded(in : VSOut, front : bool) -> vec3<f32> {
    var n = normalize(in.normal);
    if (!front) { n = -n; }              // Tachyon flips the normal to the ray
    let ndl = dot(n, normalize(u.light.xyz));
    let lam = select(0.0, ndl, ndl > 0.001959);         // MINCONTRIB gate
    let shade = 0.3 + 0.8 * (u.light.w * 0.9 * lam * in.shadow + u.ao.x * in.ao);
    return clamp(in.color * shade, vec3<f32>(0.0), vec3<f32>(1.0));
}
// ink coverage of the facet outline at this fragment.  The interpolated uv
// is the rigid facet-plane coordinate (the ORIGINAL hull polygon's frame,
// shared by every fan triangle of the facet), so L = dot(nn, uv) - c is the
// exact WORLD distance to the polygon's edge LINE (scene units -- the width
// is resolution independent, like fresnel's outline_width); dividing by
// |screen gradient of L| (from dpdx/dpdy of uv) turns the coverage ramp
// back into pixels.  min over the facet's edges = distance to the convex
// boundary: shared facet junctions ink symmetrically (half width per side,
// edge_width in total), corners miter, and the facet's own fan diagonals
// are no edge line of the table, so subdivisions stay uninked.  Grazing
// facets degrade to thin/no ink (division by a vanishing Jacobian
// determinant never appears).
fn edge_cov(uv : vec2<f32>, facet_id : u32) -> f32 {
    if (u.view.z <= 0.0) { return 0.0; }                 // outlines disabled
    let E = u32(u.geom.x + 0.5);
    let base = facet_id * E * 4u;
    var cov = 0.0;
    for (var j = 0u; j < E; j = j + 1u) {
        let o = base + 4u * j;
        let c = edge_tab[o + 2u];
        if (c < -1e29) { continue; }                     // padding slot
        let nn = vec2<f32>(edge_tab[o], edge_tab[o + 1u]);
        let L = dot(nn, uv) - c;                         // scene units
        // exact pixel-area coverage of the half-space {L <= width}: the
        // distance in px converted to a unit ramp, the box filter
        let g = vec2<f32>(dot(nn, dpdx(uv)), dot(nn, dpdy(uv)));
        let gl = max(length(g), 1e-20);                  // scene units / px
        cov = max(cov, clamp((u.view.z - L) / gl + 0.5, 0.0, 1.0));
    }
    return cov;
}
// -- pass 1: opaque triangles.  Target 0 is the quantized color; target 1 is
// the coverage revealage, cleared 1 and multiplied by (1 - src.a) = 0 per
// covered sample (opaque fragments carry alpha = 1).
struct OpaqueOut {
    @location(0) color : vec4<f32>,
    @location(1) cover : vec4<f32>,
};
fn opaque_body(in : VSOut, front : bool, ink_uv : vec2<f32>) -> OpaqueOut {
    // outline darkens the COLOR only (it multiplies the shaded color before
    // tachyon's trunc(255 c) quantization); alpha, MSAA coverage and both
    // revealage products are untouched.  cov = 0 multiplies by exactly 1.0:
    // every byte is the plain render's when the outlines are off.
    let q = floor(shaded(in, front) * (1.0 - edge_cov(ink_uv, in.facet_id)) * 255.0) / 255.0;
    return OpaqueOut(vec4<f32>(q, 1.0), vec4<f32>(1.0));
}
@fragment
fn fs_opaque(in : VSOut, @builtin(front_facing) front : bool) -> OpaqueOut {
    return opaque_body(in, front, in.uv);
}
// -- pass 2: translucent triangles, back-face culled, depth-tested against
// the opaque pass.  accum += w(z, alpha)*(alpha*c, alpha) additively;
// Rtl and Rcov (the loaded coverage revealage) both multiply by (1 - alpha).
// The ink (opt-in) scales the accumulated COLOR only -- w, alpha and both
// revealage products stay untouched, so the composite's alpha stays exact.
struct TransOut {
    @location(0) accum : vec4<f32>,   // (w*alpha*c, w*alpha)
    @location(1) rtl   : vec4<f32>,   // src.a = alpha: dst *= (1 - alpha)
    @location(2) rcov  : vec4<f32>,
};
fn trans_body(in : VSOut, front : bool) -> TransOut {
    let a = clamp(in.alpha, 0.0, 1.0);
    // z: linear eye depth normalized to the SCENE's depth extent (not the
    // projection bracket, which compresses toward 1 when far >> scene depth).
    let z = clamp(in.clip.z * u.geom.z + u.geom.w, 0.0, 1.0);
    let w = a * max(0.5, 2.0 - z);       // the mild 2:1 depth tilt
    let c = shaded(in, front);  // ink is opaque-bodies-only by design
    let rev = vec4<f32>(0.0, 0.0, 0.0, a);
    return TransOut(vec4<f32>(w * a * c, w * a), rev, rev);
}
@fragment
fn fs_trans(in : VSOut, @builtin(front_facing) front : bool) -> TransOut {
    return trans_body(in, front);
}
// -- pass 3 (on-screen draws): the fullscreen composite (render_rgba does
// the same math on the CPU after readback; see _composite there)
@group(0) @binding(1) var texQ : texture_2d<f32>;
@group(0) @binding(2) var texAccum : texture_2d<f32>;
@group(0) @binding(3) var texRtl : texture_2d<f32>;
@group(0) @binding(4) var texRcov : texture_2d<f32>;
@vertex
fn vs_full(@builtin(vertex_index) vi : u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[vi], 0.0, 1.0);
}
@fragment
fn fs_full(@builtin(position) frag : vec4<f32>) -> @location(0) vec4<f32> {
    let xy = vec2<i32>(frag.xy);
    let q = textureLoad(texQ, xy, 0);        // resolved opaque color, coverage-premultiplied
    let acc = textureLoad(texAccum, xy, 0);  // (sum w*alpha*c, sum w*alpha)
    let rtl = textureLoad(texRtl, xy, 0).x;  // translucent-only transmittance
    let rcov = textureLoad(texRcov, xy, 0).x;  // rtl * (1 - opaque coverage)
    let cov = q.a;
    var qs = vec3<f32>(0.0);
    if (cov > 0.0) { qs = q.rgb / max(cov, 1.0 / 255.0); }  // straight opaque color
    var chat = vec3<f32>(0.0);
    if (acc.a > 0.0) { chat = acc.rgb / acc.a; }  // alpha-weighted average layer color
    let a = clamp(1.0 - rcov, 0.0, 1.0);    // exact total opacity, per MSAA sample
    // chat*(1-rtl): translucent over everything behind it; (rtl - rcov): the
    // samples the opaque body won; rcov: the background.
    let prem = chat * (1.0 - rtl) + vec3<f32>(rtl - rcov) * qs + vec3<f32>(rcov) * u.bg.xyz;
    var af = a;
    if (u.bg.w > 0.5) { af = 1.0; }         // opaque background: alpha byte 255
    var straight = vec3<f32>(0.0);
    if (af > 0.0) { straight = prem / af; }
    return vec4<f32>(floor(clamp(straight, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0 + 0.5) / 255.0,
                     floor(clamp(af, 0.0, 1.0) * 255.0 + 0.5) / 255.0);
}
