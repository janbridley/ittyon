struct Uniforms {                // _layout.UNIFORMS packs the same bytes
    view_proj : mat4x4<f32>,  // 0    ortho view-projection (w row = identity: c.w == 1)
    light     : vec4<f32>,    // 64   xyz: unit vector TO the light; w: light_scale
    ao        : vec4<f32>,    // 80   x: sky brightness (0 = AO off)
    view      : vec4<f32>,    // 96   z: HALF outline width in SCENE units
                              //      (<= 0: outlines off); x,y,w unused
    geom      : vec4<f32>,    // 112  x: edge-table stride E (max polygon corners);
                              //      y: MSAA sample count (the shade pass's id loop);
                              //      z,w: clip.z -> scene-depth map
    bg        : vec4<f32>,    // 128  xyz: background color; w: 1 = opaque background
    cam0      : vec4<f32>,    // 144  eye.xyz, vfov (vertical half-extent, world)
    cam1      : vec4<f32>,    // 160  right.xyz, aspect (w/h)
    cam2      : vec4<f32>,    // 176  up.xyz, width in pixels
    cam3      : vec4<f32>,    // 192  fwd.xyz (INTO the scene), height px
};
@group(0) @binding(0) var<uniform> u : Uniforms;
// the shared pair physics (pairs.wgsl: Params at 1, bodies at 2, the
// template tables at 3) and its neighbor query (neighbors.wgsl, 5-9):
// the sphere fragments evaluate their OWN AO and shadows at the exact
// hit point, so a rim shared by two spheres shades each correctly
// #include "pairs.wgsl"
// #include "neighbors.wgsl"
// per shading slot (body * T + triangle), written by ao_gpu: [occ NS][S NS]
// with NS = N * T slots
@group(0) @binding(13) var<storage, read> facet : array<f32>;
// per TEMPLATE facet: E rows of (nx, ny, support, -), the unit INWARD
// in-plane normal and support of each polygon edge line (geometry's
// facet_edge_table; padding rows carry support = -1e30).  Keyed by the
// ORIGINAL hull polygons, so a facet's fan subdivision draws no ink.
@group(0) @binding(14) var<storage, read> edge_tab : array<f32>;
// the per-sample sphere-winner ids the sphere cover pass writes (a
// multisampled rgba16uint texture; binding 12, past neighbors.wgsl's 5-11)
@group(0) @binding(12) var texG : texture_multisampled_2d<u32>;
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
// Tachyon's shade (render.py pins the constants), shared by every
// fragment path: the Lambert term gates at MINCONTRIB and the AO term
// replaces the headlight's ambient.
fn tachyon(color : vec3<f32>, ndl : f32, s : f32, a : f32) -> vec3<f32> {
    let lam = select(0.0, ndl, ndl > 0.001959);         // MINCONTRIB gate
    let shade = 0.3 + 0.8 * (u.light.w * 0.9 * lam * s + u.ao.x * a);
    return clamp(color * shade, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn shaded(in : VSOut, front : bool) -> vec3<f32> {
    var n = normalize(in.normal);
    if (!front) { n = -n; }              // Tachyon flips the normal to the ray
    return tachyon(in.color, dot(n, normalize(u.light.xyz)), in.shadow, in.ao);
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
// the one composite every WBOIT draw ends in, on and off screen)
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
    // q.a is the exact per-sample UNION of the opaque layer (the triangle
    // alpha OR the sphere coverage the cover pass wrote, sample by sample --
    // not a composition of two independently averaged coverages)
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

// ---- analytic spheres (SPHERES.md F): never meshed --------------------
// One sprite per sphere: the vertex shader emits a screen-space quad of
// the exact orthographic disk (plus a pixel of margin for the analytic
// AA); the fragments do closed-form ray-sphere, exact coverage and depth.
// The draw runs in TWO passes so the pair physics (the expensive part)
// runs only for the surface that won each MSAA sample:
//   pass 1 (cover): every fragment solves its exact hit ONCE and writes
//     its per-sample depth, the coverage target, the coverage revealage
//     (trans scenes), its BODY ID into a multisampled u32 target and a 1
//     into the color target's alpha -- no shaded color, no physics.  The
//     id write is depth-gated and alpha-to-coverage masked exactly like
//     the color write it stands in for, so the target holds, per sample,
//     the sphere that won it; the alpha write ORs the sphere's coverage
//     into the triangles' (both plain 0/1 per sample), so the resolved
//     alpha is the opaque layer's exact per-sample union.
//   pass 2 (shade): the sprites are redrawn in REVERSE instance order,
//     depth-tested less-EQUAL without write (each winner compares against
//     the depth it stored in pass 1), and a fragment runs the exact pair
//     product at its own hit point ONLY when its id owns a sample of the
//     pixel.  In a close packing the quads overlap ~8x, so ~7 of 8
//     fragments discard after four texture loads instead of walking the
//     AO candidate list; a rim shared by two spheres still shades each
//     owner correctly (its own hit point, its own pair math).
// Byte semantics versus the former single pass: the depth attachment, the
// coverage target and the revealage are written by the SAME expressions
// under the SAME strict-less test in pass 1; pass 2's last writer at a
// sample is pass 1's first-passing fragment (the reverse order restores
// the strict-less tie-break at exact depth ties), so the resolved bytes
// are unchanged.

// the unit quad (two triangles) every analytic instance rasterizes, and
// an instance's NDC half-extents: the radius in NDC (x through the aspect
// ratio) padded 1.5 px for the analytic AA
const QUAD = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
fn quad_half(r : f32) -> vec2<f32> {
    return vec2<f32>(r / (u.cam0.w * u.cam1.w) + 1.5 / u.cam2.w,
                     r / u.cam0.w + 1.5 / u.cam3.w);
}

struct SpriteIn {
    @location(0) p : vec3<f32>,   // world center
    @location(1) r : f32,         // radius
    @location(2) c : vec3<f32>,   // color
    @location(3) a : f32,         // opacity (1 = opaque)
    @location(4) id : u32,        // BODY index (the per-pixel pass's j == i)
};
struct SpriteOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) @interpolate(flat) id : u32,
    @location(1) @interpolate(flat) center : vec3<f32>,
    @location(2) @interpolate(flat) radius : f32,
    @location(3) @interpolate(flat) color : vec3<f32>,
    @location(4) @interpolate(flat) alpha : f32,
};
// the same payload as the fragments' input (the position builtin belongs
// to the vertex output alone; the fragments take it as a parameter)
struct SpritePayload {
    @location(0) @interpolate(flat) id : u32,
    @location(1) @interpolate(flat) center : vec3<f32>,
    @location(2) @interpolate(flat) radius : f32,
    @location(3) @interpolate(flat) color : vec3<f32>,
    @location(4) @interpolate(flat) alpha : f32,
};
@vertex
fn vs_sprite(in : SpriteIn, @builtin(vertex_index) vi : u32,
             @builtin(instance_index) ii : u32) -> SpriteOut {
    var quad = QUAD;
    let h = quad_half(in.r);
    var out : SpriteOut;
    let c = u.view_proj * vec4<f32>(in.p, 1.0);
    out.clip = vec4<f32>(c.xy + quad[vi] * h, c.zw);
    out.id = in.id; out.center = in.p; out.radius = in.r;
    out.color = in.c; out.alpha = in.a;
    return out;
}
// the pixel-center ortho ray origin (world), matching ao.wgsl's pixel_ray
fn pixel_origin(frag : vec4<f32>) -> vec3<f32> {
    let nx = 2.0 * frag.x / u.cam2.w - 1.0;
    let ny = 1.0 - 2.0 * frag.y / u.cam3.w;
    return u.cam0.xyz + u.cam1.xyz * (nx * u.cam0.w * u.cam1.w)
                      + u.cam2.xyz * (ny * u.cam0.w);
}
// antiderivative of sqrt(r^2 - u^2) (E30's G)
fn seg_G(x : f32, r : f32) -> f32 {
    let xx = clamp(x, -r, r);
    return 0.5 * (xx * sqrt(max(r * r - xx * xx, 0.0))
                  + r * r * asin(clamp(xx / r, -1.0, 1.0)));
}
// F(x, y): the area of {u <= x, v <= y, u^2 + v^2 <= r^2} (E30's corner fn)
fn corner_F(x : f32, y : f32, r : f32) -> f32 {
    let q = sqrt(max(r * r - y * y, 0.0));
    if (y >= 0.0) {
        var f = 2.0 * (seg_G(min(x, -q), r) - seg_G(-r, r));
        if (x > -q) {
            f = f + y * (min(x, q) + q) + seg_G(min(x, q), r) - seg_G(-q, r);
        }
        if (x > q) { f = f + 2.0 * (seg_G(x, r) - seg_G(q, r)); }
        return f;
    }
    if (x <= -q) { return 0.0; }
    return y * (min(x, q) + q) + seg_G(min(x, q), r) - seg_G(-q, r);
}
// E30: the exact area of the pixel square {x1..x2, y1..y2} inside the disk
// of radius rp (the corner-antiderivative inclusion-exclusion).
fn disc_area(x1 : f32, x2 : f32, y1 : f32, y2 : f32, rp : f32) -> f32 {
    let area = corner_F(x2, y2, rp) - corner_F(x1, y2, rp)
             - corner_F(x2, y1, rp) + corner_F(x1, y1, rp);
    return clamp(area, 0.0, 1.0);
}
// everything a sphere fragment needs, at the pixel CENTER ray: the exact
// hit point and normal (E27/E28, or the silhouette point when the center
// ray misses the covered pixel), the depth along the view ray, and the E30
// disk-pixel overlap.  ONE solve serves the coverage test, the shading and
// the depth: the fragments used to run the same quadratic up to three
// times, and the same floats come out (the expressions below are the ones
// sphere_px/sphere_pn evaluated).
struct Hit {
    p   : vec3<f32>,   // the shading point (E27 hit or the silhouette ring)
    n   : vec3<f32>,   // (p - center)/r on a hit, the ring normal on a miss
    cov : f32,         // E30 disk-pixel overlap (0 = the disk misses this pixel)
};
fn sphere_hit(in : SpritePayload, frag : vec4<f32>, exact_cov : bool) -> Hit {
    // Pixels are square (the frame spans 2*vfov over H and 2*vfov*aspect
    // over aspect*H), so the orthographic disk is a CIRCLE in pixel space
    // and E30 applies directly.
    let o = pixel_origin(frag);
    let fwd = u.cam3.xyz;
    let m = o - in.center;
    let mv = dot(m, fwd);
    let q = m - mv * fwd;                    // the ray's offset from center
    let q2 = dot(q, q);
    let inv = u.cam3.w / (2.0 * u.cam0.w);   // pixels per world unit
    let rel = in.center - u.cam0.xyz;
    let cx = 0.5 * u.cam2.w + dot(rel, u.cam1.xyz) * inv;
    let cy = 0.5 * u.cam3.w - dot(rel, u.cam2.xyz) * inv;
    let rp = in.radius * inv;                // the disk radius, in pixels
    let x1 = frag.x - 0.5 - cx;              // the pixel rect about (cx, cy)
    let x2 = frag.x + 0.5 - cx;
    let y1 = frag.y - 0.5 - cy;
    let y2 = frag.y + 0.5 - cy;
    var cov : f32;
    if (exact_cov) {                          // the translucent path: exact
        cov = disc_area(x1, x2, y1, y2, rp);
    } else {
        // Opaque spheres use cov ONLY as the alpha-to-coverage mask source
        // and the depth write mask, so a pixel wholly inside the disk may
        // answer 1 instead of the corner sum's 1-2e-7 (same k/4 mask: the
        // sample thresholds are 1/4, 1/2, 3/4) -- and a pixel wholly outside
        // may answer 0, which discards.  Only the RIM (a few percent of the
        // pixels) runs the four asin-antiderivatives.
        let fx = max(x1 * x1, x2 * x2);       // farthest corner, squared
        let fy = max(y1 * y1, y2 * y2);
        let dx = select(min(x1 * x1, x2 * x2), 0.0, x1 <= 0.0 && x2 >= 0.0);
        let dy = select(min(y1 * y1, y2 * y2), 0.0, y1 <= 0.0 && y2 >= 0.0);
        if (fx + fy <= rp * rp) { cov = 1.0; }
        else if (dx + dy < rp * rp) { cov = disc_area(x1, x2, y1, y2, rp); }
        else { cov = 0.0; }
    }
    var p : vec3<f32>;
    var n : vec3<f32>;
    if (q2 < in.radius * in.radius) {
        let t = -mv - sqrt(in.radius * in.radius - q2);   // E27 front hit
        p = o + t * fwd;
        n = (p - in.center) / in.radius;                     // E28
    } else {
        let nh = normalize(q);                // the tangent-ring point
        p = in.center + in.radius * nh;
        n = nh;
    }
    return Hit(p, n, cov);
}
// -- sphere pass 1 (the COVER pass): the exact hit, the per-sample depth,
// the coverage target, the coverage revealage (trans scenes), the body id
// and a 1 into the COLOR target's alpha -- no shaded color, no physics.
// The id and alpha-1 writes ride the same depth test and alpha-to-coverage
// mask a color write would, so per MSAA sample the targets hold the sphere
// that WON it (gid, 0 = none) and the exact UNION of the opaque layer's
// coverage: the triangles wrote alpha 1 at their samples, this pass writes
// 1 (replace; dst is only ever 0 or 1, so replace == OR) at the spheres',
// and the MSAA resolve averages the per-sample truth.  Composing two
// independently averaged coverages instead (cs + (1 - cs) * a_tri) errs by
// up to one sample wherever a sphere rim covers the samples a triangle
// edge misses.
struct SCoverOut {  // attachment 0 must be float/unorm: a2c needs it (Metal)
    // cover.rgb = 1 per covered sample; cover.a = the E30 coverage, the
    // ALPHA-TO-COVERAGE mask source (the a2c alpha comes from attachment
    // 0's output, which in this pass is the coverage target, not a color)
    // gid packs body id + 1 into the target's two u16 channels (lo, hi):
    // rgba16uint is the only renderable-and-multisampled uint format, and
    // r32/rgba32uint cannot be multisampled -- the packing lifts the
    // winner id past 65 534 to the full u32 (0 in both channels = none,
    // unambiguous: a winner stores id + 1 >= 1)
    @location(0) cover : vec4<f32>,
    @location(1) gid : vec4<u32>,        // (id + 1) lo 16, hi 16; 0 = none
    // alpha := 1 at the covered samples, rgb unused (src factor zero):
    // the opaque layer's per-sample UNION, OR'd with the triangles' 1s
    @location(2) uni : vec4<f32>,
    @builtin(frag_depth) depth : f32,
};
fn scover_body(in : SpritePayload, frag : vec4<f32>) -> SCoverOut {
    let h = sphere_hit(in, frag, false);
    if (h.cov <= 0.0) { discard; }
    var out : SCoverOut;
    let winner = in.id + 1u;             // 0 is the clear value: none
    out.gid = vec4<u32>(winner & 0xFFFFu, winner >> 16u, 0u, 0u);
    out.cover = vec4<f32>(1.0, 1.0, 1.0, h.cov);
    out.uni = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    out.depth = (u.view_proj * vec4<f32>(h.p, 1.0)).z;
    return out;
}
@fragment
fn fs_scover(in : SpritePayload, @builtin(position) frag : vec4<f32>) -> SCoverOut {
    return scover_body(in, frag);
}
// the same fragment when translucent geometry exists: also zero the
// coverage revealage where this opaque sphere covered the sample
struct SCoverCoverOut {
    @location(0) cover : vec4<f32>,
    @location(1) gid : vec4<u32>,
    @location(2) zero : vec4<f32>,       // rcov := 0 where the sphere is opaque
    @location(3) uni : vec4<f32>,        // alpha := 1: the union's sphere half
    @builtin(frag_depth) depth : f32,
};
@fragment
fn fs_scover_cover(in : SpritePayload, @builtin(position) frag : vec4<f32>) -> SCoverCoverOut {
    let b = scover_body(in, frag);
    return SCoverCoverOut(b.cover, b.gid, vec4<f32>(0.0), b.uni, b.depth);
}
// -- sphere pass 2 (the SHADE pass): a fragment shades (the exact AO and
// shadow of THIS sphere at THIS pixel's hit point -- the same pair steps
// the facet dispatch runs) only when its body owns a sample of the pixel.
// The fragment alpha is the a-to-c mask source (the exact E30 coverage),
// so this fragment writes only its own MSAA samples -- exactly an MSAA
// triangle: uncovered samples keep the opaque content behind (REPLACE
// blend), and the depth mask keeps the behind geometry's samples.
fn owns_sample(id : u32, frag : vec4<f32>) -> bool {
    let xy = vec2<i32>(frag.xy);
    let want = id + 1u;                  // packed lo/hi (see SCoverOut)
    let n = i32(u.geom.y + 0.5);         // the MSAA sample count (render.py)
    for (var s = 0; s < n; s = s + 1) {
        let g = textureLoad(texG, xy, s);
        if (g.r + (g.g << 16u) == want) { return true; }
    }
    return false;
}
struct SShadeOut {
    @location(0) color : vec4<f32>,      // (q, cov): REPLACE at masked samples
    @builtin(frag_depth) depth : f32,
};
@fragment
fn fs_sshade(in : SpritePayload, @builtin(position) frag : vec4<f32>) -> SShadeOut {
    // the ownership test first: a hidden fragment (7 of 8 in a close
    // packing) exits after four texture loads, without solving its hit
    if (!owns_sample(in.id, frag)) { discard; }
    let h = sphere_hit(in, frag, false);
    if (h.cov <= 0.0) { discard; }
    let q = floor(sphere_shade(in, h.p, h.n) * 255.0) / 255.0;  // tachyon trunc
    var out : SShadeOut;
    out.color = vec4<f32>(q, h.cov);
    // The TEST depth is the cover pass's value relaxed by a few dozen ulps:
    // the two entry points compile the same expression independently, and a
    // 1-ulp difference would make a winner fail less-equal against the
    // depth it stored itself.  The bias is far below any meaningful depth
    // separation, and the REVERSED instance order still gives an
    // epsilon-close pair to the cover pass's first-drawn winner.
    out.depth = (u.view_proj * vec4<f32>(h.p, 1.0)).z * (1.0 - 1e-5);
    return out;
}
// the Tachyon shade of one sphere fragment: the exact AO and shadow of
// THIS sphere at THIS pixel's hit point -- the same pair steps the facet
// dispatch runs, evaluated in the fragment (per sphere, so a rim's two
// surfaces never share a shade).  The AO candidates are the body's OWN
// list (ao_body_scan: the block walk resolved once per body); the shadow
// candidates are the 2D light-plane block around the hit point (sh_scan).
fn sphere_shade(in : SpritePayload, p : vec3<f32>, n_in : vec3<f32>) -> vec3<f32> {
    let n = normalize(n_in);                // already toward the camera
    let rem = ao_body_scan(in.id, p, n, 1.0);
    let a = 1.0 - clamp(1.0 - rem, 0.0, 1.0);   // accessibility = rem
    let S = sh_scan(in.id, p, 1.0);
    return tachyon(in.color, dot(n, normalize(u.light.xyz)), S, a);
}
// -- the translucent sphere pass (a ghost sphere): the WBOIT accumulation
// with the exact analytic coverage as part of the layer's opacity, depth-
// tested against the opaque pass without write (like fs_trans; no
// frag_depth here -- a depth-writing shader cannot skip the write)
struct STransOut {
    @location(0) accum : vec4<f32>,   // += w*(a*c)*(shade, 1)
    @location(1) rtl   : vec4<f32>,   // src.a = a*cov: dst *= (1 - a*cov)
    @location(2) rcov  : vec4<f32>,
};
@fragment
fn fs_strans(in : SpritePayload, @builtin(position) frag : vec4<f32>) -> STransOut {
    // a ghost sphere's coverage multiplies its opacity, so it takes E30's
    // corner sum EXACTLY, every pixel (no interior shortcut): the over
    // operator's result has no mask to hide a 1e-7 in
    let h = sphere_hit(in, frag, true);
    if (h.cov <= 0.0) { discard; }
    let clip = u.view_proj * vec4<f32>(h.p, 1.0);
    let a = clamp(in.alpha, 0.0, 1.0) * h.cov;  // the layer's effective opacity
    let z = clamp(clip.z * u.geom.z + u.geom.w, 0.0, 1.0);
    let w = a * max(0.5, 2.0 - z);             // the mild 2:1 depth tilt
    let c = sphere_shade(in, h.p, h.n);
    let rev = vec4<f32>(0.0, 0.0, 0.0, a);
    return STransOut(vec4<f32>(w * a * c, w * a), rev, rev);
}

// ---- analytic capsules (spherocylinders): bonds, cell outlines --------
// Never meshed, NO physics: a(p) = S(p) = 1 -- no AO, no shadows, no
// dispatch (occlusion through the depth test alone), ONE pass (the shade
// is a few ALU ops).  The hit is the orthographic spherocylinder
// intersection (fresnel's lineage, common/IntersectCylinder.h): the
// capped lateral quadratic plus the two cap hemispheres, smallest t > 0.

struct CapsuleIn {
    @location(0) p0 : vec3<f32>,  // world axis endpoints, radius, color
    @location(1) p1 : vec3<f32>,  // (capsules are opaque)
    @location(2) r : f32,
    @location(3) c : vec3<f32>,
};
struct CapsuleOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) @interpolate(flat) p0 : vec3<f32>,
    @location(1) @interpolate(flat) p1 : vec3<f32>,
    @location(2) @interpolate(flat) radius : f32,
    @location(3) @interpolate(flat) color : vec3<f32>,
};
// the same payload as the fragments' input (SpritePayload's arrangement)
struct CapsulePayload {
    @location(0) @interpolate(flat) p0 : vec3<f32>,
    @location(1) @interpolate(flat) p1 : vec3<f32>,
    @location(2) @interpolate(flat) radius : f32,
    @location(3) @interpolate(flat) color : vec3<f32>,
};
@vertex
fn vs_capsule(in : CapsuleIn, @builtin(vertex_index) vi : u32,
              @builtin(instance_index) ii : u32) -> CapsuleOut {
    var quad = QUAD;
    // the quad: the NDC AABB of the projected stadium, padded a pixel like
    // vs_sprite; z is the NEARER endpoint's depth (frag_depth overwrites)
    let h = quad_half(in.r);
    let c0 = u.view_proj * vec4<f32>(in.p0, 1.0);
    let c1 = u.view_proj * vec4<f32>(in.p1, 1.0);
    let lo = min(c0.xy, c1.xy) - h;
    let hi = max(c0.xy, c1.xy) + h;
    var out : CapsuleOut;
    out.clip = vec4<f32>(0.5 * (lo + hi) + quad[vi] * (0.5 * (hi - lo)),
                         min(c0.z, c1.z), 1.0);
    out.p0 = in.p0; out.p1 = in.p1; out.radius = in.r; out.color = in.c;
    return out;
}
// the pixel square's box-filtered coverage by the silhouette, in px.  No
// closed form exists for rect n stadium: the shortcuts are exact (distance
// is 1-Lipschitz; the square's half-diagonal is 0.70711 px), the ramp is
// the straight-edge box filter -- exact on the straight sides, the tangent
// plane at the cap arcs (< 1/(6 rp); MC-validated in tests)
fn capsule_cov(in : CapsulePayload, frag : vec4<f32>) -> f32 {
    let inv = u.cam3.w / (2.0 * u.cam0.w);   // pixels per world unit
    let r0 = in.p0 - u.cam0.xyz;
    let r1 = in.p1 - u.cam0.xyz;
    let a = vec2<f32>(0.5 * u.cam2.w + dot(r0, u.cam1.xyz) * inv,
                      0.5 * u.cam3.w - dot(r0, u.cam2.xyz) * inv);
    let b = vec2<f32>(0.5 * u.cam2.w + dot(r1, u.cam1.xyz) * inv,
                      0.5 * u.cam3.w - dot(r1, u.cam2.xyz) * inv);
    let ab = b - a;   // a zero-length axis degenerates to the disk below
    let t = clamp(dot(frag.xy - a, ab) / max(dot(ab, ab), 1e-30), 0.0, 1.0);
    let d = distance(frag.xy, a + t * ab);
    let rp = in.radius * inv;
    if (d <= rp - 0.70711) { return 1.0; }   // the whole square is inside
    if (d >= rp + 0.70711) { return 0.0; }   // the whole square is outside
    return clamp(rp - d + 0.5, 0.0, 1.0);
}
// the exact hit (or the nearest silhouette point on a miss) and the
// coverage: ONE solve serves the depth, the shading and the mask
struct CapsHit {
    p   : vec3<f32>,   // the hit point, or the silhouette point on a miss
    n   : vec3<f32>,   // its outward unit normal (toward the camera)
    cov : f32,         // the silhouette's pixel-square coverage
};
fn capsule_hit(in : CapsulePayload, frag : vec4<f32>) -> CapsHit {
    let o = pixel_origin(frag);
    let fwd = u.cam3.xyz;
    let C = in.p1 - in.p0;
    let L = length(C);
    var ax = vec3<f32>(0.0, 0.0, 1.0);  // L = 0 degenerates to a sphere
    if (L > 1e-12) { ax = C / max(L, 1e-30); }
    let e = o - in.p0;
    let cd = dot(ax, fwd);
    let ea = dot(e, ax);
    var best : f32 = 1e30;
    var p = vec3<f32>(0.0);
    var n = vec3<f32>(0.0, 0.0, 1.0);
    // the lateral cylinder: qa t^2 + 2 b t + c = 0 (b HALF the linear
    // coefficient), skipped end-on (qa ~ 0) where the caps carry it all
    let qa = 1.0 - cd * cd;
    if (qa > 1e-7) {
        let b = dot(e, fwd) - ea * cd;
        let c = dot(e, e) - ea * ea - in.radius * in.radius;
        let disc = b * b - qa * c;
        if (disc >= 0.0) {
            let sq = sqrt(disc);
            for (var k = 0; k < 2; k = k + 1) {  // the near root first
                let t = select((-b - sq) / qa, (-b + sq) / qa, k == 1);
                if (t > 0.0 && t < best) {
                    let s = ea + t * cd;         // the hit's axis coordinate
                    if (s >= 0.0 && s <= L) {
                        best = t;
                        p = o + t * fwd;
                        n = (e + t * fwd - s * ax) / in.radius;
                    }
                }
            }
        }
    }
    // the two cap hemispheres: sphere_hit's quadratic, kept only when the
    // hit lands in that cap's half of the axis (s <= 0 at p0, s >= L at p1)
    for (var k = 0; k < 2; k = k + 1) {
        let pc = select(in.p0, in.p1, k == 1);
        let m = o - pc;
        let mv = dot(m, fwd);
        let q2 = dot(m, m) - mv * mv;
        if (q2 < in.radius * in.radius) {
            let t = -mv - sqrt(in.radius * in.radius - q2);
            if (t > 0.0 && t < best) {
                let hp = o + t * fwd;
                let sa = dot(hp - in.p0, ax);
                if ((k == 0 && sa <= 0.0) || (k == 1 && sa >= L)) {
                    best = t;
                    p = hp;
                    n = (hp - pc) / in.radius;
                }
            }
        }
    }
    if (best >= 1e30) {
        // a rim pixel whose center ray misses: the silhouette point nearest
        // the ray (s* zeroes the image-plane distance along the axis; the
        // guard covers the ray crossing the axis itself)
        var s : f32 = clamp(ea, 0.0, L);
        if (qa > 1e-7) { s = clamp((ea - cd * dot(e, fwd)) / qa, 0.0, L); }
        let q = (e - s * ax) - dot(e - s * ax, fwd) * fwd;
        var nh = vec3<f32>(0.0, 0.0, 1.0);
        if (dot(q, q) >= 1e-30) {
            nh = normalize(q);
        } else {
            var pick = vec3<f32>(1.0, 0.0, 0.0);   // any unit vector not
            if (abs(fwd.y) <= abs(fwd.x)) { pick = vec3<f32>(0.0, 1.0, 0.0); }
            if (abs(fwd.z) <= abs(fwd.y) && abs(fwd.z) <= abs(fwd.x)) {
                pick = vec3<f32>(0.0, 0.0, 1.0);   // parallel to fwd
            }
            nh = normalize(cross(fwd, pick));
        }
        p = in.p0 + s * ax + in.radius * nh;
        n = nh;
    }
    return CapsHit(p, n, capsule_cov(in, frag));
}
// shaded() itself at a(p) = S(p) = 1: the decoration contract
fn capsule_shade(in : CapsulePayload, n : vec3<f32>) -> vec3<f32> {
    return tachyon(in.color, dot(n, normalize(u.light.xyz)), 1.0, 1.0);
}
// the one capsule pass: attachment 0 is the coverage scratch (the a2c
// mask's source; attachment 0 must be float/unorm), attachment 1 the real
// target -- rgb replaced, alpha := 1 at the masked samples IS the opaque
// layer's per-sample UNION (the channel is only ever 0 or 1)
struct CapCoverOut {
    @location(0) mask : vec4<f32>,    // (1, 1, 1, cov)
    @location(1) color : vec4<f32>,   // (q, 1): tachyon-trunc'd
    @builtin(frag_depth) depth : f32, // the exact hit's projected depth
};
fn cap_cover_body(in : CapsulePayload, frag : vec4<f32>) -> CapCoverOut {
    let h = capsule_hit(in, frag);
    if (h.cov <= 0.0) { discard; }
    var out : CapCoverOut;
    out.mask = vec4<f32>(1.0, 1.0, 1.0, h.cov);
    let q = floor(capsule_shade(in, h.n) * 255.0) / 255.0;  // tachyon trunc
    out.color = vec4<f32>(q, 1.0);
    out.depth = (u.view_proj * vec4<f32>(h.p, 1.0)).z;
    return out;
}
@fragment
fn fs_capsule(in : CapsulePayload, @builtin(position) frag : vec4<f32>) -> CapCoverOut {
    return cap_cover_body(in, frag);
}
// the same fragment when translucent geometry exists: also zero the
// coverage revealage where the capsule covered (color LAST, like
// scover_cover's own target order)
struct CapCoverCoverOut {
    @location(0) mask : vec4<f32>,
    @location(1) zero : vec4<f32>,    // rcov := 0 where the capsule is
    @location(2) color : vec4<f32>,
    @builtin(frag_depth) depth : f32,
};
@fragment
fn fs_capsule_cover(in : CapsulePayload,
                    @builtin(position) frag : vec4<f32>) -> CapCoverCoverOut {
    let b = cap_cover_body(in, frag);
    return CapCoverCoverOut(b.mask, vec4<f32>(0.0), b.color, b.depth);
}

// ---- 2D overlays --------------------------------------------------------
// One fullscreen triangle per overlay (drawn AFTER every 3D pass, in list
// order, so the last one composites on top): the fragment tests the
// pixel rect and samples the panel's own texture, src-over straight
// alpha.  The rect uniform is in the pass's PIXEL frame -- the same
// top-down frame as @builtin(position) and the texture's v, so the
// buffer's own rows (row 0 the top) sample unchanged: the caller's
// bottom-left y-up rect was flipped into it at bind time.
struct OverlayRect {
    rect : vec4<f32>,  // x0, y0, x1, y1 (x1/y1 exclusive; y0 the TOP edge)
};
@group(0) @binding(0) var<uniform> ov : OverlayRect;
@group(0) @binding(1) var texOv : texture_2d<f32>;
@group(0) @binding(2) var sampOv : sampler;
@fragment
fn fs_overlay(@builtin(position) frag : vec4<f32>) -> @location(0) vec4<f32> {
    let p = frag.xy;
    if (p.x < ov.rect.x || p.x >= ov.rect.z || p.y < ov.rect.y || p.y >= ov.rect.w) {
        discard;  // outside the panel: this overlay composites nothing
    }
    let size = max(ov.rect.zw - ov.rect.xy, vec2<f32>(1.0, 1.0));
    let uv = (p - ov.rect.xy) / size;
    // linear at 1:1 hits texel centers exactly, so an unscaled panel is
    // byte-identical to nearest; a scaled one (a fractional box rounding
    // a pixel off) still lands smooth
    return textureSampleLevel(texOv, sampOv, uv, 0.0);
}
