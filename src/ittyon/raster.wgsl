struct Uniforms {
    view_proj : mat4x4<f32>,  // ortho view-projection (w row = identity: c.w == 1)
    light     : vec4<f32>,    // xyz: world unit vector TO the light; w: light_scale
    ao        : vec4<f32>,    // x: sky brightness (0 = AO off)
    view      : vec4<f32>,    // z: HALF outline width in SCENE units
                              //     (<= 0: outlines off); x,y,w unused
    geom      : vec4<f32>,    // x: edge-table stride E (max polygon corners);
                              // y unused; z,w: clip.z -> scene-depth map
    bg        : vec4<f32>,    // xyz: background color; w: 1 = opaque background
    cam0      : vec4<f32>,    // eye.xyz, vfov (vertical half-extent, world)
    cam1      : vec4<f32>,    // right.xyz, aspect (w/h)
    cam2      : vec4<f32>,    // up.xyz, width in pixels
    cam3      : vec4<f32>,    // fwd.xyz (INTO the scene), height in pixels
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
// the per-sample sphere coverage (resolved): the opaque layer's effective
// coverage is cov + (1 - cov) * q.a (a zero 1x1 texture when no spheres)
@group(0) @binding(5) var texCov : texture_2d<f32>;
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
    let cs = textureLoad(texCov, xy, 0).x;   // the opaque spheres' coverage
    let cov = cs + (1.0 - cs) * q.a;         // the opaque layer's coverage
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
// Each fragment evaluates its OWN AO and shadows at its exact hit point
// (the pair physics is included from pairs.wgsl, the same closed forms the
// facet dispatch runs): a rim shared by two spheres shades each correctly.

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
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    // the disk's NDC half-extents, padded a pixel for the analytic AA
    let hx = in.r / (u.cam0.w * u.cam1.w) + 1.5 / u.cam2.w;
    let hy = in.r / u.cam0.w + 1.5 / u.cam3.w;
    var out : SpriteOut;
    let c = u.view_proj * vec4<f32>(in.p, 1.0);
    out.clip = vec4<f32>(c.xy + vec2<f32>(quad[vi].x * hx, quad[vi].y * hy), c.zw);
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
// everything the sphere fragments need, at the pixel CENTER ray
fn sphere_px(in : SpritePayload, frag : vec4<f32>) -> vec4<f32> {
    // returns (t, cov, 0, 0): t = the front-hit depth along the view ray
    // (< 0 marks a miss), cov = the exact disk-pixel overlap fraction.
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
    let area = corner_F(x2, y2, rp) - corner_F(x1, y2, rp)
             - corner_F(x2, y1, rp) + corner_F(x1, y1, rp);
    let cov = clamp(area, 0.0, 1.0);
    if (cov <= 0.0) { return vec4<f32>(-1.0, 0.0, 0.0, 0.0); }
    var t = -mv;                             // the silhouette ring's depth
    if (q2 < in.radius * in.radius) {
        t = -mv - sqrt(in.radius * in.radius - q2);       // E27 front hit
    }
    return vec4<f32>(t, cov, 0.0, 0.0);
}
// the exact shading point and normal at the pixel-center ray (E27/E28,
// or the silhouette point when the center ray misses the covered pixel)
fn sphere_pn(in : SpritePayload, frag : vec4<f32>) -> mat2x3<f32> {
    let o = pixel_origin(frag);
    let fwd = u.cam3.xyz;
    let m = o - in.center;
    let mv = dot(m, fwd);
    let q = m - mv * fwd;
    let q2 = dot(q, q);
    if (q2 < in.radius * in.radius) {
        let t = -mv - sqrt(in.radius * in.radius - q2);
        let p = o + t * fwd;
        return mat2x3<f32>(p, (p - in.center) / in.radius);  // E28
    }
    let nh = normalize(q);                   // the tangent-ring point
    return mat2x3<f32>(in.center + in.radius * nh, nh);
}
// -- the sphere pass: shade with the fragment's own AO/shadow under
// Tachyon's formula, quantized like the triangles.  The fragment alpha is
// the a-to-c mask source (the E30 coverage): each sphere writes only ITS
// samples, and the depth test/write (strict LESS, then REPLACE) orders the
// spheres per sample against each other and the opaque triangles
struct SColorOut {
    @location(0) color : vec4<f32>,   // (q, cov): over-blend by coverage
    @location(1) cover : vec4<f32>,   // rcov *= (1 - cov) (trans scenes)
    @builtin(frag_depth) depth : f32,
};
fn sphere_shade(in : SpritePayload, frag : vec4<f32>) -> vec3<f32> {
    // the exact AO and shadow of THIS sphere at THIS pixel's hit point:
    // the same pair steps the facet dispatch runs, evaluated in the
    // fragment (per sphere, so a rim's two surfaces never share a shade)
    let pn = sphere_pn(in, frag);
    let n = normalize(pn[1]);               // already toward the camera
    let rem = ao_scan(in.id, pn[0], n, 1.0, P.d_cut_d * 2.0 * P.rb_max);
    let a = 1.0 - clamp(1.0 - rem, 0.0, 1.0);   // accessibility = rem
    let S = sh_scan(in.id, pn[0], 1.0);
    let ndl = dot(n, normalize(u.light.xyz));
    let lam = select(0.0, ndl, ndl > 0.001959);             // MINCONTRIB gate
    let shade = 0.3 + 0.8 * (u.light.w * 0.9 * lam * S + u.ao.x * a);
    return clamp(in.color * shade, vec3<f32>(0.0), vec3<f32>(1.0));
}
struct SColorCoverOut {
    @location(0) color : vec4<f32>,   // (q, cov): REPLACE at masked samples
    @location(1) cover : vec4<f32>,   // 1 per covered sample
    @location(2) zero : vec4<f32>,    // rcov := 0 where the sphere is opaque
    @builtin(frag_depth) depth : f32,
};
@fragment
fn fs_scolor(in : SpritePayload, @builtin(position) frag : vec4<f32>) -> SColorOut {
    let s = sphere_px(in, frag);
    if (s.y <= 0.0) { discard; }
    let q = floor(sphere_shade(in, frag) * 255.0) / 255.0;  // tachyon trunc
    var out : SColorOut;
    // the fragment alpha is the ALPHA-TO-COVERAGE mask source (the exact
    // E30 coverage), so this fragment writes only the samples the disk
    // covers -- exactly like an MSAA triangle: uncovered samples keep the
    // opaque content behind (REPLACE blend), and the depth mask keeps the
    // behind geometry's samples.  The coverage target records 1 per
    // covered sample (resolved k/4), the alpha channel of the color
    // target is left untouched (the opaque layer's own coverage).
    out.color = vec4<f32>(q, s.y);
    out.cover = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    out.depth = (u.view_proj * vec4<f32>(sphere_pn(in, frag)[0], 1.0)).z;
    return out;
}
// the same fragment when translucent geometry exists: also zero the
// coverage revealage where this opaque sphere covered the sample
@fragment
fn fs_scolor_cover(in : SpritePayload, @builtin(position) frag : vec4<f32>) -> SColorCoverOut {
    let s = sphere_px(in, frag);
    if (s.y <= 0.0) { discard; }
    let q = floor(sphere_shade(in, frag) * 255.0) / 255.0;  // tachyon trunc
    var out : SColorCoverOut;
    out.color = vec4<f32>(q, s.y);
    out.cover = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    out.zero = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    out.depth = (u.view_proj * vec4<f32>(sphere_pn(in, frag)[0], 1.0)).z;
    return out;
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
    let s = sphere_px(in, frag);
    if (s.y <= 0.0) { discard; }
    let pi = u32(frag.y) * u32(u.cam2.w + 0.5) + u32(frag.x);
    let pn = sphere_pn(in, frag);
    let clip = u.view_proj * vec4<f32>(pn[0], 1.0);
    let a = clamp(in.alpha, 0.0, 1.0) * s.y;   // the layer's effective opacity
    let z = clamp(clip.z * u.geom.z + u.geom.w, 0.0, 1.0);
    let w = a * max(0.5, 2.0 - z);             // the mild 2:1 depth tilt
    let c = sphere_shade(in, frag);
    let rev = vec4<f32>(0.0, 0.0, 0.0, a);
    return STransOut(vec4<f32>(w * a * c, w * a), rev, rev);
}

