struct Uniforms {
    view_proj : mat4x4<f32>,  // ortho view-projection (w row = identity: c.w == 1)
    light     : vec4<f32>,    // xyz: world unit vector TO the light; w: light_scale
    ao        : vec4<f32>,    // x: sky brightness (0 = AO off)
    view      : vec4<f32>,    // x,y: framebuffer size (px); z: edge width (px); w: flag bits
    geom      : vec4<f32>,    // x: facet corner stride E; y,z: z -> scene-depth map (scale, offset)
    bg        : vec4<f32>,    // xyz: background color; w: 1 = opaque background
};
// flag bits in u.view.w: 1 = facet-edge ink on opaque bodies,
//                       2 = facet-edge ink on translucent bodies (opt-in)
@group(0) @binding(0) var<uniform> u : Uniforms;
// per facet slot, written by ao_gpu: [occ NF][S NF]
@group(0) @binding(1) var<storage, read> facet : array<f32>;
// per facet slot: E polygon corners (xyz), vertex-0 padded beyond the count
@group(0) @binding(2) var<storage, read> corners : array<f32>;
struct VSIn {
    @location(0) position : vec3<f32>, @location(1) normal : vec3<f32>,
    @location(2) color : vec3<f32>,    @location(3) fslot : u32,
    @location(4) alpha : f32,
};
struct VSOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) normal : vec3<f32>, @location(1) color : vec3<f32>,
    @location(2) ao : f32,            @location(3) shadow : f32,
    @location(4) alpha : f32,         @location(5) @interpolate(flat) fslot : u32,
};
// The ink interface: the same varyings plus the clip position carried in a
// @interpolate(linear, sample) varying.  Reading that varying makes WebGPU
// invoke the fragment shader PER SAMPLE and evaluates it AT the sample, so
// the analytic edge distance is measured where the sample actually is and
// the MSAA resolve antialiases the ink with the same k/4 levels as the
// silhouette.  (@builtin(position) cannot do this: it stays the pixel
// center even under per-sample invocation on this backend, which is why a
// per-pixel ink decision looks aliased.)  Pipelines pick the _s variants
// only when ink is on; every other byte of the no-ink paths keeps its
// per-pixel invocation.
struct VSOutS {
    @builtin(position) clip : vec4<f32>,
    @location(0) normal : vec3<f32>, @location(1) color : vec3<f32>,
    @location(2) ao : f32,            @location(3) shadow : f32,
    @location(4) alpha : f32,         @location(5) @interpolate(flat) fslot : u32,
    @location(6) @interpolate(linear, sample) spos : vec3<f32>,  // clip xyz
};
fn spos_px(s : vec3<f32>) -> vec2<f32> {  // clip-space sample -> pixels
    return vec2<f32>((s.x * 0.5 + 0.5) * u.view.x, (0.5 - s.y * 0.5) * u.view.y);
}
fn vsout_s(s : VSOutS) -> VSOut {
    // the sample's position (pixels) and clip depth, in the layout
    // @builtin(position) has in the fragment stage (ortho: clip.w == 1)
    return VSOut(vec4<f32>(spos_px(s.spos), s.spos.z, 1.0),
                 s.normal, s.color, s.ao, s.shadow, s.alpha, s.fslot);
}
@vertex
fn vs(in : VSIn) -> VSOut {
    var out : VSOut;
    out.clip = u.view_proj * vec4<f32>(in.position, 1.0);
    out.normal = in.normal;
    out.color = in.color;
    out.ao = 1.0 - clamp(facet[in.fslot], 0.0, 1.0);    // accessibility a(p)
    out.shadow = facet[arrayLength(&facet) / 2u + in.fslot];  // S(p)
    out.alpha = in.alpha;
    out.fslot = in.fslot;
    return out;
}
@vertex
fn vs_s(in : VSIn) -> VSOutS {
    var out : VSOutS;
    out.clip = u.view_proj * vec4<f32>(in.position, 1.0);
    out.normal = in.normal;
    out.color = in.color;
    out.ao = 1.0 - clamp(facet[in.fslot], 0.0, 1.0);
    out.shadow = facet[arrayLength(&facet) / 2u + in.fslot];
    out.alpha = in.alpha;
    out.fslot = in.fslot;
    out.spos = out.clip.xyz;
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
fn flag(mask : u32) -> bool { return (u32(u.view.w + 0.5) & mask) != 0u; }
// world point -> framebuffer pixels (viewport = the whole framebuffer).
// The framebuffer y axis points DOWN (NDC +1 is the top row), hence the
// flip; x is not flipped.
fn to_px(w : vec3<f32>) -> vec2<f32> {
    let c = u.view_proj * vec4<f32>(w, 1.0);
    return vec2<f32>((c.x / c.w * 0.5 + 0.5) * u.view.x,
                     (0.5 - c.y / c.w * 0.5) * u.view.y);
}
// 1 inside the facet, 0 (black ink) within edge_width pixels of the facet
// polygon's boundary: the analytic per-sample pixel distance to the closest
// projected polygon edge, from the slot's world-space corners.  Modulates
// COLOR only; alpha, MSAA coverage and both revealages stay untouched.
fn edge_ink(frag : vec4<f32>, fslot : u32) -> f32 {
    let E = u32(u.geom.x + 0.5);
    let base = 3u * fslot * E;
    var dmin = 1e30;
    for (var k = 0u; k < E; k = k + 1u) {
        let i0 = base + 3u * k;
        let i1 = base + 3u * ((k + 1u) % E);   // wraps to the closing edge
        let a = vec3<f32>(corners[i0], corners[i0 + 1u], corners[i0 + 2u]);
        let b = vec3<f32>(corners[i1], corners[i1 + 1u], corners[i1 + 2u]);
        if (dot(b - a, b - a) < 1e-18) { continue; }  // vertex-0 padding
        let pa = to_px(a);
        let pb = to_px(b);
        let ab = pb - pa;
        let t = clamp(dot(frag.xy - pa, ab) / max(dot(ab, ab), 1e-30), 0.0, 1.0);
        dmin = min(dmin, length(frag.xy - (pa + t * ab)));
    }
    return select(0.0, 1.0, dmin >= u.view.z);
}
// -- pass 1: opaque triangles.  Target 0 is the quantized color; target 1 is
// the coverage revealage, cleared 1 and multiplied by (1 - src.a) = 0 per
// covered sample (opaque fragments carry alpha = 1).
struct OpaqueOut {
    @location(0) color : vec4<f32>,
    @location(1) cover : vec4<f32>,
};
fn opaque_body(in : VSOut, front : bool, ink : bool) -> OpaqueOut {
    var c = shaded(in, front);
    if (ink) { c = c * edge_ink(in.clip, in.fslot); }
    // tachyon trace.c quantization: clamp + trunc(255 c), no gamma.  The
    // MSAA resolve premultiplies by coverage; un-premultiply after readback.
    let q = floor(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0) / 255.0;
    return OpaqueOut(vec4<f32>(q, 1.0), vec4<f32>(1.0));
}
@fragment
fn fs_opaque(in : VSOut, @builtin(front_facing) front : bool) -> OpaqueOut {
    return opaque_body(in, front, false);  // per-pixel: no ink
}
@fragment
fn fs_opaque_s(in : VSOutS, @builtin(front_facing) front : bool) -> OpaqueOut {
    return opaque_body(vsout_s(in), front, flag(1u));  // per-sample ink
}
// -- pass 2: translucent triangles, back-face culled, depth-tested against
// the opaque pass.  accum += w(z, alpha)*(alpha*c, alpha) additively;
// Rtl and Rcov (the loaded coverage revealage) both multiply by (1 - alpha).
// The ink (opt-in) and the weight use un-inked alpha, so the composite's
// alpha stays exact (TRANSPARENCY.md, "Interaction with facet-edge outlines").
struct TransOut {
    @location(0) accum : vec4<f32>,   // (w*alpha*c, w*alpha)
    @location(1) rtl   : vec4<f32>,   // src.a = alpha: dst *= (1 - alpha)
    @location(2) rcov  : vec4<f32>,
};
fn trans_body(in : VSOut, front : bool, ink : bool) -> TransOut {
    let a = clamp(in.alpha, 0.0, 1.0);
    // z: linear eye depth normalized to the SCENE's depth extent (not the
    // projection bracket, which compresses toward 1 when far >> scene depth).
    let z = clamp(in.clip.z * u.geom.y + u.geom.z, 0.0, 1.0);
    let w = a * max(0.5, 2.0 - z);       // the mild 2:1 depth tilt
    var c = shaded(in, front);
    if (ink) { c = c * edge_ink(in.clip, in.fslot); }
    let rev = vec4<f32>(0.0, 0.0, 0.0, a);
    return TransOut(vec4<f32>(w * a * c, w * a), rev, rev);
}
@fragment
fn fs_trans(in : VSOut, @builtin(front_facing) front : bool) -> TransOut {
    return trans_body(in, front, false);  // per-pixel: no ink
}
@fragment
fn fs_trans_s(in : VSOutS, @builtin(front_facing) front : bool) -> TransOut {
    return trans_body(vsout_s(in), front, flag(2u));  // per-sample ink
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
