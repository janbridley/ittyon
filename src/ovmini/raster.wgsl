struct Uniforms {
    view_proj : mat4x4<f32>,
    light     : vec4<f32>,   // xyz: world unit vector TO the light; w: light_scale
    ao        : vec4<f32>,   // x: sky brightness (0 = AO off)
};
@group(0) @binding(0) var<uniform> u : Uniforms;
// per facet slot, written by ao_gpu: [occ NF][S NF]
@group(0) @binding(1) var<storage, read> facet : array<f32>;
struct VSIn {
    @location(0) position : vec3<f32>, @location(1) normal : vec3<f32>,
    @location(2) color : vec3<f32>,    @location(3) fslot : u32,
};
struct VSOut {
    @builtin(position) clip : vec4<f32>,
    @location(0) normal : vec3<f32>, @location(1) color : vec3<f32>,
    @location(2) ao : f32,            @location(3) shadow : f32,
};
@vertex
fn vs(in : VSIn) -> VSOut {
    var out : VSOut;
    out.clip = u.view_proj * vec4<f32>(in.position, 1.0);
    out.normal = in.normal;
    out.color = in.color;
    out.ao = 1.0 - clamp(facet[in.fslot], 0.0, 1.0);    // accessibility a(p)
    out.shadow = facet[arrayLength(&facet) / 2u + in.fslot];  // S(p)
    return out;
}
@fragment
fn fs(in : VSOut, @builtin(front_facing) front : bool) -> @location(0) vec4<f32> {
    var n = normalize(in.normal);
    if (!front) { n = -n; }              // Tachyon flips the normal to the ray
    let ndl = dot(n, normalize(u.light.xyz));
    let lam = select(0.0, ndl, ndl > 0.001959);         // MINCONTRIB gate
    let shade = 0.3 + 0.8 * (u.light.w * 0.9 * lam * in.shadow + u.ao.x * in.ao);
    // tachyon trace.c quantization: clamp + trunc(255 c), no gamma.  The
    // MSAA resolve premultiplies by coverage; un-premultiply after readback.
    let q = floor(clamp(in.color * shade, vec3<f32>(0.0), vec3<f32>(1.0))
                  * 255.0) / 255.0;
    return vec4<f32>(q, 1.0);
}