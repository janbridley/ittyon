"""The Tachyon-style raster path: OVITO's diffuse renderer in one pass,
under an orthographic-only camera.

Tachyon's full_shader under OVITO's hardcoded defaults, with a(p) and S(p)
taken analytically from ao_gpu:

    col = C * ( 0.3 + 0.8 * ( 0.2 * 0.9 * max(N.L, 0) * S(p) + 0.8 * a(p) ) )

sky = 0 and light_scale = 1 give the plain medium_shader.  Quantization is
trunc(255 c) with no gamma, the headlight is camera-locked, shading is
double-sided, AA is 4x MSAA (sources in the README).  The ortho projection
(OVITO's Viewport.fov = vertical half-extent in world units, depth bracket
from the image plane to the scene) is composed inside render_rgba.
"""

import math

import numpy as np
import wgpu

from .geometry import SOUP_DTYPE

# pinned OVITO/Tachyon constants (sources in the README)
KEY_LIGHT_LAT, KEY_LIGHT_LON = math.radians(10.0), math.radians(-10.0)
MAT_AMBIENT, MAT_DIFFUSE, DIRECT_LIGHT_I = 0.3, 0.8, 0.9  # material, light
MINCONTRIB = 0.001959  # tachyon's smallest gated contribution (~1/512)
AO_LIGHT_SCALE = 0.2  # rt_rescale_lights(0.2) when AO is on
AO_SKY = 0.8  # ambient_occlusion_brightness
AO_CUTOFF_DIAM = 3.0  # d_cut in template diameters (each culled occluder < (r_b/d)^2)
BG, MSAA = (1.0, 1.0, 1.0), 4  # render_image default bg; 2x MSAA fails on Metal

WGSL = r"""struct Uniforms {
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
}"""

_DEVICE = None  # the process-wide device (shader compile is ~50 ms)


def get_device():
    """The process-wide GPU device (one adapter request, ~0.3 s first time)."""
    global _DEVICE
    if _DEVICE is None:
        _DEVICE = wgpu.gpu.request_adapter_sync(
            power_preference="high-performance"
        ).request_device_sync()
    return _DEVICE


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """Right-handed view matrix, camera looking down -z (any up hint).

    For the orthographic camera the EYE is the image-window center:
    tachyon's ortho rays start on the plane through the camera position
    (camera.c: projcent = center for RT_PROJECTION_ORTHOGRAPHIC) and only
    register hits at t > 0, so the distance to target never matters --
    only where the window sits and which way it looks."""
    eye = np.asarray(eye, np.float64)
    f = np.asarray(target, np.float64) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, np.asarray(up, np.float64))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = r, u, -f
    M[:3, 3] = -M[:3, :3] @ eye
    return M


def key_light_dir(view):
    """Direction TO OVITO's default key light (render settings: latitude
    +10, longitude -10 in view space): a camera-locked headlight behind the
    camera, up and to the left.  The light is directional, so only the
    camera ORIENTATION matters -- take it from the same look_at view matrix
    render_rgba receives."""
    V = np.asarray(view, np.float64)
    right, up, fwd = V[0, :3], V[1, :3], -V[2, :3]
    lat, lon = -KEY_LIGHT_LAT, KEY_LIGHT_LON + math.pi
    d_view = np.array(
        [math.cos(lat) * math.sin(lon), math.sin(lat), math.cos(lat) * math.cos(lon)]
    )  # (0.171, -0.174, -0.970): right, down, into the scene
    return -(d_view[0] * right + d_view[1] * up + d_view[2] * (-fwd))


def _pipeline(device):
    """Raster pipeline for the SOUP_DTYPE layout (shader compile ~50 ms)."""
    attrs = [
        {"shader_location": i, "format": f, "offset": SOUP_DTYPE.fields[n][1]}
        for i, (n, f) in enumerate(
            [
                ("p", "float32x3"),
                ("n", "float32x3"),
                ("c", "float32x3"),
                ("fslot", "uint32"),
            ]
        )
    ]
    shader = device.create_shader_module(code=WGSL)
    return device.create_render_pipeline(
        layout="auto",
        vertex={
            "module": shader,
            "entry_point": "vs",
            "buffers": [{"array_stride": SOUP_DTYPE.itemsize, "attributes": attrs}],
        },
        primitive={"topology": "triangle-list", "cull_mode": "none"},
        depth_stencil={
            "format": wgpu.TextureFormat.depth24plus,
            "depth_write_enabled": True,
            "depth_compare": "less",
        },
        multisample={"count": MSAA},
        fragment={
            "module": shader,
            "entry_point": "fs",
            "targets": [{"format": wgpu.TextureFormat.rgba8unorm}],
        },
    )


def _buf(device, data, usage):
    buf = device.create_buffer(size=len(data), usage=usage | wgpu.BufferUsage.COPY_DST)
    device.queue.write_buffer(buf, 0, data)
    return buf


def render_rgba(
    soup,
    occ,
    S,
    width,
    height,
    view,
    vfov,
    light,
    light_scale=1.0,
    sky=0.0,
    opaque_bg=False,
    device=None,
):
    """Orthographic raster of the soup offscreen -> (H, W, 4) uint8,
    straight alpha.

    `view` from look_at and `vfov`, OVITO's orthographic Viewport.fov: the
    vertical HALF-extent of the view in world units (the horizontal
    half-extent is vfov * width / height; the image spans -vfov..+vfov).
    The projection is composed here -- nothing to pick and nothing to get
    wrong: the depth bracket runs from the image plane to the deepest
    vertex in front of it, so the soup can never clip itself, and geometry
    behind the plane is not drawn, like tachyon's t > 0 ortho rays.
    `occ`/`S` flat arrays (ao_gpu.compute or injected).  Defaults give the
    medium_shader; light_scale=AO_LIGHT_SCALE and sky=AO_SKY give the
    full_shader.  Transparent background unless opaque_bg."""
    if not vfov > 0:
        raise ValueError(f"vfov (vertical half-extent) must be > 0, got {vfov!r}")
    view = np.asarray(view, np.float64)
    # view-space z of every vertex; <= 0 via `initial` (geometry behind the
    # image plane clips away, an empty soup renders empty)
    zs = soup["p"] @ view[2, :3] + view[2, 3]
    far = -float(zs.min(initial=0.0))
    pad = 1e-5 * (far + 1.0)  # margin against float32 rounding at both ends
    proj = np.array(
        [
            [1.0 / (vfov * (width / height)), 0.0, 0.0, 0.0],
            [0.0, 1.0 / vfov, 0.0, 0.0],
            # z = -pad -> depth 0 (the image plane), z = -(far + pad) -> 1
            [0.0, 0.0, -1.0 / (far + 2.0 * pad), pad / (far + 2.0 * pad)],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    view_proj = (proj @ view).astype(np.float32)
    device = device or get_device()
    vbuf = _buf(device, soup.tobytes(), wgpu.BufferUsage.VERTEX)
    fbuf = _buf(
        device,
        np.concatenate(
            [np.asarray(occ, np.float32), np.asarray(S, np.float32)]
        ).tobytes(),
        wgpu.BufferUsage.STORAGE,
    )
    u = np.zeros(32, np.float32)
    u[:16] = view_proj.T.ravel()  # WGSL: column-major
    u[16:20], u[20] = [*np.asarray(light, np.float64), light_scale], sky
    ubuf = _buf(device, u.tobytes(), wgpu.BufferUsage.UNIFORM)
    pipe = _pipeline(device)
    bind = device.create_bind_group(
        layout=pipe.get_bind_group_layout(0),
        entries=[
            {"binding": i, "resource": {"buffer": bb, "offset": 0, "size": bb.size}}
            for i, bb in enumerate([ubuf, fbuf])
        ],
    )
    ra, un, d24 = (
        wgpu.TextureUsage.RENDER_ATTACHMENT,
        wgpu.TextureFormat.rgba8unorm,
        wgpu.TextureFormat.depth24plus,
    )
    specs = [(un, ra | wgpu.TextureUsage.COPY_SRC, 1), (un, ra, MSAA), (d24, ra, MSAA)]
    tex, ms, depth = [
        device.create_texture(
            size=(width, height, 1), format=f, usage=u, sample_count=c
        )
        for f, u, c in specs
    ]
    clear = (*BG, 1.0) if opaque_bg else (0.0, 0.0, 0.0, 0.0)
    enc = device.create_command_encoder()
    rp = enc.begin_render_pass(
        color_attachments=[
            {
                "view": ms.create_view(),
                "resolve_target": tex.create_view(),
                "clear_value": clear,
                "load_op": "clear",
                "store_op": "discard",
            }
        ],
        depth_stencil_attachment={
            "view": depth.create_view(),
            "depth_clear_value": 1.0,
            "depth_load_op": "clear",
            "depth_store_op": "discard",
        },
    )
    rp.set_pipeline(pipe)
    rp.set_bind_group(0, bind)
    rp.set_vertex_buffer(0, vbuf)
    rp.draw(len(soup), 1, 0, 0)
    rp.end()
    pitch = math.ceil(width * 4 / 256) * 256  # bytes_per_row: multiple of 256
    rbuf = device.create_buffer(
        size=pitch * height, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ
    )
    enc.copy_texture_to_buffer(
        {"texture": tex}, {"buffer": rbuf, "bytes_per_row": pitch}, (width, height, 1)
    )
    device.queue.submit([enc.finish()])
    rbuf.map_sync(wgpu.MapMode.READ)
    img = (
        np.frombuffer(rbuf.read_mapped(), np.uint8)
        .reshape(height, pitch)[:, : width * 4]
        .reshape(height, width, 4)
        .copy()
    )
    rbuf.unmap()
    # resolved pixels are premultiplied by MSAA coverage (alpha = k/4);
    # recover straight RGB exactly, as tachyon would have written it
    a = img[..., 3:4].astype(np.float64)
    img[..., :3] = np.where(
        a > 0, np.rint(img[..., :3].astype(np.float64) * 255.0 / np.maximum(a, 1)), 0
    ).astype(np.uint8)
    return img
