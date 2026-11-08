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
from pathlib import Path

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

WGSL = (Path(__file__).with_name("raster.wgsl")).read_text(encoding="utf-8")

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


def _pipeline(device, fmt):
    """Raster pipeline for the SOUP_DTYPE layout into color format `fmt`."""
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
            "targets": [{"format": fmt}],
        },
    )


def _buf(device, data, usage):
    buf = device.create_buffer(size=len(data), usage=usage | wgpu.BufferUsage.COPY_DST)
    device.queue.write_buffer(buf, 0, data)
    return buf


class Raster:
    """A flat-shaded soup bound for repeated orthographic rasterization.

    render_rgba is the one-shot form (draw into an offscreen texture and
    read it back); an interactive window keeps one Raster alive and
    re-draws it with new cameras straight into window textures -- e.g. a
    rendercanvas canvas -- at frame rate.  Buffers and per-format
    pipelines are built once; MSAA/depth targets are cached by size."""

    def __init__(self, soup, occ, S, light_scale=1.0, sky=0.0, device=None):
        self.device = device = device or get_device()
        self._p = soup["p"]  # soup positions, for the per-draw depth bracket
        self._n_verts = len(soup)
        self.n_slots = len(occ)
        self._light_scale, self._sky = light_scale, sky
        self._vbuf = _buf(device, soup.tobytes(), wgpu.BufferUsage.VERTEX)
        self._fbuf = _buf(
            device,
            np.concatenate(
                [np.asarray(occ, np.float32), np.asarray(S, np.float32)]
            ).tobytes(),
            wgpu.BufferUsage.STORAGE,
        )
        self._ubuf = _buf(device, b"\0" * 128, wgpu.BufferUsage.UNIFORM)
        self._pipes = {}  # color format -> (pipeline, bind group)
        self._att = {}  # (width, height, format) -> (msaa, depth) textures

    def draw(
        self,
        target_view,
        width,
        height,
        view,
        vfov,
        light,
        format=wgpu.TextureFormat.rgba8unorm,
        clear=(0.0, 0.0, 0.0, 0.0),
    ):
        """Rasterize into `target_view` (the MSAA resolve target) at
        width x height with the camera (view, vfov) and unit `light`.
        The projection is composed here: the depth bracket runs from the
        image plane to the deepest soup vertex in front of it, so nothing
        clips and geometry behind the plane is not drawn (tachyon's
        t > 0 ortho rays)."""
        if not vfov > 0:
            raise ValueError(f"vfov (vertical half-extent) must be > 0, got {vfov!r}")
        view = np.asarray(view, np.float64)
        zs = self._p @ view[2, :3] + view[2, 3]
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
        u = np.zeros(32, np.float32)
        u[:16] = (proj @ view).astype(np.float32).T.ravel()  # column-major
        u[16:20], u[20] = [*np.asarray(light, np.float64), self._light_scale], self._sky
        device = self.device
        device.queue.write_buffer(self._ubuf, 0, u.tobytes())
        pipe, bind = self._pipes.get(format) or self._make_pipe(format)
        msaa, depth = self._targets(width, height, format)
        enc = device.create_command_encoder()
        rp = enc.begin_render_pass(
            color_attachments=[
                {
                    "view": msaa.create_view(),
                    "resolve_target": target_view,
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
        rp.set_vertex_buffer(0, self._vbuf)
        rp.draw(self._n_verts, 1, 0, 0)
        rp.end()
        device.queue.submit([enc.finish()])

    def set_shadows(self, S):
        """Rewrite the S half of the facet buffer (the key light moved)."""
        self.device.queue.write_buffer(
            self._fbuf, self.n_slots * 4, np.asarray(S, np.float32).tobytes()
        )

    def _make_pipe(self, format):
        pipe = _pipeline(self.device, format)
        bind = self.device.create_bind_group(
            layout=pipe.get_bind_group_layout(0),
            entries=[
                {"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                for i, b in enumerate([self._ubuf, self._fbuf])
            ],
        )
        self._pipes[format] = (pipe, bind)
        return self._pipes[format]

    def _targets(self, width, height, format):
        key = (width, height, format)
        if key not in self._att:
            self._att = {  # drop stale sizes of this format (resize churn)
                k: v for k, v in self._att.items() if k[2] != format
            }
            ra = wgpu.TextureUsage.RENDER_ATTACHMENT
            self._att[key] = (
                self.device.create_texture(
                    size=(width, height, 1), format=format, usage=ra, sample_count=MSAA
                ),
                self.device.create_texture(
                    size=(width, height, 1),
                    format=wgpu.TextureFormat.depth24plus,
                    usage=ra,
                    sample_count=MSAA,
                ),
            )
        return self._att[key]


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
    r = Raster(soup, occ, S, light_scale=light_scale, sky=sky, device=device)
    clear = (*BG, 1.0) if opaque_bg else (0.0, 0.0, 0.0, 0.0)
    tex = r.device.create_texture(
        size=(width, height, 1),
        format=wgpu.TextureFormat.rgba8unorm,
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
    )
    r.draw(tex.create_view(), width, height, view, vfov, light, clear=clear)
    device = r.device
    pitch = math.ceil(width * 4 / 256) * 256  # bytes_per_row: multiple of 256
    rbuf = device.create_buffer(
        size=pitch * height, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ
    )
    enc = device.create_command_encoder()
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
