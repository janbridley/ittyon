"""The Tachyon-style raster path: OVITO's diffuse renderer in one pass,
under an orthographic-only camera.

Tachyon's full_shader under OVITO's hardcoded defaults, with a(p) and S(p)
taken analytically from ao_gpu:

    col = C * ( 0.3 + 0.8 * ( 0.2 * 0.9 * max(N.L, 0) * S(p) + 0.8 * a(p) ) )

sky = 0 and light_scale = 1 give the plain medium_shader.  Quantization is
trunc(255 c) with no gamma, the headlight is camera-locked, shading is
double-sided, AA is 4x MSAA (sources in the README).  The ortho projection
(OVITO's Viewport.fov = vertical half-extent in world units, depth bracket
from the image plane to the scene) is composed at draw time.

Translucency: any body with soup alpha < 1 renders through
weighted blended OIT -- two raster passes plus a composite -- so no geometry
is ever sorted and draw-order bugs are unrepresentable.  All-opaque scenes
take the single-pass quantizing path, unchanged, bit for bit."""

import math
import re
from pathlib import Path

import numpy as np
import wgpu
from numpy.typing import ArrayLike

from .geometry import SOUP_DTYPE, Facets, facet_edge_table

# pinned OVITO/Tachyon constants (sources in the README)
KEY_LIGHT_LAT, KEY_LIGHT_LON = math.radians(10.0), math.radians(-10.0)
MAT_AMBIENT, MAT_DIFFUSE, DIRECT_LIGHT_I = 0.3, 0.8, 0.9  # material, light
MINCONTRIB = 0.001959  # tachyon's smallest gated contribution (~1/512)
AO_LIGHT_SCALE = 0.2  # rt_rescale_lights(0.2) when AO is on
AO_SKY = 0.8  # ambient_occlusion_brightness
AO_CUTOFF_DIAM = 3.0  # d_cut in template diameters (each culled occluder < (r_b/d)^2)
BG, MSAA = (1.0, 1.0, 1.0), 4  # render_image default bg; 2x MSAA fails on Metal
OPAQUE_EPS = 1e-6  # alpha at/above 1 - OPAQUE_EPS is opaque (kernel + routing)
WBOIT_FMT = wgpu.TextureFormat.rgba16float  # f16: 32F cannot be multisampled

def load_wgsl(name: str, dir: Path | None = None, seen: tuple = ()) -> str:
    """One kernel file's text, `// #include "x.wgsl"` lines expanded
    recursively (verbatim concatenation, so every byte a shader runs is a
    byte of some standalone .wgsl file).  `dir` defaults to the package,
    `seen` guards cycles."""
    if name in seen:
        raise ValueError(f"wgsl include cycle: {' -> '.join((*seen, name))}")
    base = Path(dir) if dir is not None else Path(__file__).parent
    text = (base / name).read_text(encoding="utf-8")
    out = []
    for line in text.splitlines(keepends=True):
        m = re.match(r'\s*//\s*#include\s+"([^"]+)"\s*$', line)
        if m:
            out.append(load_wgsl(m.group(1), dir, (*seen, name)))
        else:
            out.append(line)
    return "".join(out)


WGSL = load_wgsl("raster.wgsl")

_DEVICE = None  # the process-wide device (shader compile is ~50 ms)


def get_device() -> wgpu.GPUDevice:
    """The process-wide GPU device (one adapter request, ~0.3 s first time)."""
    global _DEVICE
    if _DEVICE is None:
        _DEVICE = wgpu.gpu.request_adapter_sync(
            power_preference="high-performance"
        ).request_device_sync()
    return _DEVICE


def look_at(
    eye: ArrayLike, target: ArrayLike, up: tuple = (0.0, 0.0, 1.0)
) -> np.ndarray:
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
    if not np.linalg.norm(r) > 1e-12:  # up parallel to the view direction
        raise ValueError(
            f"up {tuple(up)!r} is parallel to the view direction; "
            "no orthonormal frame exists"
        )
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = r, u, -f
    M[:3, 3] = -M[:3, :3] @ eye
    return M


def fit_vfov(
    box_w: float,
    box_h: float,
    height_over_width: float,
    margin: float = 0.55,
) -> float:
    """OVITO `zoomToBox`'s orthographic framing rule: the vertical
    half-extent (Viewport.fov, world units) that fits a box of view-space
    extents `box_w` x `box_h` into a frame of the given height/width ratio,
    with the 10%-margin factor 0.55 (Viewport.cpp, README)."""
    fit_width = height_over_width > box_h / box_w  # box wider than the frame
    return (box_w * height_over_width if fit_width else box_h) * margin


def key_light_dir(view: ArrayLike) -> np.ndarray:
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


_ADD = {
    "color": {"src_factor": "one", "dst_factor": "one", "operation": "add"},
    "alpha": {"src_factor": "one", "dst_factor": "one", "operation": "add"},
}
# dst *= 1 - src.a: transmittance per covered sample (src.a = body alpha)
_MUL = {
    "color": {
        "src_factor": "zero",
        "dst_factor": "one-minus-src-alpha",
        "operation": "add",
    },
    "alpha": {
        "src_factor": "zero",
        "dst_factor": "one-minus-src-alpha",
        "operation": "add",
    },
}


def _pipeline(device, fmt, kind):
    """One pipeline variant for the SOUP_DTYPE layout (see raster.wgsl).

    opaque: 1 color target, depth write -- the all-opaque quantizing path.
    cover:  the opaque pass when translucent triangles exist: the same
            target plus the coverage revealage (cleared 1, multiplied by
            1 - src.a = 0 per covered opaque sample).
    trans:  the translucent pass: accumulation + the two revealage
            products, back-face culled, depth-tested without write.
    composite: the fullscreen WBOIT composite (on-screen draws)."""
    attrs = [
        {"shader_location": i, "format": f, "offset": SOUP_DTYPE.fields[n][1]}
        for i, (n, f) in enumerate(
            [
                ("p", "float32x3"),
                ("n", "float32x3"),
                ("c", "float32x3"),
                ("slot", "uint32"),
                ("a", "float32"),
                ("uv", "float32x2"),
                ("facet", "uint32"),
            ]
        )
    ]
    shader = device.create_shader_module(code=WGSL)
    if kind == "composite":
        return device.create_render_pipeline(
            layout="auto",
            vertex={"module": shader, "entry_point": "vs_full"},
            primitive={"topology": "triangle-list", "cull_mode": "none"},
            multisample={"count": 1},
            fragment={
                "module": shader,
                "entry_point": "fs_full",
                "targets": [{"format": fmt}],
            },
        )
    targets = [{"format": fmt, "blend": None}]
    if kind == "cover":
        targets.append({"format": WBOIT_FMT, "blend": _MUL})  # rcov *= 1 - a
    if kind == "trans":
        targets = [
            {"format": WBOIT_FMT, "blend": _ADD},  # accum +=
            {"format": WBOIT_FMT, "blend": _MUL},  # Rtl *= 1 - alpha
            {"format": WBOIT_FMT, "blend": _MUL},  # Rcov *= 1 - alpha
        ]
    return device.create_render_pipeline(
        layout="auto",
        vertex={
            "module": shader,
            "entry_point": "vs",
            "buffers": [{"array_stride": SOUP_DTYPE.itemsize, "attributes": attrs}],
        },
        # facet winding is outward by construction: culling the far side of a
        # closed body stops it blending (and squaring its alpha)
        primitive={
            "topology": "triangle-list",
            "cull_mode": "back" if kind == "trans" else "none",
        },
        depth_stencil={
            "format": wgpu.TextureFormat.depth24plus,
            "depth_write_enabled": kind != "trans",
            "depth_compare": "less",  # trans: occlusion by opaque grains, exact
        },
        multisample={"count": MSAA},
        fragment={
            "module": shader,
            "entry_point": "fs_trans" if kind == "trans" else "fs_opaque",
            "targets": targets,
        },
    )


def _buf(device, data, usage):
    data = data if len(data) else b"\0" * 4  # WebGPU forbids size-0 buffers
    buf = device.create_buffer(size=len(data), usage=usage | wgpu.BufferUsage.COPY_DST)
    device.queue.write_buffer(buf, 0, data)
    return buf


def _bind(device, layout, buffers):
    """A bind group mapping buffer i to binding i."""
    return device.create_bind_group(
        layout=layout,
        entries=[
            {"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
            for i, b in enumerate(buffers)
        ],
    )


class Raster:
    """A flat-shaded soup bound for repeated orthographic rasterization.

    render_rgba is the one-shot form (draw into an offscreen texture and
    read it back); an interactive window keeps one Raster alive and
    re-draws it with new cameras straight into window textures -- e.g. a
    rendercanvas canvas -- at frame rate.  Buffers and per-format
    pipelines are built once; MSAA/depth targets are cached by size.

    Translucent triangles (soup alpha < 1 - 1e-6) are split into an index
    buffer (a stable argsort of the per-triangle mask, opaque first) so
    the two passes draw disjoint index ranges: vertices, shading slots and
    AO results never move, the ordering is transient."""

    def __init__(
        self,
        soup: np.ndarray,
        occ: ArrayLike,
        S: ArrayLike,
        light_scale: float = 1.0,
        sky: float = 0.0,
        edges: Facets | None = None,
        device: wgpu.GPUDevice | None = None,
    ) -> None:
        """`edges` is the soup's Facets template: passing it uploads the
        template facets' edge-line table for the facet-outline ink
        (`draw(edges=True, ...)`; None = outlines unavailable)."""

        self.device = device = device or get_device()
        self._p = soup["p"]  # soup positions, for the per-draw depth bracket
        self._n_verts = len(soup)
        self.n_slots = len(occ)
        self._light_scale, self._sky = light_scale, sky
        self._vbuf = _buf(device, soup.tobytes(), wgpu.BufferUsage.VERTEX)
        self._ibuf = None
        self._apply_alphas(soup)  # opacity routing (translucent index buffer)
        self._fbuf = _buf(
            device,
            np.concatenate(
                [np.asarray(occ, np.float32), np.asarray(S, np.float32)]
            ).tobytes(),
            wgpu.BufferUsage.STORAGE,
        )
        self._ubuf = _buf(device, b"\0" * 160, wgpu.BufferUsage.UNIFORM)
        # the template facets' edge lines (a 16 B all-padding table when the
        # outlines are off: the shader gate returns before any read)
        etab = (
            facet_edge_table(edges)
            if edges is not None
            else np.full(4, -1e30, np.float32)
        )
        self._E = int(edges.E) if edges is not None else 1
        self._ebuf = _buf(device, etab.tobytes(), wgpu.BufferUsage.STORAGE)
        self._pipes = {}  # (kind, color format) -> (pipeline, raster bind group)
        self._att = {}  # (width, height, color format) -> attachment bundle

    def draw(
        self,
        target_view,
        width: int,
        height: int,
        view: ArrayLike,
        vfov: float,
        light: ArrayLike,
        format=wgpu.TextureFormat.rgba8unorm,
        clear: tuple = (0.0, 0.0, 0.0, 0.0),
        edges: bool = False,
        edge_width: float = 0.05,
    ) -> None:
        """Rasterize into `target_view` at width x height with the camera
        (view, vfov) and unit `light`.

        The projection is composed here: the depth bracket runs from the
        image plane to the deepest soup vertex in front of it, so nothing
        clips and geometry behind the plane is not drawn (tachyon's
        t > 0 ortho rays).  All-opaque soups MSAA-resolve straight into the
        target (the byte-exact single-pass path); translucent soups resolve
        into offscreen attachments and a fullscreen pass composites the
        target from them.  `edges=True` turns on the facet-boundary ink
        : an `edge_width` SCENE-UNIT wide line centered on
        every facet boundary of the opaque bodies -- half the strip on each
        side, so shared facet junctions ink once, not twice; resolution
        independent, like fresnel's `outline_width`; color only.  The
        Raster needs the template (`edges=` at construction) for the ink."""
        enc = self.device.create_command_encoder()
        q_view = (
            target_view
            if not self._trans
            else self._wboit_targets(width, height, format)["q_res"].create_view()
        )
        self._passes(
            enc,
            format,
            width,
            height,
            view,
            vfov,
            light,
            q_view,
            clear,
            edges,
            edge_width,
        )
        if self._trans:  # the fullscreen composite into the target
            pipe, _ = self._pipe("composite", format)
            rp = enc.begin_render_pass(
                color_attachments=[
                    {
                        "view": target_view,
                        "clear_value": clear,
                        "load_op": "clear",
                        "store_op": "store",
                    }
                ]
            )
            rp.set_pipeline(pipe)
            rp.set_bind_group(0, self._comp_bind(width, height, format))
            rp.draw(3, 1, 0, 0)
            rp.end()
        self.device.queue.submit([enc.finish()])

    def set_shadows(self, S: ArrayLike) -> None:
        """Rewrite the S half of the facet buffer (the key light moved)."""
        self.device.queue.write_buffer(
            self._fbuf, self.n_slots * 4, np.asarray(S, np.float32).tobytes()
        )

    def set_occ(self, occ: ArrayLike) -> None:
        """Rewrite the occ half of the facet buffer (the alphas changed:
        occluders weight the occlusion product, so compute had to re-run)."""
        self.device.queue.write_buffer(
            self._fbuf, 0, np.asarray(occ, np.float32).tobytes()
        )

    def set_soup(self, soup: np.ndarray) -> None:
        """Swap the vertex buffer's contents for `soup` -- same vertex
        count, e.g. the same scene at new per-type opacities.  Pipelines,
        attachments and the shading/edge buffers stay; the per-vertex alphas
        are re-read and the opaque/translucent routing redone, so a body
        crossing the opaque boundary moves its triangles between the two
        passes.  The interactive opacity controls' path: no recompile, one
        buffer rewrite."""
        if len(soup) != self._n_verts:
            raise ValueError(
                f"set_soup needs the raster's own vertex count "
                f"({self._n_verts}), got {len(soup)}"
            )
        self._p = soup["p"]
        self.device.queue.write_buffer(self._vbuf, 0, soup.tobytes())
        self._apply_alphas(soup)

    # ------------------------------------------------------------- internals
    def _apply_alphas(self, soup):
        """(Re)derive the opacity routing from the soup's per-vertex
        alphas: the opaque/translucent split (a triangle takes its alpha
        from any vertex -- they are per body) and, when any translucent
        triangle exists, the stable opaque-first index buffer."""
        tri_alpha = (
            np.asarray(soup["a"], np.float64).reshape(-1, 3)[:, 0]
            if len(soup)
            else np.zeros(0)
        )
        translucent = tri_alpha < 1.0 - OPAQUE_EPS
        self._trans = bool(translucent.any())
        self._n_opaque = 3 * int((~translucent).sum())
        if not self._trans:
            return
        order = np.argsort(translucent, kind="stable")  # opaque triangles first
        idx = (3 * order[:, None] + np.arange(3)).ravel().astype(np.uint32)
        if self._ibuf is None:  # the first translucent triangle this Raster sees
            self._ibuf = _buf(self.device, idx.tobytes(), wgpu.BufferUsage.INDEX)
        else:  # same triangle count as before: rewrite the indices in place
            self.device.queue.write_buffer(self._ibuf, 0, idx.tobytes())

    def _pipe(self, kind, fmt):
        key = (kind, fmt)
        if key not in self._pipes:
            pipe = _pipeline(self.device, fmt, kind)
            bind = None
            if kind != "composite":
                # the translucent pass no longer reads the edge table, so
                # its auto layout drops that binding (opaque-only ink)
                bufs = [self._ubuf, self._fbuf]
                if kind in ("opaque", "cover"):
                    bufs.append(self._ebuf)
                bind = _bind(self.device, pipe.get_bind_group_layout(0), bufs)
            self._pipes[key] = (pipe, bind)
        return self._pipes[key]

    def _passes(
        self,
        enc,
        fmt,
        width,
        height,
        view,
        vfov,
        light,
        q_view,
        clear,
        edges,
        edge_width,
    ):
        """Record the opaque pass (and the translucent pass when the soup
        has translucent triangles), resolving the quantized opaque color
        into q_view."""
        if not vfov > 0:
            raise ValueError(f"vfov (vertical half-extent) must be > 0, got {vfov!r}")
        if edges and self._E == 0:
            raise ValueError(
                "edges need the template: construct the Raster with edges=<Facets>"
            )
        u = self._uniforms(view, vfov, width, height, light, clear, edges, edge_width)
        self.device.queue.write_buffer(self._ubuf, 0, u.tobytes())
        att = self._targets(width, height, fmt)
        if not self._trans:
            # the unchanged all-opaque path: one quantizing pass, MSAA
            # resolve directly into the target, depth discarded
            pipe, bind = self._pipe("opaque", fmt)
            rp = enc.begin_render_pass(
                color_attachments=[
                    {
                        "view": att["msaa"].create_view(),
                        "resolve_target": q_view,
                        "clear_value": clear,
                        "load_op": "clear",
                        "store_op": "discard",
                    }
                ],
                depth_stencil_attachment={
                    "view": att["depth"].create_view(),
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
            return
        pipe, bind = self._pipe("cover", fmt)
        rp = enc.begin_render_pass(
            color_attachments=[
                {
                    "view": att["msaa"].create_view(),
                    "resolve_target": q_view,
                    "clear_value": clear,
                    "load_op": "clear",
                    "store_op": "discard",
                },
                {  # coverage revealage: cleared 1, zeroed per covered sample
                    "view": att["rcov_msaa"].create_view(),
                    "clear_value": (1.0, 1.0, 1.0, 1.0),
                    "load_op": "clear",
                    "store_op": "store",
                },
            ],
            depth_stencil_attachment={  # kept for the translucent pass
                "view": att["depth"].create_view(),
                "depth_clear_value": 1.0,
                "depth_load_op": "clear",
                "depth_store_op": "store",
            },
        )
        rp.set_pipeline(pipe)
        rp.set_bind_group(0, bind)
        rp.set_vertex_buffer(0, self._vbuf)
        rp.set_index_buffer(self._ibuf, "uint32")
        rp.draw_indexed(self._n_opaque, 1, 0, 0, 0)
        rp.end()
        pipe, bind = self._pipe("trans", fmt)
        rp = enc.begin_render_pass(
            color_attachments=[
                {
                    "view": att["accum_msaa"].create_view(),
                    "resolve_target": att["accum_res"].create_view(),
                    "clear_value": (0.0, 0.0, 0.0, 0.0),
                    "load_op": "clear",
                    "store_op": "discard",
                },
                {  # translucent-only transmittance, cleared 1
                    "view": att["rtl_msaa"].create_view(),
                    "resolve_target": att["rtl_res"].create_view(),
                    "clear_value": (1.0, 1.0, 1.0, 1.0),
                    "load_op": "clear",
                    "store_op": "discard",
                },
                {  # the pass-1 coverage revealage, carried on
                    "view": att["rcov_msaa"].create_view(),
                    "resolve_target": att["rcov_res"].create_view(),
                    "load_op": "load",
                    "store_op": "discard",
                },
            ],
            depth_stencil_attachment={  # test against opaque depth, no write
                "view": att["depth"].create_view(),
                "depth_clear_value": 1.0,
                "depth_load_op": "load",
                "depth_store_op": "discard",
            },
        )
        rp.set_pipeline(pipe)
        rp.set_bind_group(0, bind)
        rp.set_vertex_buffer(0, self._vbuf)
        rp.set_index_buffer(self._ibuf, "uint32")
        rp.draw_indexed(self._n_verts - self._n_opaque, 1, self._n_opaque, 0, 0)
        rp.end()

    def _uniforms(self, view, vfov, width, height, light, clear, edges, edge_width):
        """The Uniforms struct (raster.wgsl) as flat float32."""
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
        # WBOIT depth weight: clip.z -> [0, 1] over the soup's OWN depth
        # extent (the projection bracket compresses toward 1 when the eye
        # is far from the scene), so sliding the eye along the view axis
        # changes no byte of a translucent render either.  zs.max needs no
        # initial: every zs is negative unless geometry sits behind the
        # image plane, which the max(0, .) clamp folds away.
        d_near = max(0.0, -float(zs.max())) if len(zs) else 0.0
        extent = max(far - d_near, 1e-30)
        # the outline is HALF edge_width per facet (each facet inks its own
        # half of every shared edge line), centered on the edge lines: an
        # edge_width-wide line in SCENE units, half of it at the silhouettes
        u = np.zeros(40, np.float32)
        u[:16] = (proj @ view).astype(np.float32).T.ravel()  # column-major
        u[16:20], u[20] = [*np.asarray(light, np.float64), self._light_scale], self._sky
        u[26] = 0.5 * edge_width if edges else -1.0  # view.z; <= 0: outlines off
        u[28:32] = [
            float(self._E),  # geom.x: the edge table's per-facet stride
            0.0,  # geom.y unused
            (far + 2.0 * pad) / extent,
            (-pad - d_near) / extent,
        ]
        u[32:36] = [*clear[:3], 1.0 if clear[3] >= 1.0 else 0.0]
        return u

    def _targets(self, width, height, format):
        key = (width, height, format)
        if key not in self._att:
            self._att = {  # drop stale sizes of this format (resize churn)
                k: v for k, v in self._att.items() if k[2] != format
            }
            ra = wgpu.TextureUsage.RENDER_ATTACHMENT
            self._att[key] = {
                "msaa": self.device.create_texture(
                    size=(width, height, 1), format=format, usage=ra, sample_count=MSAA
                ),
                "depth": self.device.create_texture(
                    size=(width, height, 1),
                    format=wgpu.TextureFormat.depth24plus,
                    usage=ra,
                    sample_count=MSAA,
                ),
            }
        return self._att[key]

    def _wboit_targets(self, width, height, format):
        """The translucent path's extra attachments (created on first use):
        the resolved opaque color q, the accumulation buffer, the two
        revealage products and their multisampled sources.  q resolves
        rgba8unorm (tachyon quantization); everything else rgba16float --
        WebGPU rejects multisampled 32-bit float targets."""
        bundle = self._targets(width, height, format)
        if "q_res" in bundle:  # idempotent: reused by draw and render_rgba
            return bundle
        ra, ex = (
            wgpu.TextureUsage.RENDER_ATTACHMENT,
            wgpu.TextureUsage.RENDER_ATTACHMENT
            | wgpu.TextureUsage.COPY_SRC
            | wgpu.TextureUsage.TEXTURE_BINDING,
        )

        def tex(fmt, sample_count, usage):
            return self.device.create_texture(
                size=(width, height, 1),
                format=fmt,
                usage=usage,
                sample_count=sample_count,
            )

        bundle["q_res"] = tex(wgpu.TextureFormat.rgba8unorm, 1, ex)
        for name in ("accum", "rtl", "rcov"):
            bundle[name + "_msaa"] = tex(WBOIT_FMT, MSAA, ra)
            bundle[name + "_res"] = tex(WBOIT_FMT, 1, ex)
        return bundle

    def _comp_bind(self, width, height, fmt):
        """The composite pass's bind group, owned by the attachment bundle
        it reads (a resize drops both together)."""
        bundle = self._att[(width, height, fmt)]
        if "comp_bind" not in bundle:
            pipe, _ = self._pipe("composite", fmt)
            bundle["comp_bind"] = self.device.create_bind_group(
                layout=pipe.get_bind_group_layout(0),
                entries=[
                    {
                        "binding": 0,
                        "resource": {
                            "buffer": self._ubuf,
                            "offset": 0,
                            "size": self._ubuf.size,
                        },
                    }
                ]
                + [
                    {"binding": i, "resource": bundle[n].create_view()}
                    for i, n in enumerate(
                        ["q_res", "accum_res", "rtl_res", "rcov_res"], 1
                    )
                ],
            )
        return bundle["comp_bind"]


def _read_pixels(device, texture, width, height, dtype):
    """One-shot readback of a resolved 4-channel texture -> (H, W, 4)."""
    bytes_px = 4 * np.dtype(dtype).itemsize
    pitch = math.ceil(width * bytes_px / 256) * 256  # bytes_per_row: 256 | pitch
    rbuf = device.create_buffer(
        size=pitch * height, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ
    )
    enc = device.create_command_encoder()
    enc.copy_texture_to_buffer(
        {"texture": texture},
        {"buffer": rbuf, "bytes_per_row": pitch},
        (width, height, 1),
    )
    device.queue.submit([enc.finish()])
    rbuf.map_sync(wgpu.MapMode.READ)
    img = (
        np.frombuffer(rbuf.read_mapped(), dtype)
        .reshape(height, pitch // np.dtype(dtype).itemsize)[:, : width * 4]
        .reshape(height, width, 4)
        .copy()
    )
    rbuf.unmap()
    return img


def _composite(q_img, accum, rtl, rcov, opaque_bg):
    """The WBOIT composite on the CPU, in float64:

        chat = accum.rgb / accum.a      alpha-weighted average layer color
        a    = 1 - Rcov                 exact total opacity, per sample
        prem = chat*(1 - Rtl) + (Rtl - Rcov)*q + Rcov*bg
        straight = prem / a

    Rtl - Rcov counts exactly the samples the opaque body won the depth
    test, so both the alpha and the opaque color's weight are exact per
    MSAA sample: compositing from one independently averaged revealage
    errs by up to 64/255 where an opaque MSAA edge overlaps translucent
    geometry behind it.  Quantization is floor(255 c + 1/2), not tachyon's
    trunc: these pixels have no trunc'd counterpart."""
    cov = q_img[..., 3:4].astype(np.float64) / 255.0
    q = np.where(
        cov > 0.0,
        q_img[..., :3].astype(np.float64) / 255.0 / np.maximum(cov, 1.0 / 255.0),
        0.0,
    )
    aw = accum[..., 3:4]
    chat = np.where(aw > 0.0, accum[..., :3] / np.maximum(aw, 1e-30), 0.0)
    rtl_v, rcov_v = rtl[..., 0:1], rcov[..., 0:1]
    a = np.clip(1.0 - rcov_v, 0.0, 1.0)
    bg = np.asarray(BG if opaque_bg else (0.0, 0.0, 0.0), np.float64)
    prem = chat * (1.0 - rtl_v) + (rtl_v - rcov_v) * q + rcov_v * bg
    af = np.where(opaque_bg, 1.0, a)
    straight = np.where(af > 0.0, prem / np.maximum(af, 1e-30), 0.0)
    out = np.zeros(q_img.shape, np.uint8)
    out[..., :3] = np.clip(np.floor(straight * 255.0 + 0.5), 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(np.floor(af[..., 0] * 255.0 + 0.5), 0, 255).astype(np.uint8)
    return out


def render_rgba(
    soup: np.ndarray,
    occ: ArrayLike,
    S: ArrayLike,
    width: int,
    height: int,
    view: ArrayLike,
    vfov: float,
    light: ArrayLike,
    light_scale: float = 1.0,
    sky: float = 0.0,
    opaque_bg: bool = False,
    edges: Facets | None = None,
    edge_width: float = 0.05,
    device: wgpu.GPUDevice | None = None,
) -> np.ndarray:
    """Orthographic raster of the soup offscreen -> (H, W, 4) uint8,
    straight alpha.

    `view` from look_at and `vfov`, OVITO's orthographic Viewport.fov: the
    vertical HALF-extent of the view in world units (the horizontal
    half-extent is vfov * width / height; the image spans -vfov..+vfov).
    The projection is composed at draw time -- nothing to pick and nothing
    to get wrong: the depth bracket runs from the image plane to the
    deepest vertex in front of it, so the soup can never clip itself, and
    geometry behind the plane is not drawn, like tachyon's t > 0 ortho
    rays.  `occ`/`S` flat arrays (ao_gpu.compute or injected).  Defaults
    give the medium_shader; light_scale=AO_LIGHT_SCALE and sky=AO_SKY give
    the full_shader.  Transparent background unless opaque_bg.

    Any body with soup alpha < 1 (build_soup alphas) renders through the
    weighted-blended-OIT path and composites on the CPU; all-opaque soups
    take the single-pass quantizing path, bit for bit.  `edges` is the
    soup's Facets template: passing it draws an `edge_width` SCENE-UNIT
    wide black line centered on every facet boundary of the OPAQUE bodies
    (an analytic per-fragment distance to the ORIGINAL hull polygon's edge
    lines in facet-plane coordinates, which the soup's fan triangles share;
    the pixel-area coverage is exact; color only).  A facet's own fan
    diagonals are no edge line of the table, so triangulation subdivisions
    draw no ink.  The width is resolution independent -- fresnel's
    `outline_width` semantics -- so a line covers the same slice of the
    scene at every render size.

    """
    clear = (*BG, 1.0) if opaque_bg else (0.0, 0.0, 0.0, 0.0)
    if not len(soup):  # an empty soup renders pure background
        img = np.zeros((height, width, 4), np.uint8)
        if opaque_bg:
            img[..., :3] = np.round(np.asarray(BG) * 255).astype(np.uint8)
            img[..., 3] = 255
        return img
    r = Raster(
        soup,
        occ,
        S,
        light_scale=light_scale,
        sky=sky,
        edges=edges,
        device=device,
    )
    device = r.device
    fmt = wgpu.TextureFormat.rgba8unorm
    qtex = device.create_texture(
        size=(width, height, 1),
        format=fmt,
        usage=wgpu.TextureUsage.RENDER_ATTACHMENT | wgpu.TextureUsage.COPY_SRC,
    )
    if not r._trans:  # the unchanged all-opaque readback
        r.draw(
            qtex.create_view(),
            width,
            height,
            view,
            vfov,
            light,
            format=fmt,
            clear=clear,
            edges=edges is not None,
            edge_width=edge_width,
        )
        img = _read_pixels(device, qtex, width, height, np.uint8)
        # resolved pixels are premultiplied by MSAA coverage (alpha = k/4);
        # recover straight RGB exactly, as tachyon would have written it
        a = img[..., 3:4].astype(np.float64)
        img[..., :3] = np.where(
            a > 0,
            np.rint(img[..., :3].astype(np.float64) * 255.0 / np.maximum(a, 1)),
            0,
        ).astype(np.uint8)
        return img
    att = r._wboit_targets(width, height, fmt)
    enc = device.create_command_encoder()
    r._passes(
        enc,
        fmt,
        width,
        height,
        view,
        vfov,
        light,
        qtex.create_view(),
        clear,
        edges is not None,
        edge_width,
    )
    device.queue.submit([enc.finish()])
    q_img = _read_pixels(device, qtex, width, height, np.uint8)
    accum = _read_pixels(device, att["accum_res"], width, height, np.float16)
    rtl = _read_pixels(device, att["rtl_res"], width, height, np.float16)
    rcov = _read_pixels(device, att["rcov_res"], width, height, np.float16)
    return _composite(
        q_img,
        accum.astype(np.float64),
        rtl.astype(np.float64),
        rcov.astype(np.float64),
        opaque_bg,
    )
