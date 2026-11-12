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
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import wgpu
from numpy.typing import ArrayLike

from .geometry import CAPSULE_DTYPE, SOUP_DTYPE, SPRITE_DTYPE, Facets, facet_edge_table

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
# the sphere color pass writes PER SAMPLE (alpha-to-coverage masks): the
# covered samples take the sphere's color outright (REPLACE), the
# uncovered ones keep the opaque layer's -- exactly an MSAA triangle --
# and the alpha channel stays the opaque layer's own coverage
_REPLACE_RGB = {
    "color": {"src_factor": "one", "dst_factor": "zero", "operation": "add"},
    "alpha": {"src_factor": "zero", "dst_factor": "one", "operation": "add"},
}
# the sphere-coverage target: 1 per covered sample, 0 elsewhere
_COVER = {
    "color": {"src_factor": "one", "dst_factor": "zero", "operation": "add"},
    "alpha": {"src_factor": "one", "dst_factor": "zero", "operation": "add"},
}
# the cover pass's write into the COLOR target's alpha channel: rgb stays
# (src factor zero), alpha becomes 1 at the samples the sphere's a2c mask
# covers.  The channel is only ever 0 or 1 per sample (the clear value, the
# opaque triangles' 1, this pass's 1), so replace IS the union -- and the
# MSAA resolve then averages the exact per-sample opaque coverage instead
# of a composition of two independently averaged coverages
_UNION = {
    "color": {"src_factor": "zero", "dst_factor": "one", "operation": "add"},
    "alpha": {"src_factor": "one", "dst_factor": "zero", "operation": "add"},
}
# the revealage target of scover_cover is written by the raw 0 REPLACE (no
# blend: the fragment's own vec4(0) zeroes it at the masked samples)
COV_FMT = wgpu.TextureFormat.rgba8unorm  # the sphere coverage, 0..1 per sample
GID_FMT = wgpu.TextureFormat.rgba16uint  # per-sample sphere winner ids
# (r32uint cannot be multisampled; rgba16uint caps the winning body id at
# 65 534, checked in set_sprites -- body ids, so a mixed scene's spheres
# can sit past many polyhedron bodies)


# (device, color format, kind) -> render pipeline.  A pipeline is immutable
# and device-scoped, and building one re-parses the module and asks Metal to
# compile it (~2-5 ms, cached by source hash): a one-shot render_rgba loop --
# or any fresh Raster over an unchanged scene -- would otherwise pay that
# every frame.  Same lifetime rule as ao_gpu._PIPES.
_PIPES = {}


def _pipeline(device, fmt, kind):
    """The cached pipeline variant for `kind` (see _build_pipeline)."""
    key = (device, fmt, kind)
    if key not in _PIPES:
        _PIPES[key] = _build_pipeline(device, fmt, kind)
    return _PIPES[key]


def _build_pipeline(device, fmt, kind):
    """One pipeline variant for the SOUP_DTYPE / SPRITE_DTYPE layouts.

    opaque: 1 color target, depth write -- the all-opaque quantizing path.
    cover:  the opaque pass when translucent triangles exist: the same
            target plus the coverage revealage (cleared 1, multiplied by
            1 - src.a = 0 per covered opaque sample).
    trans:  the translucent pass: accumulation + the two revealage
            products, back-face culled, depth-tested without write.
    composite: the fullscreen WBOIT composite (on-screen draws).
    scover: the spheres' pass 1: every fragment solves its exact hit and
            writes its per-sample depth, the coverage target (+ the
            coverage revealage, scover_cover), its body id and a 1 into
            the color target's alpha (_UNION: the opaque layer's exact
            per-sample coverage union) -- no shaded color, no physics.
            The id write rides the same depth test and alpha-to-coverage
            mask the color write rides, so the target holds the sphere
            that WON each MSAA sample.
    sshade: the spheres' pass 2: the sprites redrawn in REVERSE instance
            order, depth-tested less-EQUAL without write, each fragment
            running the shared pair physics ONLY when its body owns a
            sample of the pixel (the ids from scover) -- the hidden ~7 of
            8 overlapping fragments discard after four texture loads
            instead of walking the AO candidate list (SPHERES.md F).
    capsule / capsule_cover: the capsules' ONE pass (no physics to
            amortize, so no winner ids; the cover variant also zeroes the
            coverage revealage raw): the exact hit, its depth, the coverage
            scratch (the a2c mask source) and the color."""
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
    sprite_attrs = [
        {"shader_location": i, "format": f, "offset": SPRITE_DTYPE.fields[n][1]}
        for i, (n, f) in enumerate(
            [
                ("p", "float32x3"),
                ("r", "float32"),
                ("c", "float32x3"),
                ("a", "float32"),
                ("id", "uint32"),
            ]
        )
    ]
    capsule_attrs = [
        {"shader_location": i, "format": f, "offset": CAPSULE_DTYPE.fields[n][1]}
        for i, (n, f) in enumerate([("p0", "float32x3"), ("p1", "float32x3"),
                                    ("r", "float32"), ("c", "float32x3")])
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
    if kind in ("scover", "scover_cover"):
        targets = [{"format": COV_FMT, "blend": _COVER},   # 0: float (a2c)
                   {"format": GID_FMT}]                     # 1: winner ids
        if kind == "scover_cover":
            targets.append({"format": WBOIT_FMT})  # rcov := 0 (the raw write)
        targets.append({"format": fmt, "blend": _UNION})  # the union alpha
        return device.create_render_pipeline(
            layout="auto",
            vertex={
                "module": shader,
                "entry_point": "vs_sprite",
                "buffers": [{"array_stride": SPRITE_DTYPE.itemsize, "step_mode": "instance", "attributes": sprite_attrs}],
            },
            primitive={"topology": "triangle-list", "cull_mode": "none"},
            depth_stencil={
                "format": wgpu.TextureFormat.depth24plus,
                "depth_write_enabled": True,  # the winners' per-sample depth
                "depth_compare": "less",      # the single-pass semantics
            },
            multisample={"count": MSAA,
                         "alpha_to_coverage_enabled": True},  # per SAMPLE
            fragment={
                "module": shader,
                "entry_point": "fs_scover_cover" if kind == "scover_cover" else "fs_scover",
                "targets": targets,
            },
        )
    if kind == "sshade":  # the sphere shade pass: physics for owners only
        return device.create_render_pipeline(
            layout="auto",
            vertex={
                "module": shader,
                "entry_point": "vs_sprite",
                "buffers": [{"array_stride": SPRITE_DTYPE.itemsize, "step_mode": "instance", "attributes": sprite_attrs}],
            },
            primitive={"topology": "triangle-list", "cull_mode": "none"},
            depth_stencil={
                "format": wgpu.TextureFormat.depth24plus,
                "depth_write_enabled": False,
                # each winner compares against the depth it stored in the
                # cover pass; the REVERSED instance order makes the last
                # writer at a sample the first-drawn, restoring the strict
                # less tie-break at exact depth ties
                "depth_compare": "less-equal",
            },
            multisample={"count": MSAA,
                         "alpha_to_coverage_enabled": True},  # per SAMPLE
            fragment={
                "module": shader,
                "entry_point": "fs_sshade",
                "targets": [{"format": fmt, "blend": _REPLACE_RGB}],
            },
        )
    if kind == "strans":  # a ghost sphere: WBOIT by exact coverage
        return device.create_render_pipeline(
            layout="auto",
            vertex={
                "module": shader,
                "entry_point": "vs_sprite",
                "buffers": [{"array_stride": SPRITE_DTYPE.itemsize, "step_mode": "instance", "attributes": sprite_attrs}],
            },
            primitive={"topology": "triangle-list", "cull_mode": "none"},
            depth_stencil={
                "format": wgpu.TextureFormat.depth24plus,
                "depth_write_enabled": False,
                "depth_compare": "less",  # occlusion by opaque bodies, exact
            },
            multisample={"count": MSAA},
            fragment={
                "module": shader,
                "entry_point": "fs_strans",
                "targets": [
                    {"format": WBOIT_FMT, "blend": _ADD},  # accum +=
                    {"format": WBOIT_FMT, "blend": _MUL},  # Rtl *= 1 - a*c
                    {"format": WBOIT_FMT, "blend": _MUL},  # Rcov *= 1 - a*c
                ],
            },
        )
    if kind in ("capsule", "capsule_cover"):
        # the capsules' one pass: the a2c mask must come from a float/unorm
        # attachment 0, so the coverage target rides first and the color
        # target LAST (scover's own arrangement); the cover variant appends
        # the revealage between them, written raw (no blend)
        targets = [{"format": COV_FMT, "blend": _COVER}]    # 0: float (a2c)
        if kind == "capsule_cover":
            targets.append({"format": WBOIT_FMT})  # rcov := 0 (the raw write)
        targets.append({"format": fmt, "blend": _COVER})    # the real target
        return device.create_render_pipeline(
            layout="auto",
            vertex={
                "module": shader,
                "entry_point": "vs_capsule",
                "buffers": [{"array_stride": CAPSULE_DTYPE.itemsize, "step_mode": "instance", "attributes": capsule_attrs}],
            },
            primitive={"topology": "triangle-list", "cull_mode": "none"},
            depth_stencil={
                "format": wgpu.TextureFormat.depth24plus,
                "depth_write_enabled": True,   # the exact hit's own depth
                "depth_compare": "less",       # occlusion both ways, exact
            },
            multisample={"count": MSAA,
                         "alpha_to_coverage_enabled": True},  # per SAMPLE
            fragment={
                "module": shader,
                "entry_point": "fs_capsule_cover" if kind == "capsule_cover" else "fs_capsule",
                "targets": targets,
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


def _edge_templates(edges):
    """`edges` normalized to a tuple of Facets: one template as itself, a
    sequence taken in order (uniq order, the soup's global facet ids), None
    or empty as ().  Anything else is a TypeError -- the ink reads these
    tables verbatim."""
    if edges is None:
        return ()
    if isinstance(edges, Facets):
        return (edges,)
    seq = tuple(edges)
    for t in seq:
        if not isinstance(t, Facets):
            raise TypeError(f"edges are Facets templates, got {t!r}")
    return seq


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
    AO results never move, the ordering is transient.

    Capsules (bonds, cell outlines) are opaque decoration drawn
    analytically with no physics buffers."""

    def __init__(
        self,
        soup: np.ndarray,
        occ: ArrayLike,
        S: ArrayLike,
        light_scale: float = 1.0,
        sky: float = 0.0,
        edges: "Facets | Sequence[Facets] | None" = None,
        device: wgpu.GPUDevice | None = None,
        sprites: np.ndarray | None = None,
        capsules: np.ndarray | None = None,
        pixel=None,
    ) -> None:
        """`edges` is the soup's polyhedron template(s) for the facet
        outline ink: ONE Facets or a SEQUENCE in uniq order (the soup's
        global facet ids already run over several -- per-type scaled copies
        are exactly that), None = `draw` refuses `edges=True`.
        `sprites` is build_sprites' array -- the scene's analytic spheres,
        drawn as exact orthographic disks with per-pixel AO/shadows from
        `pixel`, the matching ao_gpu.PixelScene (sprites without it: the
        draw refuses them; None + None = no spheres).  `capsules` is
        build_capsules' array: opaque bonds / cell outlines, exact
        spherocylinders, no physics at all."""

        self.device = device = device or get_device()
        self._p_soup = soup["p"] if len(soup) else np.zeros((0, 3))
        self._p = self._p_soup  # + the sprite centers, for the depth bracket
        self._n_verts = len(soup)
        self.n_slots = len(occ)
        self._light_scale, self._sky = light_scale, sky
        self._vbuf = _buf(device, soup.tobytes(), wgpu.BufferUsage.VERTEX)
        self._ibuf = None
        self._fbuf = _buf(
            device,
            np.concatenate(
                [np.asarray(occ, np.float32), np.asarray(S, np.float32)]
            ).tobytes(),
            wgpu.BufferUsage.STORAGE,
        )
        self._ubuf = _buf(device, b"\0" * 208, wgpu.BufferUsage.UNIFORM)
        # the templates' facet edge lines, concatenated in uniq order (the
        # soup's global facet ids run over the templates in the same order;
        # each table padded to the shared stride E -- a 16 B all-padding
        # table when the outlines are off: the shader gate returns before
        # any read)
        etmpl = _edge_templates(edges)
        self._E = max((t.E for t in etmpl), default=0)  # 0: no template
        etab = (
            np.concatenate([facet_edge_table(t, self._E) for t in etmpl])
            if etmpl
            else np.full(4, -1e30, np.float32)
        )
        self._ebuf = _buf(device, etab.tobytes(), wgpu.BufferUsage.STORAGE)
        # the analytic spheres (SPRITE_DTYPE; None/empty = none) and the
        # PixelScene whose shade pass computes their AO/shadows per pixel
        self._sprites = None
        self._spritbuf = None
        self._spritbuf_rev = None  # the opaque prefix reversed (the shade pass)
        self._n_sprites = 0
        self._n_s_opaque = 0
        self._spr_trans = False
        self._pixel = None
        # the analytic capsules (CAPSULE_DTYPE; None/empty = none): opaque
        # decoration, one pass, no pair physics -- bound once here (nothing
        # swaps them live, unlike the sprites the opacity tile rewrites)
        self._capsules = None
        self._capbuf = None
        self._n_capsules = 0
        self._r_pad = 0.0  # the sprite/capsule radii pad for the depth bracket
        self._apply_alphas(soup)  # triangle opacity routing
        if sprites is not None and len(sprites):
            self.set_sprites(sprites)
        if capsules is not None and len(capsules):
            self.set_capsules(capsules)
        if pixel is not None:
            self.set_pixel(pixel)
        self._pipes = {}  # (kind, color format) -> (pipeline, raster bind group)
        self._att = {}  # (width, height, color format) -> attachment bundle

    def set_sprites(self, sprites: np.ndarray) -> None:
        """Swap the sphere sprites (same body ids; e.g. new colors or
        opacities): one buffer rewrite, no pipeline churn.  The buffer is
        reordered opaque-first (stable), so the cover/shade passes draw the
        opaque spheres and the ghost pass the rest, by first_instance.
        A second buffer holds the OPAQUE prefix REVERSED: the shade pass
        draws from it so its last writer at a sample is the cover pass's
        first -- the strict-less tie-break, restored."""
        self._sprites = sprites
        self._n_sprites = len(sprites)
        # the winner-id target is u16: the LARGEST body id + 1 must fit (the
        # ids are BODY indices, so a mixed scene's spheres can sit high)
        if self._n_sprites and int(sprites["id"].max()) + 1 > 65535:
            raise ValueError(
                f"body id {int(sprites['id'].max())} exceeds the winner-id "
                "target's 65 534 (rgba16uint)"
            )
        # the depth bracket must cover the spheres too (their deepest
        # point sits r_max beyond the center): pad both ends
        self._rebind_p()
        opaque = np.asarray(sprites["a"], np.float64) >= 1.0 - OPAQUE_EPS
        self._n_s_opaque = 6 * int(opaque.sum())
        self._spr_trans = bool((~opaque).any())
        up = sprites[np.argsort(~opaque, kind="stable")]
        n_op = self._n_s_opaque // 6
        rev = up[:n_op][::-1].copy()
        if self._spritbuf is None:
            self._spritbuf = _buf(self.device, up.tobytes(), wgpu.BufferUsage.VERTEX)
            # sized for the WHOLE sprite set, not the opaque prefix: the
            # prefix can grow back when a later set_sprites raises an
            # opacity again, and a size-0 buffer is invalid anyway when
            # every sprite starts translucent -- the shade pass reads
            # only the instances it draws
            self._spritbuf_rev = _buf(
                self.device,
                b"\0" * (sprites.dtype.itemsize * len(sprites)),
                wgpu.BufferUsage.VERTEX,
            )
        else:
            self.device.queue.write_buffer(self._spritbuf, 0, up.tobytes())
        if len(rev):
            self.device.queue.write_buffer(self._spritbuf_rev, 0, rev.tobytes())
        self._route()
        self._ensure_ibuf()

    def set_capsules(self, capsules: np.ndarray) -> None:
        """Swap the capsules (ANY count -- adding or removing bonds live):
        one buffer rewrite, a fresh buffer only when the count grew, no
        other churn."""
        self._capsules = capsules
        self._n_capsules = len(capsules)
        self._rebind_p()
        data = capsules.tobytes()
        if not data:
            return  # the empty set: the count alone removes them (and a
            # zero-length write_buffer is invalid -- wgpu raises on it)
        if self._capbuf is not None and self._capbuf.size >= len(data):
            self.device.queue.write_buffer(self._capbuf, 0, data)
        else:  # first use, or more capsules than the buffer holds
            self._capbuf = _buf(self.device, data, wgpu.BufferUsage.VERTEX)

    def _rebind_p(self):
        """The depth-bracket points (soup vertices, sprite centers, both
        capsule endpoints) and its radius pad (the largest sphere/capsule
        radius: each kind's surface sits that far past its points)."""
        pts = [self._p_soup] if len(self._p_soup) else []
        pad = 0.0
        for arr, key in ((self._sprites, "p"), (self._capsules, None)):
            if arr is not None and len(arr):
                pts.append(np.asarray(arr[key] if key else
                                      np.vstack([arr["p0"], arr["p1"]]), np.float64))
                pad = max(pad, float(arr["r"].max()))
        self._p, self._r_pad = (np.vstack(pts) if pts else self._p_soup), pad

    def set_pixel(self, pixel) -> None:
        """Bind the ao_gpu.PixelScene that shades the spheres' pixels (its
        light must match the draw's; the interactive view refreshes it with
        set_light when the camera-locked key light turns)."""
        self._pixel = pixel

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
        Raster needs the template(s) (`edges=` at construction) for the
        ink."""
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
        data = np.asarray(S, np.float32).tobytes()
        if not data:  # an all-sphere scene has no facet slots to update
            return
        self.device.queue.write_buffer(self._fbuf, self.n_slots * 4, data)

    def set_occ(self, occ: ArrayLike) -> None:
        """Rewrite the occ half of the facet buffer (the alphas changed:
        occluders weight the occlusion product, so compute had to re-run)."""
        data = np.asarray(occ, np.float32).tobytes()
        if not data:  # an all-sphere scene has no facet slots to update
            return
        self.device.queue.write_buffer(self._fbuf, 0, data)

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
        self._rebind_p()
        self._apply_alphas(soup)
        if len(soup):  # an all-sphere soup has no vertices to rewrite
            self.device.queue.write_buffer(self._vbuf, 0, soup.tobytes())

    # ------------------------------------------------------------- internals
    def _apply_alphas(self, soup):
        """(Re)derive the TRIANGLE opacity routing from the soup's
        per-vertex alphas: the opaque/translucent split (a triangle takes
        its alpha from any vertex -- they are per body) and, when anything
        is translucent, the stable opaque-first index buffer.  The SPHERES
        route in set_sprites (an instance buffer: the split is
        first_instance, no indices needed)."""
        tri_alpha = (
            np.asarray(soup["a"], np.float64).reshape(-1, 3)[:, 0]
            if len(soup)
            else np.zeros(0)
        )
        self._translucent = tri_alpha < 1.0 - OPAQUE_EPS
        self._tri_trans = bool(self._translucent.any())
        self._n_opaque = 3 * int((~self._translucent).sum())
        if self._tri_trans:  # (re)write: the translucent set may have moved
            self._build_ibuf(self._translucent)
        self._route()
        self._ensure_ibuf()

    def _build_ibuf(self, translucent):
        """(Re)write the stable opaque-first index buffer."""
        order = np.argsort(translucent, kind="stable")  # opaque first
        idx = (3 * order[:, None] + np.arange(3)).ravel().astype(np.uint32)
        if self._ibuf is None:  # first translucent triangle this Raster sees
            self._ibuf = _buf(self.device, idx.tobytes(), wgpu.BufferUsage.INDEX)
        else:  # same triangle count as before: rewrite indices in place
            self.device.queue.write_buffer(self._ibuf, 0, idx.tobytes())

    def _ensure_ibuf(self):
        """Build the opaque-first index buffer once anything is translucent:
        the WBOIT cover pass draws the opaque triangles by INDEX, so a
        translucent SPHERE alone (no translucent triangle) needs it too --
        an opaque-triangles-plus-ghost-spheres scene selects the
        translucent path without a translucent triangle to build it from."""
        if self._ibuf is None and self._n_verts and self._trans:
            self._build_ibuf(self._translucent)

    def _route(self):
        """Anything translucent (triangles or spheres) selects the WBOIT
        path for the whole draw."""
        self._trans = bool(getattr(self, "_tri_trans", False) or getattr(self, "_spr_trans", False))

    def _pipe(self, kind, fmt):
        key = (kind, fmt)
        if key not in self._pipes:
            pipe = _pipeline(self.device, fmt, kind)
            bind = None
            if kind not in ("composite", "sshade"):  # sshade: _shade_bind
                # the translucent pass no longer reads the edge table, so
                # its auto layout drops that binding (opaque-only ink)
                layout = pipe.get_bind_group_layout(0)
                entries = [{"binding": 0, "resource": {"buffer": self._ubuf, "offset": 0, "size": self._ubuf.size}}]
                if kind in ("opaque", "cover", "trans"):
                    # the facet slots (13) and the ink's edge table (14):
                    # past pairs.wgsl's 1-3 and the query's 5-9
                    entries += [
                        {"binding": 13, "resource": {"buffer": self._fbuf, "offset": 0, "size": self._fbuf.size}},
                    ]
                    if kind in ("opaque", "cover"):
                        entries.append({"binding": 14, "resource": {"buffer": self._ebuf, "offset": 0, "size": self._ebuf.size}})
                elif kind == "strans":  # a ghost sphere: the pair physics
                    entries += [
                        {"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                        for i, b in self._pixel.pass_buffers()
                    ]
                # else scover/scover_cover: uniforms only, no physics
                bind = self.device.create_bind_group(layout=layout, entries=entries)
            self._pipes[key] = (pipe, bind)
        return self._pipes[key]

    def _shade_bind(self, fmt, width, height):
        """The shade pass's bind group, owned by the attachment bundle it
        reads (a resize drops both): the shared pair physics buffers plus
        the per-sample winner-id texture the cover pass wrote."""
        bundle = self._att[(width, height, fmt)]
        if "shade_bind" not in bundle:
            pipe, _ = self._pipe("sshade", fmt)
            entries = [{"binding": 0, "resource": {"buffer": self._ubuf, "offset": 0, "size": self._ubuf.size}}] + [
                {"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                for i, b in self._pixel.pass_buffers()
            ] + [
                {"binding": 12, "resource": bundle["gid"].create_view()},
            ]
            bundle["shade_bind"] = self.device.create_bind_group(
                layout=pipe.get_bind_group_layout(0), entries=entries
            )
        return bundle["shade_bind"]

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
        """Record the triangle passes and, when the scene has spheres, the
        two sphere passes (cover then shade: which sphere won each sample,
        then the pair physics and Tachyon color for the winners only), and
        when it has capsules the capsule pass (one draw, no physics).  The
        triangles never resolve the color target while spheres or capsules
        are present -- the last analytic pass blends over them and resolves
        once."""
        if not vfov > 0:
            raise ValueError(f"vfov (vertical half-extent) must be > 0, got {vfov!r}")
        if edges and self._E == 0:
            raise ValueError(
                "edges need the template(s): construct the Raster with "
                "edges=<Facets or a sequence of them>"
            )
        if self._n_sprites and self._pixel is None:
            raise ValueError(
                "sprites need their PixelScene (pixel=): without it no sphere "
                "would draw.  Pass ao_gpu.PixelScene built from the same scene "
                "at the draw's light (see render_rgba)."
            )
        u = self._uniforms(view, vfov, width, height, light, clear, edges, edge_width)
        self.device.queue.write_buffer(self._ubuf, 0, u.tobytes())
        att = self._targets(width, height, fmt)
        spheres = bool(self._n_sprites)
        capsules = bool(self._n_capsules)
        ra = wgpu.TextureUsage.RENDER_ATTACHMENT
        if (spheres or capsules) and "cov_sph" not in att:
            # attachment 0 of the sphere AND capsule cover passes: the a2c
            # mask source, never read back (the color target's alpha
            # carries the union)
            att["cov_sph"] = self.device.create_texture(
                size=(width, height, 1), format=COV_FMT, usage=ra,
                sample_count=MSAA,
            )
        if spheres and "gid" not in att:
            # the per-sample WINNER IDS (cover pass writes, shade pass
            # reads: body id + 1, 0 = no sphere)
            att["gid"] = self.device.create_texture(
                size=(width, height, 1), format=GID_FMT,
                usage=ra | wgpu.TextureUsage.TEXTURE_BINDING,
                sample_count=MSAA,
            )
        if not self._trans:
            if not spheres and not capsules:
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
            # opaque triangles stored (no resolve), then the analytic passes
            # (spheres first: the capsule pass loads and resolves after them)
            tri_ran = False
            if self._n_verts:
                pipe, bind = self._pipe("opaque", fmt)
                rp = enc.begin_render_pass(
                    color_attachments=[
                        {
                            "view": att["msaa"].create_view(),
                            "clear_value": clear,
                            "load_op": "clear",
                            "store_op": "store",
                        }
                    ],
                    depth_stencil_attachment={
                        "view": att["depth"].create_view(),
                        "depth_clear_value": 1.0,
                        "depth_load_op": "clear",
                        "depth_store_op": "store",
                    },
                )
                rp.set_pipeline(pipe)
                rp.set_bind_group(0, bind)
                rp.set_vertex_buffer(0, self._vbuf)
                rp.draw(self._n_verts, 1, 0, 0)
                rp.end()
                tri_ran = True
            if spheres:
                # capsules after: the capsule pass resolves q instead
                self._sphere_passes(
                    enc, fmt, width, height, q_view, clear,
                    load=tri_ran, resolve_q=not capsules,
                )
            if capsules:
                self._capsule_pass(
                    enc, fmt, width, height, q_view, clear,
                    load=tri_ran or spheres, resolve_q=True,
                )
            return
        # translucent geometry present: the cover pass (opaque triangles,
        # q stored but resolved only after the analytic passes blend into it)
        pipe, bind = self._pipe("cover", fmt)
        rp = enc.begin_render_pass(
            color_attachments=[
                {
                    "view": att["msaa"].create_view(),
                    **({} if spheres or capsules else {"resolve_target": q_view}),
                    "clear_value": clear,
                    "load_op": "clear",
                    "store_op": "store" if spheres or capsules else "discard",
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
        if self._n_opaque:  # an all-sphere scene has no triangle indices
            rp.set_vertex_buffer(0, self._vbuf)
            rp.set_index_buffer(self._ibuf, "uint32")
            rp.draw_indexed(self._n_opaque, 1, 0, 0, 0)
        rp.end()
        if spheres:
            self._sphere_passes(
                enc, fmt, width, height, None, clear,
                load=True, resolve_q=False, cover=True,
            )
        if capsules:
            self._capsule_pass(
                enc, fmt, width, height, None, clear,
                load=True, resolve_q=False, cover=True,
            )
        if spheres or capsules:
            rp = enc.begin_render_pass(  # resolve q after the analytic blend
                color_attachments=[
                    {
                        "view": att["msaa"].create_view(),
                        "load_op": "load",
                        "store_op": "discard",
                        "resolve_target": q_view,
                    }
                ]
            )
            rp.end()
        pipe, bind = self._pipe("trans", fmt)
        rp = enc.begin_render_pass(
            color_attachments=[
                {
                    "view": att["accum_msaa"].create_view(),
                    "resolve_target": att["accum_res"].create_view(),
                    "clear_value": (0.0, 0.0, 0.0, 0.0),
                    "load_op": "clear",
                    "store_op": "store",  # the ghost pass still loads it
                },
                {  # translucent-only transmittance, cleared 1
                    "view": att["rtl_msaa"].create_view(),
                    "resolve_target": att["rtl_res"].create_view(),
                    "clear_value": (1.0, 1.0, 1.0, 1.0),
                    "load_op": "clear",
                    "store_op": "store",
                },
                {  # the pass-1 coverage revealage, carried on
                    "view": att["rcov_msaa"].create_view(),
                    "resolve_target": att["rcov_res"].create_view(),
                    "load_op": "load",
                    "store_op": "store",
                },
            ],
            depth_stencil_attachment={  # test against opaque depth, no write
                "view": att["depth"].create_view(),
                "depth_clear_value": 1.0,
                "depth_load_op": "load",
                "depth_store_op": "store",  # the ghost pass may still load it
            },
        )
        rp.set_pipeline(pipe)
        rp.set_bind_group(0, bind)
        if self._n_verts > self._n_opaque:  # translucent triangles present
            rp.set_vertex_buffer(0, self._vbuf)
            rp.set_index_buffer(self._ibuf, "uint32")
            rp.draw_indexed(
                self._n_verts - self._n_opaque, 1, self._n_opaque, 0, 0
            )
        rp.end()
        if spheres and self._n_sprites > self._n_s_opaque // 6:
            pipe, bind = self._pipe("strans", fmt)  # the ghost spheres
            rp = enc.begin_render_pass(
                color_attachments=[
                    {
                        "view": att["accum_msaa"].create_view(),
                        "resolve_target": att["accum_res"].create_view(),
                        "load_op": "load",
                        "store_op": "discard",
                    },
                    {
                        "view": att["rtl_msaa"].create_view(),
                        "resolve_target": att["rtl_res"].create_view(),
                        "load_op": "load",
                        "store_op": "discard",
                    },
                    {
                        "view": att["rcov_msaa"].create_view(),
                        "resolve_target": att["rcov_res"].create_view(),
                        "load_op": "load",
                        "store_op": "discard",
                    },
                ],
                depth_stencil_attachment={
                    "view": att["depth"].create_view(),
                    "depth_clear_value": 1.0,
                    "depth_load_op": "load",
                    "depth_store_op": "discard",
                },
            )
            rp.set_pipeline(pipe)
            rp.set_bind_group(0, bind)
            rp.set_vertex_buffer(0, self._spritbuf)
            rp.draw(6, self._n_sprites - self._n_s_opaque // 6, 0,
                    self._n_s_opaque // 6)  # the ghosts, by first_instance
            rp.end()

    def _capsule_pass(
        self, enc, fmt, width, height, q_view, clear,
        load, resolve_q, cover=False,
    ):
        """The capsules' one pass, on _sphere_passes' own attachment
        plumbing: the exact hit, its depth, the coverage scratch (the a2c
        mask source), the color (alpha := 1: the union) and, on the trans
        path, the revealage zeroed raw.  LOAD: an earlier pass already
        wrote the depth and color attachments."""
        att = self._att[(width, height, fmt)]
        pipe, bind = self._pipe("capsule_cover" if cover else "capsule", fmt)
        cap_att = [
            {  # attachment 0 must be float/unorm for alpha-to-coverage:
               # the a2c mask source, scratch, never read back
                "view": att["cov_sph"].create_view(),
                "clear_value": (0.0, 0.0, 0.0, 0.0),
                "load_op": "clear",
                "store_op": "discard",
            },
        ]
        if cover:  # the revealage is zeroed where the capsule covered
            cap_att.append(
                {
                    "view": att["rcov_msaa"].create_view(),
                    "load_op": "load",
                    "store_op": "store",
                }
            )
        color = {  # the real target: rgb replaced, alpha OR'd in as 1
            "view": att["msaa"].create_view(),
            "clear_value": clear,
            "load_op": "load" if load else "clear",
            "store_op": "store",  # the later q resolve still reads the tile
        }
        if resolve_q:
            color["resolve_target"] = q_view
        cap_att.append(color)
        rp = enc.begin_render_pass(
            color_attachments=cap_att,
            depth_stencil_attachment={
                "view": att["depth"].create_view(),
                "depth_clear_value": 1.0,
                "depth_load_op": "load" if load else "clear",
                "depth_store_op": "store",  # the translucent passes load it
            },
        )
        rp.set_pipeline(pipe)
        rp.set_bind_group(0, bind)
        rp.set_vertex_buffer(0, self._capbuf)
        rp.draw(6, self._n_capsules, 0, 0)
        rp.end()

    def _sphere_passes(
        self, enc, fmt, width, height, q_view, clear,
        load, resolve_q, cover=False,
    ):
        """The spheres' two passes.  Pass 1 (cover): every fragment solves
        its exact orthographic hit once and writes its per-sample depth,
        the coverage target, a 1 into the color target's alpha (the exact
        per-sample UNION with the triangles' coverage: both are plain 0/1,
        so the masked replace ORs in), the coverage revealage (trans
        scenes) and its body id into a multisampled u32 target -- no shaded
        color, no physics.  Pass 2 (shade): the sprites redrawn from the
        REVERSED buffer, depth-tested less-equal without write; a fragment
        runs the pair physics at its exact hit point only when its body
        owns a sample of the pixel (the ids from pass 1), then blends its
        Tachyon color by the E30 alpha-to-coverage mask -- an MSAA
        triangle's exact semantics, unchanged (see raster.wgsl).  LOAD: an
        earlier pass already wrote the depth and color attachments (the
        triangles', or the trans path's cover pass clearing them), so the
        cover pass loads them where it must and the shade pass always loads
        the union alpha the cover pass stored."""
        att = self._att[(width, height, fmt)]
        n_op = self._n_s_opaque // 6
        pipe, bind = self._pipe("scover_cover" if cover else "scover", fmt)
        cover_att = [
            {  # the per-sample sphere coverage: attachment 0 must be
               # float/unorm for alpha-to-coverage; scratch, never read back
                "view": att["cov_sph"].create_view(),
                "clear_value": (0.0, 0.0, 0.0, 0.0),
                "load_op": "clear",
                "store_op": "discard",
            },
            {  # the per-sample winner ids (body id + 1; 0 = none)
                "view": att["gid"].create_view(),
                "clear_value": (0, 0, 0, 0),
                "load_op": "clear",
                "store_op": "store",  # pass 2 reads them via textureLoad
            },
        ]
        if cover:  # the revealage is zeroed where the sphere covered a sample
            cover_att.append(
                {
                    "view": att["rcov_msaa"].create_view(),
                    "load_op": "load",
                    "store_op": "store",
                }
            )
        # the union alpha rides the color target the shade pass blends over
        cover_att.append(
            {
                "view": att["msaa"].create_view(),
                "clear_value": clear,
                "load_op": "load" if load else "clear",
                "store_op": "store",
            }
        )
        rp = enc.begin_render_pass(
            color_attachments=cover_att,
            depth_stencil_attachment={
                "view": att["depth"].create_view(),
                "depth_clear_value": 1.0,
                "depth_load_op": "load" if load else "clear",
                "depth_store_op": "store",  # the shade pass tests against it
            },
        )
        rp.set_pipeline(pipe)
        rp.set_bind_group(0, bind)
        rp.set_vertex_buffer(0, self._spritbuf)
        rp.draw(6, n_op, 0, 0)  # the opaque spheres, forward order
        rp.end()
        pipe, bind = self._pipe("sshade", fmt)
        color = {
            "view": att["msaa"].create_view(),
            # always loaded: the cover pass stored the union alpha here
            "load_op": "load",
            # resolving here (the opaque path) or storing for the later
            # resolve pass (the translucent path) -- never discard the
            # tile the q resolve still needs
            "store_op": "discard" if resolve_q else "store",
        }
        if resolve_q:
            color["resolve_target"] = q_view
        rp = enc.begin_render_pass(
            color_attachments=[color],
            depth_stencil_attachment={  # loaded, tested, never written
                "view": att["depth"].create_view(),
                "depth_clear_value": 1.0,
                "depth_load_op": "load",
                "depth_store_op": "store",  # the translucent passes load it
            },
        )
        rp.set_pipeline(pipe)
        rp.set_bind_group(0, self._shade_bind(fmt, width, height))
        rp.set_vertex_buffer(0, self._spritbuf_rev)  # reversed: ties keep
        rp.draw(6, n_op, 0, 0)                       # the first-drawn winner
        rp.end()

    def _uniforms(self, view, vfov, width, height, light, clear, edges, edge_width):
        """The Uniforms struct (raster.wgsl) as flat float32."""
        view = np.asarray(view, np.float64)
        zs = self._p @ view[2, :3] + view[2, 3] if len(self._p) else np.zeros(0)
        far = -float(zs.min(initial=0.0)) + self._r_pad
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
        d_near = (
            max(0.0, -float(zs.max()) - self._r_pad) if len(zs) else 0.0
        )
        extent = max(far - d_near, 1e-30)
        # the outline is HALF edge_width per facet (each facet inks its own
        # half of every shared edge line), centered on the edge lines: an
        # edge_width-wide line in SCENE units, half of it at the silhouettes
        u = np.zeros(52, np.float32)
        u[:16] = (proj @ view).astype(np.float32).T.ravel()  # column-major
        u[16:20], u[20] = [*np.asarray(light, np.float64), self._light_scale], self._sky
        u[26] = 0.5 * edge_width if edges else -1.0  # view.z; <= 0: outlines off
        u[28:32] = [
            float(self._E),  # geom.x: the edge table's per-facet stride
            float(MSAA),     # geom.y: the sample count (the shade pass's id loop)
            (far + 2.0 * pad) / extent,
            (-pad - d_near) / extent,
        ]
        u[32:36] = [*clear[:3], 1.0 if clear[3] >= 1.0 else 0.0]
        # the ortho camera for the sphere passes: the eye is the image
        # window's center (look_at's frame), the basis rows the view's
        eye = -view[:3, :3].T @ view[:3, 3]
        u[36:40] = [*eye, vfov]
        u[40:44] = [*view[0, :3], width / height]
        u[44:48] = [*view[1, :3], width]
        u[48:52] = [*(-view[2, :3]), height]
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
                    usage=ra,  # attachment only: no shader ever binds it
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

        # q resolves the DRAW's format (a WebGPU resolve must match its
        # msaa source): rgba8unorm offscreen, but bgra8unorm on a canvas
        # surface.  fs_full's textureLoad decodes either, and render_rgba
        # -- the only reader that takes the bytes -- always passes
        # rgba8unorm, so nothing downstream sees a channel swap.
        bundle["q_res"] = tex(format, 1, ex)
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
    geometry behind it.  q.alpha is the opaque layer's coverage straight
    from the resolve -- the triangles' and the opaque spheres' per-sample
    masks OR'd in the msaa target by the cover pass, not composed from two
    independently averaged coverages -- so the q recovery divides by the
    same exact union.  Quantization is floor(255 c + 1/2), not tachyon's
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
    edges: "Facets | Sequence[Facets] | None" = None,
    edge_width: float = 0.05,
    device: wgpu.GPUDevice | None = None,
    sprites: np.ndarray | None = None,
    capsules: np.ndarray | None = None,
    pixel=None,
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
    soup's polyhedron template -- ONE Facets or a SEQUENCE in uniq order
    (the soup's global facet ids run over several; per-type scaled copies
    of one template are exactly that): passing it draws an `edge_width`
    SCENE-UNIT wide black line centered on every facet boundary of the OPAQUE bodies
    (an analytic per-fragment distance to the ORIGINAL hull polygon's edge
    lines in facet-plane coordinates, which the soup's fan triangles share;
    the pixel-area coverage is exact; color only).  A facet's own fan
    diagonals are no edge line of the table, so triangulation subdivisions
    draw no ink.  The width is resolution independent -- fresnel's
    `outline_width` semantics -- so a line covers the same slice of the
    scene at every render size.

    `capsules` is build_capsules' array (bonds, cell outlines -- e.g.
    box_capsules of the GSD box): opaque exact spherocylinders at
    a(p) = S(p) = 1 -- no AO, no shadows, no dispatch; occluded and
    occluding through the depth test alone.

    """
    clear = (*BG, 1.0) if opaque_bg else (0.0, 0.0, 0.0, 0.0)
    n_sprites = 0 if sprites is None else len(sprites)
    n_capsules = 0 if capsules is None else len(capsules)
    if not len(soup) and not n_sprites and not n_capsules:
        img = np.zeros((height, width, 4), np.uint8)  # nothing at all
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
        sprites=sprites if n_sprites else None,
        capsules=capsules if n_capsules else None,
        pixel=pixel if n_sprites else None,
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
        # resolved pixels are premultiplied by MSAA coverage: alpha is k/4,
        # the triangles' and any spheres' per-sample masks OR'd in the msaa
        # target by the cover pass (the exact union, not a composition of
        # two independently averaged coverages).  Recover straight RGB, as
        # tachyon would have written it; the clip only guards resolve
        # rounding at the quantization boundary (each covered sample's
        # color is already <= 255, so the quotient never exceeds it).
        a = img[..., 3:4].astype(np.float64) / 255.0
        img[..., :3] = np.where(
            a > 0,
            np.clip(
                np.rint(img[..., :3].astype(np.float64) / np.maximum(a, 1.0 / 255.0)),
                0,
                255,
            ),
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
