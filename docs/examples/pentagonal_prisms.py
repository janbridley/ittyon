#!/usr/bin/env python3
"""Render the pentagonal-prism scene `268.gsd` with ovmini.

The GSD frame holds 13 824 rigid bodies of two types (A and B) whose
`particles/type_shapes` chunk defines both as the SAME shape: a regular
pentagonal prism of unit volume (circumradius 0.709907, half-height
0.417273).  ovmini shades one convex template per scene and picks the
color by type id, which is exactly this file's situation.

Type 0 (A) is rendered as #71618D (slate purple), type 1 (B) as #FF9B7D
(salmon).  Hex bytes are divided by 255 and fed straight into the shader:
OVITO's Tachyon path applies no gamma (README, "quantization"), so the byte
in is the float the renderer multiplies.

Camera: an ORTHOGRAPHIC view (the default here; OVITO's orthogonal
viewport type, where `Viewport.fov` is the vertical half-extent in world
units).  The field of view is set directly from the scene box's view-space
extents by Viewport::zoomToBox's orthogonal rule (fov = 0.55 x the fitted
extent, OVITO's 10% margin), so no eye distance or tan() enters the
framing -- the distance only picks the depth range.  The vantage is 35 deg
past +y in azimuth / 25 deg elevation.  The light is `key_light_dir`
(OVITO's default headlight: latitude +10, longitude -10 in view space),
and AO + shadows are computed exactly by `om.compute`.
(`om.perspective_vfov` remains available for OVITO-style perspective
renders.)

Usage:
    python docs/examples/pentagonal_prisms.py            # full frame -> PNG
    python ... --subset 1500 --seed 1                    # random subset
    python ... --width 1600 --height 1200 --out prisms.png

Note: `om.compute` scans every (body, facet) pair against every body,
O(N^2 * K) work -- auditable and exact; the full 13 824-body frame renders
in about two seconds on a GPU.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

try:  # installed package (uv run) ...
    import ovmini as om
except ImportError:  # ... or an editable checkout next to docs/
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    import ovmini as om

# per-type colors, indexed by particle typeid: A = slate purple, B = salmon
COLORS = {0: "#71618D", 1: "#FF9B7D"}
AZIMUTH, ELEVATION = np.radians(90 + 35.0), np.radians(25.0)
VIEW_DIR = np.array(
    [
        np.cos(ELEVATION) * np.sin(AZIMUTH),
        np.cos(ELEVATION) * np.cos(AZIMUTH),
        np.sin(ELEVATION),
    ]
)
MARGIN = 0.55  # Viewport::zoomToBox ortho framing factor (10% margin)
DATA = Path(__file__).resolve().parents[2] / "268.gsd"


def hex_rgb(code):
    """'#71618D' -> (r, g, b) floats in [0, 1] (bytes / 255, no gamma)."""
    code = code.lstrip("#")
    return tuple(int(code[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def load_frame(path, rng, subset=None):
    """(pos, quat, typeid, facets) of the last frame; falls back to a small
    jittered lattice of the same prism when gsd or the file is missing."""
    try:
        import gsd.hoomd

        with gsd.hoomd.open(str(path)) as frames:
            frame = frames[-1]
            pos = np.asarray(frame.particles.position, np.float64)
            quat = np.asarray(frame.particles.orientation, np.float64)
            tindex = np.asarray(frame.particles.typeid, np.int64)
            shapes = frame.particles.type_shapes
            verts = np.asarray(shapes[0]["vertices"], np.float64)
            same = all(
                np.allclose(verts, np.asarray(s["vertices"], np.float64))
                for s in shapes[1:]
            )
            if not same:  # ovmini shades ONE template per scene
                raise ValueError("the frame mixes several body shapes")
    except (
        ImportError,
        KeyError,
        OSError,
        RuntimeError,
        ValueError,
        IndexError,
    ) as e:
        print(f"[fall back to a synthetic scene: {e}]")
        return None
    if subset and subset < len(pos):
        pick = rng.choice(len(pos), subset, replace=False)
        pos, quat, tindex = pos[pick], quat[pick], tindex[pick]
    return pos, quat, tindex, om.extract_facets(verts)


def synthetic_scene(rng, n=256):
    """A small jittered lattice of unit-volume pentagonal prisms."""
    a = np.pi / 2 + np.arange(5) * (2 * np.pi / 5)
    r, h = 0.709907, 0.417273
    ring = r * np.stack([np.cos(a), np.sin(a)], 1)
    verts = np.vstack([np.c_[ring, np.full(5, h)], np.c_[ring, np.full(5, -h)]])
    side = int(np.ceil(n ** (1 / 3)))
    grid = np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1)
    pos = (grid.reshape(-1, 3)[:n] + rng.uniform(0, 0.15, (n, 3))) * 2.2
    quat = rng.normal(size=(n, 4))
    return pos, quat, np.arange(n) % 2, om.extract_facets(verts)


def look_at(eye, target, up):
    """Right-handed view matrix, camera looking down -z (README's helper)."""
    eye = np.asarray(eye, float)
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = r, u, -f
    M[:3, 3] = -M[:3, :3] @ eye
    return M


def camera(pos, radius, width, height):
    """(eye, target, view_proj): OVITO's ORTHOGRAPHIC view, framed by
    zoomToBox's orthogonal rule.

    The box is the scene extent -- centers grown by the body radius, as a
    scene bounding box would be.  The vertical field of view comes from the
    box's VIEW-space extents (so an oblique vantage fits correctly), and the
    eye distance is irrelevant to the framing -- it only has to clear the
    near plane and keep the scene inside [near, far]."""
    lo, hi = pos.min(0) - radius, pos.max(0) + radius
    center = 0.5 * (lo + hi)
    diag = float(np.linalg.norm(hi - lo))
    dist = max(2.0 * diag, 4.0 * radius)  # any distance past the box
    eye = center + dist * VIEW_DIR
    view = look_at(eye, center, (0.0, 0.0, 1.0))
    corners = np.array(
        [
            [x, y, z]
            for x in (lo[0], hi[0])
            for y in (lo[1], hi[1])
            for z in (lo[2], hi[2])
        ]
    )
    view_corners = corners @ view[:3, :3].T + view[:3, 3]
    w = float(np.ptp(view_corners[:, 0]))
    h = float(np.ptp(view_corners[:, 1]))
    aspect = height / width  # OVITO's aspectRatio (height over width)
    if aspect > h / w:  # box wider than the frame: fit its width
        vfov = w * aspect * MARGIN
    else:  # fit its height
        vfov = h * MARGIN
    vp = om.ortho_vfov(vfov, width / height, 0.1, 2.0 * dist)
    return eye, center, vp @ view


def write_png(path, img):
    """(H, W, 4) uint8, straight alpha -> PNG (stdlib only, filter 0)."""
    import struct
    import zlib

    h, w = img.shape[:2]
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    Path(path).write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=DATA, help="GSD frame")
    p.add_argument("--out", type=Path, default=Path("pentagonal_prisms.png"))
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=960)
    p.add_argument(
        "--subset",
        type=int,
        default=0,
        help="render a random subset of N bodies (default: all)",
    )
    p.add_argument("--seed", type=int, default=0, help="subset RNG seed")
    p.add_argument("--opaque", action="store_true", help="white background (no alpha)")
    args = p.parse_args(argv)
    rng = np.random.default_rng(args.seed)

    scene = load_frame(args.data, rng, args.subset or None)
    if scene is None:
        pos, quat, tindex, facets = synthetic_scene(rng)
        src = "synthetic lattice"
    else:
        pos, quat, tindex, facets = scene
        src = f"{args.data.name}, last frame"
    print(
        f"{len(pos)} bodies ({src}); {facets.K} facets each, "
        f"r_b = {facets.r_b:.6g}, types "
        + ", ".join(
            f"{i}:{np.bincount(tindex, minlength=i + 1)[i]}"
            for i in sorted(set(tindex.tolist()))
        )
    )

    # colors indexed by typeid (gray fallback for unexpected type ids)
    colors = [hex_rgb(COLORS.get(t, "#808080")) for t in range(int(tindex.max()) + 1)]
    soup = om.build_soup(pos, quat, tindex, facets, colors)

    eye, target, view_proj = camera(pos, facets.r_b, args.width, args.height)
    light = om.key_light_dir(eye, target, (0.0, 0.0, 1.0))
    print(f"computing exact AO + shadows ({len(pos)} x {len(pos)} pairs) ...")
    occ, S = om.compute(pos, quat, facets, light, d_cut_diam=om.AO_CUTOFF_DIAM)

    img = om.render_rgba(
        soup,
        occ,
        S,
        args.width,
        args.height,
        view_proj,
        light,  # -> (H, W, 4) uint8, straight alpha
        light_scale=om.AO_LIGHT_SCALE,
        sky=om.AO_SKY,
        opaque_bg=args.opaque,
    )
    write_png(args.out, img)
    covered = (img[..., 3] > 0).mean()
    print(
        f"wrote {args.out} ({args.width}x{args.height}, "
        f"{100 * covered:.1f}% covered); "
        f"mean occ {occ.mean():.3f}, {100 * (S == 0).mean():.1f}% shadowed"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
