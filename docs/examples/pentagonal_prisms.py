#!/usr/bin/env python3
"""Render the pentagonal-prism scene `268.gsd` with ittyon.

The GSD frame holds 13 824 rigid bodies of two types (A and B) whose
`particles/type_shapes` chunk defines both as the SAME shape: a regular
pentagonal prism of unit volume (circumradius 0.709907, half-height
0.417273).  ittyon shades one convex template per scene and picks the
color by type id, which is exactly this file's situation.

Type 0 (A) is rendered as #71618D (slate purple), type 1 (B) as #FF9B7D
(salmon) at opacity 0.05 -- a 95%-transparent ghost pile you see the
opaque A pile through weighted blended OIT (no sorting; the B bodies also
occlude and shadow at 0.05 strength, the one-alpha principle).  Hex bytes
are divided by 255 and fed straight into the shader: OVITO's Tachyon path
applies no gamma (README, "quantization"), so the byte in is the float the
renderer multiplies.

Camera: ORTHOGRAPHIC (the only camera ittyon has; OVITO's orthogonal
viewport type, where `Viewport.fov` is the vertical half-extent in world
units).  The field of view is set directly from the scene box's view-space
extents by Viewport::zoomToBox's orthogonal rule (fov = 0.55 x the fitted
extent, OVITO's 10% margin), so no eye distance or tan() enters the
framing; the eye merely fixes the image plane, one box-diagonal in front of
the scene.  The vantage is 35 deg past +y in azimuth / 25 deg elevation.
The light is `key_light_dir(view)` (OVITO's default headlight: latitude
+10, longitude -10 in view space), and AO + shadows are computed exactly by
`ittyon.compute`.

Usage:
    python docs/examples/pentagonal_prisms.py            # full frame -> PNG
    python ... --subset 1500 --seed 1                    # random subset
    python ... --width 1600 --height 1200 --out prisms.png
    python ... --alpha-b 0.2                             # ghost opacity
    python ... --edges                                   # facet ink, default width
    python ... --edges 0.22                              # ~4 px: bold
    python ... --box-radius 0.2                          # a bolder outline
    python ... --view                                    # interactive window
    python ... --view --no-sidebar                       # ... without the sidebar

Note: `ittyon.compute` finds its AO/shadow candidate pairs through
uniform-grid cell lists (one argsort + bincount per grid in NumPy, then a
GPU block query) and shades each coplanar facet once at its centroid,
summing every occluder's front triangles -- exact, auditable closed-form
math; the full 13 824-body frame renders in a few seconds on a GPU.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the shared helpers
from _common import (  # noqa: E402  (wires the repo root and src too)
    COLORS,
    add_common_args,
    camera,
    hex_rgb,
    render_png,
    show,
)

import ittyon  # noqa: E402

# per-type opacities, indexed by particle typeid:
# A = opaque slate purple, B = salmon at 0.05 opacity (95% transparent)
ALPHA_B = 0.05
DATA = Path(__file__).resolve().parents[2] / "268.gsd"


def load_frame(path, rng, subset=None):
    """(pos, quat, typeid, facets, box) of the last frame; `box` is the
    frame's `configuration.box` as [Lx, Ly, Lz, xy, xz, yz] (None when the
    frame carries none).  Falls back to a small jittered lattice of the
    same prism (box None) when gsd or the file is missing."""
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
            if not same:  # ittyon shades ONE template per scene
                raise ValueError("the frame mixes several body shapes")
            box = (
                None
                if frame.configuration.box is None
                else np.asarray(frame.configuration.box, np.float64).reshape(6)
            )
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
    return pos, quat, tindex, ittyon.extract_facets(verts), box


def synthetic_scene(rng, n=256):
    """A small jittered lattice of unit-volume pentagonal prisms (no box:
    the outline falls back to the scene's own extent)."""
    a = np.pi / 2 + np.arange(5) * (2 * np.pi / 5)
    r, h = 0.709907, 0.417273
    ring = r * np.stack([np.cos(a), np.sin(a)], 1)
    verts = np.vstack([np.c_[ring, np.full(5, h)], np.c_[ring, np.full(5, -h)]])
    side = int(np.ceil(n ** (1 / 3)))
    grid = np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1)
    pos = (grid.reshape(-1, 3)[:n] + rng.uniform(0, 0.15, (n, 3))) * 2.2
    quat = rng.normal(size=(n, 4))
    return pos, quat, np.arange(n) % 2, ittyon.extract_facets(verts), None


def outline_capsules(box):
    """The 12 cell edges of the frame's GSD box as black capsules (None or
    a flat box -- the synthetic fallback -- draws no outline)."""
    box = None if box is None else np.asarray(box, np.float64)
    return ittyon.box_capsules(box) if box is not None and (box[:3] > 0).all() else None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_common_args(p, "pentagonal_prisms.png")
    p.add_argument("--data", type=Path, default=DATA, help="GSD frame")
    p.add_argument(
        "--subset",
        type=int,
        default=0,
        help="render a random subset of N bodies (default: all)",
    )
    p.add_argument("--seed", type=int, default=0, help="subset RNG seed")
    p.add_argument(
        "--alpha-b",
        type=float,
        default=ALPHA_B,
        help="opacity of type-1 (B) bodies in (0, 1] (default 0.05)",
    )
    p.add_argument(
        "--edges",
        nargs="?",
        type=float,
        const=0.11,
        default=None,
        metavar="W",
        help="draw facet-boundary ink W SCENE UNITS wide (bare --edges = "
        "0.11 ~ 2 px at the default frame; fresnel's outline_width "
        "semantics, so the ink keeps the same scene fraction at any "
        "resolution); centered on each boundary, so a silhouette shows W/2",
    )
    args = p.parse_args(argv)
    if not 0.0 < args.alpha_b <= 1.0:
        p.error(f"--alpha-b must lie in (0, 1], got {args.alpha_b}")
    if args.edges is not None and args.edges < 0.0:
        p.error(f"--edges must be >= 0 scene units, got {args.edges}")
    ink = args.edges is not None and args.edges > 0.0  # 0 or None: off
    rng = np.random.default_rng(args.seed)

    scene = load_frame(args.data, rng, args.subset or None)
    if scene is None:
        pos, quat, tindex, facets, box = synthetic_scene(rng)
        src = "synthetic lattice"
    else:
        pos, quat, tindex, facets, box = scene
        src = f"{args.data.name}, last frame"
    print(
        f"{len(pos)} bodies ({src}); {facets.T} triangles each "
        f"({facets.K} hull facets), "
        f"r_b = {facets.r_b:.6g}, types "
        + ", ".join(
            f"{i}:{np.bincount(tindex, minlength=i + 1)[i]}"
            for i in sorted(set(tindex.tolist()))
        )
    )
    capsules = outline_capsules(box)  # the frame's cell, when it has one

    # colors and opacities indexed by typeid (gray fallback for unexpected
    # type ids): type 1 renders at --alpha-b, everything else opaque
    colors = [hex_rgb(COLORS.get(t, "#808080")) for t in range(int(tindex.max()) + 1)]
    alphas = [args.alpha_b if t == 1 else 1.0 for t in range(int(tindex.max()) + 1)]
    alpha_bodies = np.asarray(alphas)[tindex]

    if args.view:  # interactive: drag to orbit, scroll to zoom (OVITO)
        print(
            "interactive window: drag to orbit, scroll to zoom"
            + (
                " -- plain window, no sidebar"
                if args.no_sidebar
                else "; sidebar: Render types a size and saves a PNG (OS save"
                " dialog), Opacity slides per particle type (the display"
                " blends while you drag; exact AO + shadows return on release)"
            )
        )
        show(args, pos, quat, tindex, facets, colors, alphas=alphas, edges=ink,
             edge_width=args.edges or 0.11, capsules=capsules,
             title=str(args.data.name))
        return 0

    soup = ittyon.build_soup(pos, quat, tindex, facets, colors, alphas)

    view, vfov = camera(pos, facets.r_b, args.width, args.height)
    if ink:  # report the world width in the frame's own pixels
        px = args.edges * args.height / (2.0 * vfov)
        print(f"facet ink {args.edges:g} scene units (~{px:.1f} px in the frame)")
    light = ittyon.key_light_dir(view)  # OVITO's camera-locked headlight
    print(f"computing exact AO + shadows ({len(pos)} x {len(pos)} pairs) ...")
    occ, S = ittyon.compute(
        pos, quat, facets, light, d_cut_diam=ittyon.AO_CUTOFF_DIAM, alpha=alpha_bodies
    )

    render_png(
        args, view, vfov, light, soup, occ, S,
        edges=facets if ink else None, edge_width=args.edges or 0.11,
        capsules=capsules,
        note=f"; type-1 opacity {args.alpha_b:g}; mean occ {occ.mean():.3f}, "
             f"{100 * (S == 0).mean():.1f}% shadowed",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
