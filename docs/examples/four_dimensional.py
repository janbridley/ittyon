#!/usr/bin/env python3
"""Render a FOUR-DIMENSIONAL trajectory: turn it through w, project, shade.

The 4D format is 3D-plus-one read through the gui's GSD reader: a frame
whose `particles.charge` chunk carries data is 4D and charge IS the w
coordinate (gsd writes the zero default into every file, so a zero chunk
is not data), `angmom` is the body's second 4D orientation (spheres are
orientation-free: it rides along unused), and the cell is hypercubic with
L_w = L_x -- drawn as the projected 32-edge tesseract outline that opens
into the classic nested cubes as you turn.  4D mode draws spheres only
(the format's own contract).

Rotations of 4D space factor into TWO ordinary quaternions (gui's
DoubleVersor, drawn from hoomd-rs's hoomd-vector): p -> q_l p q_r, so the secondary
turntable is a pair you compose.  A 4D sphere projects to the
equal-radius 3D sphere, so the projection is an ordinary analytic-sphere
scene and the AO/shadows are the projected view's exact ones -- nothing
is rendered in 4D.

This example is the 4D reader's whole surface:

    default    an offscreen PNG at a chosen vantage through the same
               Scene binding the window uses (gui.scene_from(rotation=)
               + Scene4D.render): exact projected AO + shadows, the
               tesseract cell outline, zoomToBox framing -- with a compact
               stage-orientation readout composited over the top-right
               corner (the overlay interface's showcase; --no-overlay
               drops it)
    --view     the interactive window: drag orbits, the wheel zooms, and
               SHIFT-drag TURNS THE FOURTH DIMENSION (the projection
               follows at full frame rate, the per-pixel physics settles
               when you let go); the readout follows the live turn, and
               the Overlays tile shows/hides and resizes it
    --xw 45    start a 45-degree turn through w in the (x, w) plane
               (--yw/--zw too: the stateless way to pick a hyperplane;
               the window's turntable then works incrementally)

Usage (wx and gsd live in the `view` dependency group):
    uv sync --group view

    python docs/examples/four_dimensional.py                # the repo's file
    python ... --pick                                      # OS dialog
    python ... --data traj.gsd --frame 3                    # a specific frame
    python ... --xw 45 --yw 10                             # a starting vantage
    python ... --alpha 0=0.05                              # ghost a type
    python ... --no-box                                    # no cell outline
    python ... --no-overlay                                # no orientation readout
    python ... --three-d                                   # force the 3D read
    python ... --view                                      # SHIFT-drag through w
    python ... --view --pick                               # dialog -> window
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the shared helpers
from _common import add_common_args, camera as box_camera  # noqa: E402  (wires the repo root too)

import ittyon  # noqa: E402
from gui import (  # noqa: E402
    DoubleVersor,
    matplotlib_overlay,
    overlay_records,
    pick_gsd,
    read_frame,
    scene_from,
    view_gsd,
)

DATA = Path(__file__).resolve().parents[2] / "four-dimensional-hypercubes.gsd"
PLANES = {"xw": (1.0, 0.0, 0.0), "yw": (0.0, 1.0, 0.0), "zw": (0.0, 0.0, 1.0)}
READOUT_BOX = (0.62, 0.90, 0.37, 0.09)  # the top-right corner readout


def stage_orientation(rotation, box=READOUT_BOX):
    """Show the dropped-w direction and the current double versor."""

    def draw(fig, ov):
        from matplotlib.patches import Rectangle

        turn = ov.rotation if ov.rotation is not None else rotation
        drop = turn.inverted().rotate((1.0, 0.0, 0.0, 0.0))
        direction = "(w,x,y,z) = " + " ".join(f"{c:+.3f}" for c in drop)
        versor = (f"q_l {' '.join(f'{c:+.2f}' for c in turn.q_l)}  "
                  f"q_r {' '.join(f'{c:+.2f}' for c in turn.q_r)}")
        width, height = fig.get_size_inches()
        fig.patch.set_alpha(0)
        fig.patches.append(Rectangle(
            (0.01, 0.12), 0.98, 0.76, transform=fig.transFigure,
            color=(1, 1, 1, 0.6), linewidth=0,
        ))
        for text, y, scale, color in (
            (direction, 0.67, 0.30, "black"), (versor, 0.33, 0.24, "0.35")
        ):
            size = min(scale * height, 0.94 * width / (0.63 * len(text)))
            fig.text(0.03, y, text, fontsize=72 * size, va="center",
                     family="monospace", color=color)

    return matplotlib_overlay(
        draw, box=box, dpi=260, name="stage orientation", follow_view=True,
    )


def starting_rotation(args):
    """The --xw/--yw/--zw degrees as ONE DoubleVersor: the three coordinate
    w-plane angles, xw applied first -- the stateless way to pin a
    starting hyperplane.  The interactive turntable then composes
    screen-anchored increments onto whatever the scene starts at."""
    versor = DoubleVersor.identity()
    for name in ("xw", "yw", "zw"):
        degrees = getattr(args, name)
        if degrees:
            versor = DoubleVersor.simple(
                PLANES[name], math.radians(degrees)
            ).combine(versor)
    return versor


def parse_alphas(specs, n_types, parser):
    """['0=0.05'] -> [0.05, 1.0] (one opacity per type, default opaque)."""
    alphas = [1.0] * n_types
    for spec in specs:
        try:
            t, _, a = spec.partition("=")
            t, a = int(t), float(a)
        except ValueError:
            parser.error(f"--alpha needs TYPEID=OPACITY, got {spec!r}")
        if not 0 < a <= 1.0:
            parser.error(f"--alpha opacity must lie in (0, 1], got {a:g}")
        if not 0 <= t < n_types:
            parser.error(f"--alpha type {t} outside 0..{n_types - 1}")
        alphas[t] = a
    return alphas


def camera(frame, scene, width, height):
    """(view, vfov): the shared orthographic framing rule over the CURRENT
    projection, each body padded by its own template radius (the window
    frames the rotation-invariant 4D ball instead, so a turn never
    re-frames; a still can frame exactly what it shows)."""
    rb = np.array([t.r_b for t in frame.templates], np.float64)[frame.tindex]
    return box_camera(scene.pos, rb, width, height)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=DATA, help="GSD trajectory")
    p.add_argument("--pick", action="store_true",
                   help="choose the file with the native OS file dialog")
    p.add_argument("--frame", type=int, default=-1,
                   help="frame index, list-style (default: the last)")
    four_d = p.add_mutually_exclusive_group()
    four_d.add_argument("--four-d", dest="four_d", action="store_true",
                        help="force the 4D read (charge = w)")
    four_d.add_argument("--three-d", dest="four_d", action="store_false",
                        help="force the 3D read (charge unused)")
    p.set_defaults(four_d=None)  # infer: a charge chunk that carries data
    for name in PLANES:
        p.add_argument(f"--{name}", type=float, default=0.0, metavar="DEG",
                       help=f"turn {name.upper()[0]} through w by DEG degrees "
                            f"before the first projection (default 0)")
    add_common_args(p, "four_dimensional.png")
    p.add_argument("--alpha", action="append", default=[], metavar="T=A",
                   help="opacity of type T in (0, 1] (repeatable) -- dense "
                        "projections ghost well, e.g. 0=0.05")
    p.add_argument("--no-box", dest="box", action="store_false",
                   help="omit the projected tesseract cell outline")
    p.add_argument("--no-overlay", dest="overlay", action="store_false",
                   help="omit the stage-orientation readout (on by default)")
    args = p.parse_args(argv)
    turned = any(getattr(args, n) for n in PLANES)

    path = args.data
    if args.pick:
        path = pick_gsd()
        if path is None:
            print("cancelled")
            return 1
    elif not path.exists():
        if not args.view:
            p.error(f"cannot read {path}")
        path = pick_gsd()
        if path is None:
            print("cancelled")
            return 1

    try:
        g = read_frame(path, args.frame, four_d=args.four_d)
    except (ValueError, IndexError) as e:  # an empty frame, a bad shape, a
        p.error(str(e))  # forced --four-d on a non-sphere file, ...
    print(g.summary())
    if not g.is4d:
        if turned:
            p.error("--xw/--yw/--zw need a 4D frame (this one read 3D; try "
                    "--four-d if its charge chunk really is w)")
        print("read 3D: no charge data (try --four-d to force w = charge)")
        if args.view:  # a window was asked for: the plain 3D one, no turn
            print("opening the plain 3D window (nothing to turn through w)")
            view_gsd(path, args.frame, four_d=args.four_d,
                     tiles=False if args.no_sidebar else None)
        return 0
    alphas = parse_alphas(args.alpha, g.n_types, p)
    rotation = starting_rotation(args)

    if args.view:  # the interactive window: SHIFT-drag turns through w
        view_gsd(
            path,
            args.frame,
            alphas=alphas,
            box=args.box,
            rotation=rotation,
            four_d=args.four_d,
            overlays=[stage_orientation(rotation)] if args.overlay else None,
            tiles=False if args.no_sidebar else None,
        )
        return 0

    scene = scene_from(
        g, alphas=alphas, box=args.box, rotation=rotation
    )
    view, vfov = camera(g, scene, args.width, args.height)
    the_readout = [stage_orientation(rotation)] if args.overlay else None
    img = scene.render(view, vfov, args.width, args.height,
                       opaque_bg=args.opaque,
                       overlays=overlay_records(the_readout, args.width,
                                                args.height))
    ittyon.write_png(args.out, img)
    covered = (img[..., 3] > 0).mean()
    drop = rotation.inverted().rotate((1.0, 0.0, 0.0, 0.0))
    print(
        f"wrote {args.out} ({args.width}x{args.height}, "
        f"{100 * covered:.1f}% covered); the dropped w direction "
        f"(w, x, y, z) = ({', '.join(f'{c:+.3f}' for c in drop)}); "
        "SHIFT-drag turns it live with --view"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
