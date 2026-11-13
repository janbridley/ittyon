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
               tesseract cell outline, zoomToBox framing -- with a
               matplotlib annotation card composited over the corner
               (the overlay interface's showcase; --no-overlay drops it)
    --view     the interactive window: drag orbits, the wheel zooms, and
               SHIFT-drag TURNS THE FOURTH DIMENSION (the projection
               follows at full frame rate, the per-pixel physics settles
               when you let go); the card follows playback and stepping,
               and the Overlays tile shows/hides and resizes it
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
    python ... --no-overlay                                # no annotation card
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
CARD_BOX = (0.665, 0.665, 0.315, 0.315)  # the top-right corner card


def card(frame, rotation, box=CARD_BOX):
    """The annotation card: a transparent matplotlib panel in the corner
    naming the file, the frame, the per-type body counts (the reader's
    own palette) and the dropped w direction -- the OPENING vantage in a
    PNG, the LIVE turn in the window (the panel follows the view).  It
    follows the trajectory too (`follow_frames`): `make_fig` reads the
    overlay's own `.frame` and `.rotation`, so in the window the card
    re-rasterizes at every frame the player loads and every settled turn,
    and in a PNG it renders once.  Every measure is a fraction of the
    panel's own pixels, so the card is the same card at any window size."""

    def draw(fig, ov):
        from matplotlib.lines import Line2D

        from gui import type_colors

        f = ov.frame if ov.frame is not None else frame
        # the live turn while a window reports it, the opening vantage
        # while none has (a PNG render, a plain 3D window)
        turn = ov.rotation if ov.rotation is not None else rotation
        drop = turn.inverted().rotate((1.0, 0.0, 0.0, 0.0))
        counts = np.bincount(f.tindex, minlength=f.n_types)
        palette = type_colors(f.n_types)
        # font POINTS from pixel targets: pt * dpi / 72 = px, and the
        # panel's pixel size is the figure's inches times its dpi
        hpx = fig.get_figheight() * fig.dpi
        wpx = fig.get_figwidth() * fig.dpi

        def pt(px):  # a pixel target -> font points (pt * dpi / 72 = px)
            return px * 72.0 / fig.dpi

        def clip(text, size_px):  # truncate past the panel's right edge
            if len(text) * 0.63 * size_px < wpx:
                return text
            return text[: max(4, int(wpx / (0.63 * size_px)) - 1)] + "..."

        fig.patch.set_alpha(0.0)  # a transparent card over the render
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
        ax.set_facecolor((1.0, 1.0, 1.0, 0.82))
        for spine in ax.spines.values():
            spine.set_alpha(0.35)
        ax.set(xticks=[], yticks=[], xlim=(0.0, 1.0), ylim=(0.0, 1.0))
        sizes = (0.105, 0.075, 0.060, 0.068)  # of the panel's height, px
        lines = [
            (clip(f.path.name, sizes[0] * hpx), sizes[0], "bold", "normal"),
            (clip(f"{len(f.pos)} spheres -- frame {f.frame + 1}/{f.n_frames}",
                  sizes[1] * hpx), sizes[1], "normal", "normal"),
            ("dropped w (w,x,y,z)", sizes[2], "normal", "italic"),
            (clip("  ".join(f"{c:+.3f}" for c in drop), sizes[3] * hpx),
             sizes[3], "normal", "normal"),
        ]
        y = 0.94
        for text, size, weight, style in lines:
            ax.text(0.05, y, text, fontsize=pt(size * hpx), weight=weight,
                    style=style, va="top", family="monospace")
            y -= size / 0.105 * 0.20
        ax.legend(
            [Line2D([], [], color=palette[i], marker="o", linestyle="",
                    markersize=0.35 * pt(sizes[1] * hpx))
             for i in range(f.n_types) if counts[i]],
            [f"{f.type_names[i]}  {counts[i]}" for i in range(f.n_types)
             if counts[i]],
            loc="lower left", frameon=False, fontsize=pt(0.064 * hpx),
            bbox_to_anchor=(0.04, 0.02), handletextpad=0.2,
        )

    return matplotlib_overlay(
        draw, box=box, dpi=260, name="annotation",
        follow_frames=True, follow_view=True,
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
                   help="omit the annotation card (on by default)")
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
            overlays=[card(g, rotation)] if args.overlay else None,
            tiles=False if args.no_sidebar else None,
        )
        return 0

    scene = scene_from(
        g, alphas=alphas, box=args.box, rotation=rotation
    )
    view, vfov = camera(g, scene, args.width, args.height)
    the_card = [card(g, rotation)] if args.overlay else None
    img = scene.render(view, vfov, args.width, args.height,
                       opaque_bg=args.opaque,
                       overlays=overlay_records(the_card, args.width,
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
