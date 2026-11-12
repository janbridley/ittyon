#!/usr/bin/env python3
"""Render a GSD trajectory frame with ittyon, through the gui.gsd reader.

The reader (`gui.gsd.read_frame`) maps one `gsd.hoomd` frame onto the
scene arrays -- pos, quat (w, x, y, z), tindex -- plus ONE TEMPLATE PER
TYPE from the frame's `particles.type_shapes` (the GSD shape spec):
`ConvexPolyhedron` -> `ittyon.extract_facets`, `Sphere` ->
`ittyon.sphere(diameter/2)`, and the spec's undefined `{}` -> a
unit-diameter sphere.  Identical shape dicts share one template object,
so the default frame -- 268.gsd, 13 824 rigid bodies of types A and B
that both spell ONE regular pentagonal prism -- uploads the geometry
once, exactly like docs/examples/pentagonal_prisms.py.

This example is the reader's whole surface:

    --pick     the NATIVE OS file-open dialog chooses the file
               (gui.pick_gsd; a cancelled dialog exits)
    --view     the interactive window (gui.view_gsd) -- with --pick, or
               when the default file is not around, the dialog again
    default    an offscreen PNG through the same Scene binding the window
               uses (gui.scene_from + gui.Scene.render): exact AO +
               shadows, OVITO's camera-locked key light, orthographic
               framing by Viewport::zoomToBox's rule

Colors come from the type palette (gui.gsd.type_colors: type i's color
depends only on i); `--alpha T=A` ghosts one type (the one-alpha
principle: display and physics share the alpha), `--edges W` inks the
facet boundaries, and the frame's own cell draws as a black capsule
outline (0.15% of the space diagonal, `scene_from(box=False)` to omit).

Usage (wx and gsd live in the `view` dependency group):
    uv sync --group view

    python docs/examples/gsd_read.py                # 268.gsd -> gsd_read.png
    python ... --pick                               # OS dialog -> PNG
    python ... --data traj.gsd --frame 3            # a specific frame
    python ... --alpha 1=0.05                       # ghost type B
    python ... --edges 0.11                         # facet ink, ~2 px
    python ... --view                               # interactive window
    python ... --view --pick                        # dialog -> window
    python ... --view --no-sidebar                  # ... plain window

The file is named gsd_read.py, not gsd.py: a plain gsd.py shadows the
`gsd` package the moment docs/examples lands on sys.path (the sibling
examples put the repo root there for the gui package).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the shared helpers
from _common import add_common_args  # noqa: E402  (wires repo root + src too)
from _common import camera as box_camera  # noqa: E402

import ittyon  # noqa: E402

from gui.gsd import pick_gsd, read_frame, scene_from, view_gsd  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "268.gsd"


def camera(frame, width, height):
    """(view, vfov): the shared orthographic framing rule (_common.camera),
    the extent grown by each body's OWN template radius -- a mixed file's
    spheres and polyhedra pad differently."""
    rb = np.array([t.r_b for t in frame.templates])[frame.tindex]
    return box_camera(frame.pos, rb, width, height)


def parse_alphas(specs, n_types, parser):
    """['1=0.05'] -> [1.0, 0.05] (one opacity per type, default opaque)."""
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


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=DATA, help="GSD trajectory")
    p.add_argument("--pick", action="store_true",
                   help="choose the file with the native OS file dialog")
    p.add_argument("--frame", type=int, default=-1,
                   help="frame index, list-style (default: the last)")
    add_common_args(p, "gsd_read.png")
    p.add_argument("--alpha", action="append", default=[], metavar="T=A",
                   help="opacity of type T in (0, 1] (repeatable), e.g. 1=0.05")
    p.add_argument("--edges", nargs="?", type=float, const=0.11, default=None,
                   metavar="W",
                   help="draw facet-boundary ink W SCENE UNITS wide (bare "
                        "--edges = 0.11, fresnel's outline_width semantics)")
    args = p.parse_args(argv)
    if args.edges is not None and args.edges <= 0.0:
        p.error(f"--edges must be > 0 scene units, got {args.edges}")
    ink = args.edges is not None

    path = args.data
    if args.pick:  # the native OS file-open dialog (cancel exits)
        path = pick_gsd()
        if path is None:
            print("cancelled")
            return 1
    elif not path.exists():  # no default file around (run from elsewhere)
        if not args.view:
            p.error(f"cannot read {path}")
        path = pick_gsd()  # --view and no file: pick one
        if path is None:
            print("cancelled")
            return 1

    g = read_frame(path, args.frame)
    print(g.summary())
    alphas = parse_alphas(args.alpha, g.n_types, p)
    if args.view:  # the interactive window: drag to orbit, scroll to zoom
        view_gsd(
            path,
            args.frame,
            alphas=alphas,
            edges=ink,
            edge_width=args.edges or 0.11,
            tiles=False if args.no_sidebar else None,
        )
        return 0

    scene = scene_from(
        g, alphas=alphas, edges=ink, edge_width=args.edges or 0.11
    )

    view, vfov = camera(g, args.width, args.height)
    if ink:  # report the world width in the frame's own pixels
        px = args.edges * args.height / (2.0 * vfov)
        print(f"facet ink {args.edges:g} scene units (~{px:.1f} px in the frame)")
    img = scene.render(view, vfov, args.width, args.height,
                       opaque_bg=args.opaque)
    ittyon.write_png(args.out, img)
    covered = (img[..., 3] > 0).mean()
    print(
        f"wrote {args.out} ({args.width}x{args.height}, "
        f"{100 * covered:.1f}% covered); alphas "
        + ", ".join(f"{t}:{a:g}" for t, a in enumerate(alphas))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
