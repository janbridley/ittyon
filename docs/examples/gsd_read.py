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

try:  # installed package (uv run) ...
    import ittyon
except ImportError:  # ... or an editable checkout next to docs/
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the gui/ package

from gui import AZ0, EL0  # noqa: E402  (gui needs wx: uv sync --group view)
from gui.gsd import pick_gsd, read_frame, scene_from, view_gsd  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "268.gsd"


def camera(frame, width, height):
    """(view, vfov): OVITO's ORTHOGRAPHIC view, framed by zoomToBox's
    orthogonal rule (docs/examples/pentagonal_prisms.py's camera, the
    extent grown by each body's OWN template radius -- a mixed file's
    spheres and polyhedra pad differently)."""
    rb = np.array([t.r_b for t in frame.templates])[frame.tindex]
    lo = (frame.pos - rb[:, None]).min(0)
    hi = (frame.pos + rb[:, None]).max(0)
    center = 0.5 * (lo + hi)
    diag = float(np.linalg.norm(hi - lo))
    el, az = EL0, AZ0
    eye = center + max(2.0 * diag, 4.0 * float(rb.max())) * np.array(
        [
            np.cos(el) * np.sin(az),
            np.cos(el) * np.cos(az),
            np.sin(el),
        ]
    )
    view = ittyon.look_at(eye, center, (0.0, 0.0, 1.0))
    corners = np.array(
        [
            [x, y, z]
            for x in (lo[0], hi[0])
            for y in (lo[1], hi[1])
            for z in (lo[2], hi[2])
        ]
    )
    view_corners = corners @ view[:3, :3].T + view[:3, 3]
    vfov = ittyon.fit_vfov(
        float(np.ptp(view_corners[:, 0])),
        float(np.ptp(view_corners[:, 1])),
        height / width,  # OVITO's aspectRatio (height over width)
    )
    return view, vfov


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
    p.add_argument("--out", type=Path, default=Path("gsd_read.png"))
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=960)
    p.add_argument("--opaque", action="store_true", help="white background")
    p.add_argument("--alpha", action="append", default=[], metavar="T=A",
                   help="opacity of type T in (0, 1] (repeatable), e.g. 1=0.05")
    p.add_argument("--edges", nargs="?", type=float, const=0.11, default=None,
                   metavar="W",
                   help="draw facet-boundary ink W SCENE UNITS wide (bare "
                        "--edges = 0.11, fresnel's outline_width semantics)")
    p.add_argument("--view", action="store_true",
                   help="open the interactive window instead")
    p.add_argument("--no-sidebar", action="store_true",
                   help="with --view: the plain view-only window, no sidebar")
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
