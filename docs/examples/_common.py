"""Shared example scaffolding: the import bootstrap, the shared vantage
and palette, the orthographic framing rule, and the common CLI flags and
render tail.  Each example keeps its own lattice or scene builder, its
own setup prints and its narrative docstring; this module carries only
what every one of them repeats.

Examples put their own directory on sys.path, then
`from _common import ...` -- importing this module also wires the repo
root (the gui package) and, when ittyon is not installed, `src/`."""

import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))  # the gui package
try:  # installed package (uv run) ...
    import ittyon
except ImportError:  # ... or an editable checkout next to docs/
    sys.path.insert(0, str(_ROOT / "src"))
    import ittyon

# the shared vantage: OVITO's default (35 deg past +y, 25 deg up)
AZIMUTH, ELEVATION = np.radians(90 + 35.0), np.radians(25.0)
VIEW_DIR = np.array(
    [
        np.cos(ELEVATION) * np.sin(AZIMUTH),
        np.cos(ELEVATION) * np.cos(AZIMUTH),
        np.sin(ELEVATION),
    ]
)
# the two-type palette the examples share
COLORS = {0: "#71618D", 1: "#FF9B7D"}


def hex_rgb(code):
    """'#71618D' -> (r, g, b) floats in [0, 1] (bytes / 255, no gamma)."""
    code = code.lstrip("#")
    return tuple(int(code[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def camera(pos, radius, width, height):
    """(view, vfov): the orthographic frame of the scene box, the centers
    grown by the PER-BODY radius bound `radius` (a scalar for one
    congruent template, one entry per body for a mixed scene -- each
    body padded by its own extent).  The vertical field of view comes
    from the box's VIEW-space extents (so an oblique vantage fits
    correctly, fit_vfov's 0.55 margin), and the eye only fixes the image
    plane: it sits in front of the scene so the whole box draws (tachyon's
    ortho rays never look back).  Distance changes nothing else."""
    rb = np.asarray(radius, np.float64) * np.ones(len(pos))
    lo, hi = (pos - rb[:, None]).min(0), (pos + rb[:, None]).max(0)
    center = 0.5 * (lo + hi)
    diag = float(np.linalg.norm(hi - lo))
    eye = center + max(2.0 * diag, 4.0 * float(rb.max())) * VIEW_DIR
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


def add_common_args(p, out):
    """The flags every PNG-or-window example takes: the output path, the
    frame size, the background, and the interactive-window switch."""
    p.add_argument("--out", type=Path, default=Path(out))
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=960)
    p.add_argument("--opaque", action="store_true", help="white background")
    p.add_argument("--view", action="store_true",
                   help="open the interactive window instead")
    p.add_argument("--no-sidebar", action="store_true",
                   help="with --view: the plain view-only window")


def show(args, pos, quat, tindex, templates, colors, alphas=None, *,
         edges=None, edge_width=None, capsules=None, title=None):
    """The interactive tail: gui.view at the example's framing (the plain
    view-only window under --no-sidebar).  `edges`/`edge_width` ride along
    only when the ink is on: gui.view defaults the width itself, and a
    None edge_width is no width at all."""
    from gui import view

    kw = {"capsules": capsules, "title": title,
          "tiles": False if args.no_sidebar else None}
    if edges is not None:
        kw["edges"] = edges
        kw["edge_width"] = edge_width
    view(pos, quat, tindex, templates, colors, alphas=alphas, **kw)


def render_png(args, view, vfov, light, soup, occ, S, note="", **kw):
    """The offscreen tail every example shares: render_rgba at the full
    AO shading, write the PNG, print the shared half of the summary (`kw`
    rides along: sprites, pixel, capsules, edges, edge_width).  Returns
    (img, seconds) for the example's own extra summary."""
    t0 = time.perf_counter()
    img = ittyon.render_rgba(
        soup, occ, S, args.width, args.height, view, vfov, light,
        light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY,
        opaque_bg=args.opaque, **kw,
    )
    secs = time.perf_counter() - t0
    ittyon.write_png(args.out, img)
    covered = (img[..., 3] > 0).mean()
    print(f"wrote {args.out} ({args.width}x{args.height}, "
          f"{100 * covered:.1f}% covered, {secs:.2f} s){note}")
    return img, secs
