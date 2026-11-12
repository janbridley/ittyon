#!/usr/bin/env python3
"""Render a MIXED scene: convex polyhedra and exact analytic spheres.

A B2 (CsCl) block of --repeats conventional cubic cells: cubes of
side a/2 on the corner sublattice, analytic spheres on the body
centers.  ONE template per TYPE -- `ittyon.extract_facets` builds the
cube, `ittyon.sphere` the spheres -- and `tindex` picks each body's,
which is the multi-template path `tests/test_spheres.py` checks against
the float64 mixed reference.  The two kinds never meet in one buffer: the
cubes are the soup's triangles with flat-shaded AO slots, the spheres
are sprites shaded per pixel (SPHERES.md) -- `build_soup` emits 12
triangles per cube and none per sphere, `build_sprites` the reverse,
and one `compute` call shades every cube facet while a `PixelScene`
shades every sphere fragment.  The pair kernels meet both ways: each
cube facet is occluded by polygon fans AND exact clipped caps, each
sphere pixel by exact quadratics against the cubes' planes and cap
pairs against the other spheres.

The sizes make every contact exact: cube side s = a/2, sphere radius
r = (a - s) sqrt(3)/2, so a sphere center sits a sqrt(3)/2 from its 8
cube centers -- exactly s sqrt(3)/2 + r, the cube's circumradius plus
the sphere's: a point contact on every body diagonal.  Nothing else
touches (cube-cube gap a - s along the axes, sphere-sphere gap
a(2 - sqrt 3)/2 between body centers); shrink the spheres with
--sphere-frac to open them up.

Usage:
    python docs/examples/cubes_and_spheres.py                # -> PNG
    python ... --repeats 3                                   # 91 bodies
    python ... --sphere-frac 0.7                             # loose spheres
    python ... --alpha-s 0.08                                # ghost spheres
    python ... --edges                                       # cube facet ink
    python ... --view                                        # interactive
    python ... --view --no-sidebar                           # ... no tiles
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

try:  # installed package (uv run) ...
    import ittyon
except ImportError:  # ... or an editable checkout next to docs/
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    import ittyon
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the gui/ package

# per-type colors, indexed by tindex: 0 = cubes (slate purple),
# 1 = spheres (salmon) -- the other examples' palette
COLORS = {0: "#71618D", 1: "#FF9B7D"}
ALPHA_S = 1.0  # spheres opaque by default (--alpha-s to ghost them)
AZIMUTH, ELEVATION = np.radians(90 + 35.0), np.radians(25.0)
VIEW_DIR = np.array(
    [
        np.cos(ELEVATION) * np.sin(AZIMUTH),
        np.cos(ELEVATION) * np.cos(AZIMUTH),
        np.sin(ELEVATION),
    ]
)


def hex_rgb(code):
    """'#71618D' -> (r, g, b) floats in [0, 1] (bytes / 255, no gamma)."""
    code = code.lstrip("#")
    return tuple(int(code[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def b2_crystal(repeats, a=1.0, sphere_frac=1.0):
    """(pos, tindex, cube_side, r_sphere) of an n x n x n B2 (CsCl) block:
    cubes at the n^3 corner sites (n + 1 per axis), spheres at the body
    centers, touching at sphere_frac = 1 (cube side a/2, sphere radius
    (a - s) sqrt(3)/2: every body-diagonal pair meets exactly)."""
    s = a / 2.0
    r = sphere_frac * (a - s) * np.sqrt(3.0) / 2.0
    corners = (
        np.stack(np.meshgrid(*[np.arange(repeats + 1)] * 3, indexing="ij"), -1)
        .reshape(-1, 3)
        * a
    )
    centers = (
        np.stack(np.meshgrid(*[np.arange(repeats)] * 3, indexing="ij"), -1)
        .reshape(-1, 3)
        * a
        + a / 2.0
    )
    pos = np.vstack([corners, centers])
    tindex = np.r_[np.zeros(len(corners), np.int64), np.ones(len(centers), np.int64)]
    return pos, tindex, s, r


def camera(pos, r_body, width, height):
    """(view, vfov): the orthographic frame of the scene box (the example
    pentagonal_prisms.py documents the rule).  r_body is the PER-BODY
    bound -- cube circumradius or sphere radius, whichever the body is --
    so a mixed scene's box hugs every body's own extent."""
    lo, hi = (pos - r_body[:, None]).min(0), (pos + r_body[:, None]).max(0)
    center = 0.5 * (lo + hi)
    diag = float(np.linalg.norm(hi - lo))
    eye = center + max(2.0 * diag, 4.0 * float(r_body.max())) * VIEW_DIR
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
        height / width,
    )
    return view, vfov


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repeats", type=int, default=5,
                   help="conventional cells per axis (default 5 -> 341 bodies)")
    p.add_argument("--a", type=float, default=1.0, help="lattice constant")
    p.add_argument("--out", type=Path, default=Path("cubes_and_spheres.png"))
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=960)
    p.add_argument("--sphere-frac", type=float, default=1.0,
                   help="sphere radius as a fraction of the touching radius"
                        " in (0, 1] (default 1: every contact exact)")
    p.add_argument("--alpha-s", type=float, default=ALPHA_S,
                   help="opacity of the spheres in (0, 1]")
    p.add_argument("--edges", nargs="?", type=float, const=0.06, default=None,
                   metavar="W",
                   help="draw the cubes' facet ink W SCENE UNITS wide "
                        "(bare --edges = 0.06 ~ 2 px at the default frame)")
    p.add_argument("--opaque", action="store_true", help="white background")
    p.add_argument("--view", action="store_true",
                   help="open the interactive window instead")
    p.add_argument("--no-sidebar", action="store_true",
                   help="with --view: the plain view-only window")
    args = p.parse_args(argv)
    if not 0.0 < args.sphere_frac <= 1.0:
        p.error(f"--sphere-frac must lie in (0, 1], got {args.sphere_frac}")
    if not 0.0 < args.alpha_s <= 1.0:
        p.error(f"--alpha-s must lie in (0, 1], got {args.alpha_s}")
    if args.edges is not None and args.edges < 0.0:
        p.error(f"--edges must be >= 0 scene units, got {args.edges}")
    ink = args.edges is not None and args.edges > 0.0  # 0 or None: off

    pos, tindex, s, r = b2_crystal(args.repeats, args.a, args.sphere_frac)
    h = 0.5 * s  # the cube's half side
    cube = ittyon.extract_facets(
        np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)])
    )
    sphere = ittyon.sphere(r)
    templates = [cube, sphere]  # one template per type, tindex picks
    # both kinds keep identity orientations: the cubes' contacts sit on
    # the body diagonals, and a sphere's orientation is meaningless
    quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (len(pos), 1))
    colors = [hex_rgb(COLORS[0]), hex_rgb(COLORS[1])]
    alphas = [1.0, args.alpha_s]
    n_cube = int((tindex == 0).sum())
    contact = (
        "every sphere-cube contact exact"
        if args.sphere_frac == 1.0
        else f"spheres at {args.sphere_frac:g} x the touching radius"
    )
    print(
        f"{len(pos)} bodies ({args.repeats}^3 B2 cells, a = {args.a:g}): "
        f"{n_cube} cubes (side {s:g}, {cube.T} triangles each) + "
        f"{len(pos) - n_cube} analytic spheres (r = {r:.6g}), {contact}"
    )

    r_body = np.where(tindex == 0, cube.r_b, r)  # each body's own bound
    lo, hi = (pos - r_body[:, None]).min(0), (pos + r_body[:, None]).max(0)
    # the block's own bounding box as the outline (there is no GSD box
    # here): an untilted cell about the per-body extent
    capsules = ittyon.box_capsules(
        np.r_[hi - lo, 0.0, 0.0, 0.0], center=0.5 * (lo + hi)
    )

    if args.view:  # interactive: drag to orbit, scroll to zoom
        from gui import view

        view(pos, quat, tindex, templates, colors, alphas=alphas,
             edges=ink, edge_width=args.edges or 0.06,
             capsules=capsules,
             title="cubes + spheres -- mixed templates",
             tiles=False if args.no_sidebar else None)
        return 0

    view, vfov = camera(pos, r_body, args.width, args.height)
    light = ittyon.key_light_dir(view)
    t0 = time.perf_counter()
    sprites = ittyon.build_sprites(pos, tindex, templates, colors, alphas)
    soup = ittyon.build_soup(pos, quat, tindex, templates, colors, alphas)
    pixel = ittyon.PixelScene(
        pos, quat, templates, tindex, np.asarray(alphas)[tindex], light
    )
    occ, S = ittyon.compute(
        pos, quat, templates, light, alpha=np.asarray(alphas)[tindex], tindex=tindex
    )
    print(
        f"mixed dispatch: {len(soup)} soup vertices (cubes only), "
        f"{len(occ)} facet slots (cubes only), {len(sprites)} sphere "
        f"sprites (never meshed); AO + shadows {time.perf_counter() - t0:.2f} s"
    )

    t0 = time.perf_counter()
    img = ittyon.render_rgba(
        soup,
        occ,
        S,
        args.width,
        args.height,
        view,
        vfov,
        light,
        light_scale=ittyon.AO_LIGHT_SCALE,
        sky=ittyon.AO_SKY,
        opaque_bg=args.opaque,
        edges=cube if ink else None,
        edge_width=args.edges or 0.06,
        sprites=sprites,
        capsules=capsules,
        pixel=pixel,
    )
    ittyon.write_png(args.out, img)
    fg = (img[..., 3] > 0).mean()
    print(
        f"wrote {args.out} ({args.width}x{args.height}, {fg:.1%} covered, "
        f"{time.perf_counter() - t0:.2f} s); cubes shade per facet, "
        f"spheres per pixel"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
