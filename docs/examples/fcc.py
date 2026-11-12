#!/usr/bin/env python3
"""Render a close-packed FCC crystal of exact analytic spheres.

An n x n x n block of conventional FCC cells (--repeats, default 7): the
lattice {(i, j, k) * a/2 : i + j + k even} clipped to the block, every
nearest-neighbor pair exactly a/sqrt(2) apart, so spheres of radius
r = a / (2 sqrt 2) TOUCH -- a tight packing with every contact exact.
The corner sublattice and the three face-center ones take the two colors,
selected by tindex -- two TYPES aliasing ONE analytic sphere template
(ittyon.sphere), so the scene also exercises the template-alias dedup.

Every sphere is analytic end to end (SPHERES.md): occlusion is the exact
horizon-clipped cap closed form, shadows the exact quadratic, and the
raster draws the exact orthographic disk, shaded per fragment with the same
pair physics -- never meshed.  A sphere's orientation is physically
irrelevant, so the orientations are identities.

Usage:
    python docs/examples/fcc.py                     # 7x7x7 -> PNG
    python ... --repeats 3                          # 172 spheres
    python ... --repeats 9 --width 1600             # denser, wider
    python ... --alpha-b 0.08                       # ghost face centers
    python ... --view                               # interactive window
    python ... --view --no-sidebar                   # ... without tiles
"""

import argparse
import sys
import time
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

ALPHA_B = 1.0  # face centers opaque by default (--alpha-b to ghost them)


def fcc_crystal(repeats, a=1.0):
    """(pos, tindex, radius) of an n x n x n conventional-cell FCC block:
    the even-sum half-lattice in [0, 2n]^3, spheres touching at a/sqrt(2).
    tindex 0 marks the corner sublattice (all coordinates even in units of
    a/2), 1 the three face-center ones."""
    m = 2 * repeats + 1
    g = np.stack(np.meshgrid(*[np.arange(m)] * 3, indexing="ij"), -1).reshape(-1, 3)
    g = g[(g.sum(1) % 2) == 0]  # the FCC lattice, units of a/2
    corner = (g % 2 == 0).all(1)
    return g * (a / 2.0), np.where(corner, 0, 1), a / (2.0 * np.sqrt(2.0))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_common_args(p, "fcc.png")
    p.add_argument("--repeats", type=int, default=7,
                   help="conventional cells per axis (default 7 -> 1688 spheres)")
    p.add_argument("--a", type=float, default=1.0, help="lattice constant")
    p.add_argument("--alpha-b", type=float, default=ALPHA_B,
                   help="opacity of the face-center spheres in (0, 1]")
    args = p.parse_args(argv)
    if not 0.0 < args.alpha_b <= 1.0:
        p.error(f"--alpha-b must lie in (0, 1], got {args.alpha_b}")
    pos, tindex, radius = fcc_crystal(args.repeats, args.a)
    quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (len(pos), 1))
    sphere = ittyon.sphere(radius)  # ONE template, aliased by both types
    templates = [sphere, sphere]
    colors = [hex_rgb(COLORS[0]), hex_rgb(COLORS[1])]
    alphas = [1.0, args.alpha_b]
    n_corner = int((tindex == 0).sum())
    print(
        f"{len(pos)} touching spheres ({args.repeats}^3 conventional FCC "
        f"cells, a = {args.a:g}, r = {radius:.6g}); {n_corner} corners + "
        f"{len(pos) - n_corner} face centers"
    )
    view, vfov = camera(pos, radius, args.width, args.height)
    light = ittyon.key_light_dir(view)
    t0 = time.perf_counter()
    sprites = ittyon.build_sprites(pos, tindex, templates, colors, alphas)
    pixel = ittyon.PixelScene(
        pos, quat, templates, tindex, np.asarray(alphas)[tindex], light
    )
    soup = ittyon.build_soup(pos, quat, tindex, templates, colors, alphas)
    occ, S = ittyon.compute(
        pos, quat, templates, light, alpha=np.asarray(alphas)[tindex], tindex=tindex
    )
    print(
        f"analytic spheres: {len(sprites)} sprites, {len(soup)} triangle "
        f"vertices (none -- spheres are never meshed), "
        f"{len(occ)} facet slots; AO + shadows per fragment, "
        f"{time.perf_counter() - t0:.2f} s setup"
    )

    # the block's own bounding box as the outline (there is no GSD box
    # here): an untilted cell about the block's extent
    lo, hi = pos.min(0) - radius, pos.max(0) + radius
    block_capsules = ittyon.box_capsules(
        np.r_[hi - lo, 0.0, 0.0, 0.0], center=0.5 * (lo + hi)
    )

    if args.view:
        show(args, pos, quat, tindex, templates, colors, alphas,
             capsules=block_capsules, title="fcc -- exact analytic spheres")
        return 0

    render_png(args, view, vfov, light, soup, occ, S, sprites=sprites,
               pixel=pixel, capsules=block_capsules,
               note="; sphere-sphere contacts are exact, the AO per fragment")
    return 0


if __name__ == "__main__":
    sys.exit(main())
