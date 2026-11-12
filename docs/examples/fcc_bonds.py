#!/usr/bin/env python3
"""Render an FCC crystal as shrunk spheres joined by capsule BONDS.

The fcc.py lattice (--repeats conventional cells, lattice constant --a),
every sphere drawn at --shrink of its touching radius (default 0.5: open
sites) and every NEAREST-NEIGHBOR pair -- exactly a/sqrt(2) apart, the
lattice's contact distance -- joined by a capsule of radius --bond-radius
(ittyon.build_capsules: the analytic spherocylinder raster, a(p) = S(p) =
1, no AO and no shadows, exactly what a bond wants).  This example is the
capsule feature's tour: bonds drawn beside the cell outline's box_capsules
in the other examples, and the LIVE add/remove path exercised in --view.

    --view     the interactive window with a Bonds checkbox: ticking and
               unticking calls Viewer.set_buffers(capsules=...), which is
               Raster.set_capsules under it -- ONE buffer rewrite (a fresh
               buffer only when the count grew), no pipeline churn, no
               re-frame, the next frame draws the new bonds.  The Render
               and Opacity tiles ride along as usual.
    default    an offscreen PNG through gui.Scene (bonds on; --no-bonds
               for the bare shrunk lattice).

Usage (wx and gsd live in the `view` dependency group):
    uv sync --group view

    python docs/examples/fcc_bonds.py                   # 3^3 cells -> PNG
    python ... --repeats 5 --shrink 0.35                 # a sparser look
    python ... --bond-radius 0.1                         # bolder bonds
    python ... --no-bonds                                # spheres only
    python ... --view                                    # interactive
"""

import argparse
import sys
from pathlib import Path

import numpy as np

try:  # installed package (uv run) ...
    import ittyon
except ImportError:  # ... or an editable checkout next to docs/
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    import ittyon
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the gui package
sys.path.insert(0, str(Path(__file__).resolve().parent))  # fcc.py's helpers

from fcc import COLORS, camera, fcc_crystal, hex_rgb  # noqa: E402

BOND_COLOR = (0.3, 0.3, 0.3)  # graphite bonds beside the two sphere colors


def nearest_neighbor_bonds(pos, r_cut):
    """(M, 2) index pairs of the pairs closer than r_cut (the FCC lattice's
    exact contact distance a/sqrt(2): every nearest neighbor, nothing else)."""
    from scipy.spatial import cKDTree

    return np.array(sorted(cKDTree(pos).query_pairs(r_cut)), np.int64)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repeats", type=int, default=3,
                   help="conventional cells per axis (default 3 -> 172 sites)")
    p.add_argument("--a", type=float, default=1.0, help="lattice constant")
    p.add_argument("--shrink", type=float, default=0.5,
                   help="sphere radius as a fraction of the touching radius")
    p.add_argument("--bond-radius", type=float, default=None, metavar="R",
                   help="bond capsule radius in SCENE UNITS (default: 0.06 a)")
    p.add_argument("--no-bonds", action="store_true", help="draw no bonds")
    p.add_argument("--out", type=Path, default=Path("fcc_bonds.png"))
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=960)
    p.add_argument("--opaque", action="store_true", help="white background")
    p.add_argument("--view", action="store_true",
                   help="interactive window with the Bonds toggle")
    args = p.parse_args(argv)
    if not 0.0 < args.shrink <= 1.0:
        p.error(f"--shrink must lie in (0, 1], got {args.shrink}")
    bond_r = args.bond_radius if args.bond_radius is not None else 0.06 * args.a

    pos, tindex, r = fcc_crystal(args.repeats, args.a)
    quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (len(pos), 1))
    sphere = ittyon.sphere(args.shrink * r)  # shrunk: the sites come apart
    templates = [sphere, sphere]  # both types alias it, as in fcc.py
    colors = [hex_rgb(COLORS[0]), hex_rgb(COLORS[1])]
    pairs = nearest_neighbor_bonds(pos, args.a / np.sqrt(2.0) * (1.0 + 1e-9))
    bonds = None if args.no_bonds else ittyon.build_capsules(
        pos[pairs[:, 0]], pos[pairs[:, 1]], bond_r, [BOND_COLOR]
    )
    print(
        f"{len(pos)} spheres at {args.shrink:g} x r = {args.shrink * r:.6g} "
        f"({args.repeats}^3 cells, a = {args.a:g}); "
        + ("no bonds" if bonds is None else
           f"{len(bonds)} bonds of radius {bond_r:g} (mean coordination "
           f"{2 * len(bonds) / len(pos):.2f})")
    )

    if args.view:
        from gui.scene import Scene
        from gui.tiles import OpacityTile, RenderTile, Tile
        from gui.window import MainWindow

        class BondsTile(Tile):
            """The one-checkbox tile: the live capsule add/remove path."""

            def __init__(self, on_toggle, checked, title="Bonds"):
                super().__init__(title)
                self._on_toggle = on_toggle
                self._checked = checked

            def build(self, parent):
                import wx

                # the checkbox IS the tile window (TextTile's pattern): no
                # sizer, so no sizer-flag traps -- wx asserts (and dies in
                # a mount) on alignment flags against a vertical sizer
                cb = wx.CheckBox(parent, label="draw bonds")
                cb.SetValue(self._checked)
                cb.Bind(wx.EVT_CHECKBOX, lambda _e: self._on_toggle(cb.GetValue()))
                self.window = cb
                return cb

        class BondsWindow(MainWindow):
            """The standard tiles plus the Bonds toggle, wired to the viewer."""

            def __init__(self, scene, the_bonds, **kw):
                # normalized: an absent bond set toggles on from empty
                self._bonds = the_bonds if the_bonds is not None else \
                    np.zeros(0, ittyon.CAPSULE_DTYPE)
                super().__init__(scene, **kw)

            def default_tiles(self):
                return [
                    BondsTile(self._set_bonds, len(self._bonds) > 0),
                    RenderTile(lambda w, h: self.scene.render(
                        self.viewer.cam.view(), self.viewer.cam.vfov, w, h)),
                    OpacityTile(self.scene.alphas, on_change=self._set_alphas,
                                colors=self.scene.colors),
                ]

            def _set_bonds(self, on):
                caps = self._bonds if on else np.zeros(0, ittyon.CAPSULE_DTYPE)
                self.viewer.set_buffers(capsules=caps)  # one buffer rewrite

        scene = Scene(pos, quat, tindex, templates, colors, capsules=bonds)
        BondsWindow(scene, bonds, title="fcc bonds -- live capsules").run()
        return 0

    from gui.scene import Scene

    scene = Scene(pos, quat, tindex, templates, colors, capsules=bonds)
    view, vfov = camera(pos, r, args.width, args.height)  # fcc.py's framing
    img = scene.render(view, vfov, args.width, args.height,
                       opaque_bg=args.opaque)
    ittyon.write_png(args.out, img)
    covered = (img[..., 3] > 0).mean()
    print(f"wrote {args.out} ({args.width}x{args.height}, "
          f"{100 * covered:.1f}% covered)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
