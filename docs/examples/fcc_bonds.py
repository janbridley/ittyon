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

    --view     the interactive window with a Bonds tile: a checkbox that
               adds/removes them and a text entry for the capsule RADIUS
               (applied on Enter or when the field loses focus; an invalid
               entry reverts) -- both through Viewer.set_buffers ->
               Raster.set_capsules: ONE buffer rewrite (a fresh buffer
               only when the count changed), no pipeline churn, no
               re-frame; the next frame draws the new bonds.  The Render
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
            """The Bonds tile: a checkbox (draw them or not) and a text
            entry for the capsule RADIUS, both announced through one
            callback as (on, radius) -- the live capsule path (add/remove
            AND a same-count rewrite, which set_capsules serves with one
            buffer write).  The state lives on self, never in the widgets:
            the sidebar may rebuild the tile at any time."""

            rows = 3  # the checkbox row + the radius row, unsquished

            def __init__(self, on_change, on, radius, title="Bonds"):
                super().__init__(title)
                self._on_change = on_change
                self.on, self.radius = bool(on), float(radius)
                self._text = f"{self.radius:g}"  # the last VALID text

            def build(self, parent):
                import wx

                u = self.sidebar.units
                box = wx.Panel(parent)
                s = wx.BoxSizer(wx.VERTICAL)
                self._cb = wx.CheckBox(box, label="draw bonds")
                self._cb.SetValue(self.on)
                self._cb.Bind(wx.EVT_CHECKBOX,
                              lambda _e: self._announce(self._cb.GetValue(),
                                                        self.radius))
                s.Add(self._cb, 0, wx.BOTTOM, u.rh(0.2))
                row = wx.BoxSizer(wx.HORIZONTAL)  # a HORIZONTAL row: the
                # alignment flag below is legal here (it asserted in the
                # vertical sizer above -- that was the mount-time crash)
                row.Add(wx.StaticText(box, label="radius"),
                        0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, u.cw(0.5))
                self._field = wx.TextCtrl(
                    box, value=self._text, size=(u.cw(6), -1),
                    style=wx.TE_PROCESS_ENTER)
                self._field.SetMinSize((1, -1))  # shrink with the column
                self._field.Bind(wx.EVT_TEXT_ENTER, lambda _e: self._edited())
                self._field.Bind(wx.EVT_KILL_FOCUS, lambda _e: self._edited())
                row.Add(self._field, 1)
                s.Add(row, 0, wx.EXPAND)
                box.SetSizer(s)
                self.window = box
                return box

            def close(self):
                self._cb = self._field = None

            def _edited(self):
                """Enter or a lost focus: parse the field, keep a valid
                positive float, revert the text to the last valid one
                otherwise -- a bad entry never reaches the renderer."""
                try:
                    r = float(self._field.GetValue().strip())
                    if not r > 0.0 or not np.isfinite(r):
                        raise ValueError
                except ValueError:
                    self._field.ChangeValue(self._text)
                    return
                self._text = f"{r:g}"
                self._announce(self._cb.GetValue(), r)

            def _announce(self, on, radius):
                self.on, self.radius = on, radius
                self._on_change(on, radius)

        class BondsWindow(MainWindow):
            """The standard tiles plus Bonds, wired to the viewer: the
            toggle and the radius both rebuild the capsule array through
            Viewer.set_buffers -- no pipeline churn, no re-frame."""

            def __init__(self, scene, pos, pairs, radius, color, show, **kw):
                self._pos, self._pairs = pos, pairs
                self._color, self._show = color, show
                self._radius = float(radius)
                super().__init__(scene, **kw)

            def _capsules(self, radius):
                if not len(self._pairs):
                    return np.zeros(0, ittyon.CAPSULE_DTYPE)
                return ittyon.build_capsules(
                    self._pos[self._pairs[:, 0]], self._pos[self._pairs[:, 1]],
                    radius, [self._color],
                )

            def default_tiles(self):
                return [
                    BondsTile(self._set_bonds, self._show, self._radius),
                    RenderTile(lambda w, h: self.scene.render(
                        self.viewer.cam.view(), self.viewer.cam.vfov, w, h)),
                    OpacityTile(self.scene.alphas, on_change=self._set_alphas,
                                colors=self.scene.colors),
                ]

            def _set_bonds(self, on, radius):
                self._radius = radius
                caps = self._capsules(radius) if on else np.zeros(
                    0, ittyon.CAPSULE_DTYPE)
                self.viewer.set_buffers(capsules=caps)

        scene = Scene(pos, quat, tindex, templates, colors, capsules=bonds)
        BondsWindow(scene, pos, pairs, bond_r, BOND_COLOR, bonds is not None,
                    title="fcc bonds -- live capsules").run()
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
