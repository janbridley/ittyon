"""The rendercanvas window: buffers in, camera controls out.

`Viewer` takes the scene's buffers -- `soup` (ittyon.build_soup), `occ`/`S`
(flat ittyon.compute arrays) -- and passes the UI controls back into the
renderer's calls: every frame hands the current (view, vfov, light) to
ittyon.Raster.draw, and when the camera-locked key light turns it hands the
new light to the `shadows(light) -> S` callback (bind ittyon.shadows to your
scene) for a shadow-buffer refresh.  No scene descriptors live here;
nothing in the renderer imports this package.
"""

import time

import numpy as np

from ittyon import (
    AO_CUTOFF_DIAM,
    AO_LIGHT_SCALE,
    AO_SKY,
    BG,
    Raster,
    build_soup,
    compute,
    fit_vfov,
    get_device,
    key_light_dir,
    shadows,
)

from .camera import AZ0, EL0, OrbitCamera

SETTLE = 0.15  # s without navigation before shadows are refreshed
# What happens to the shadows while the camera moves (the AO never changes:
# it does not depend on the light, so it is computed once and always exact;
# the camera-locked key light is what turns).
#   "live":   re-run the shadows-only dispatch in every moving frame
#             (~40 ms at 13 824 bodies, a few ms for typical scenes) --
#             every frame is byte-identical to render_rgba, nothing pops.
#   "freeze": rasterize the settled shadows while moving, pop the refresh
#             in once navigation settles (196 fps at 13 824 bodies).
MODE = "live"


class Viewer:
    """An interactive window over one scene: left-drag orbits the origin,
    the wheel zooms, and every frame rasterizes through the same Raster
    path as render_rgba."""

    def __init__(
        self,
        soup,
        occ,
        S,
        *,
        shadows=None,
        canvas=None,
        title="ittyon",
        size=(900, 700),
        max_fps=60.0,
        az=AZ0,
        el=EL0,
        light_scale=AO_LIGHT_SCALE,
        sky=AO_SKY,
        edges=None,
        edge_width=0.05,
        device=None,
    ):
        self.device = device = device or get_device()
        if not len(soup):
            raise ValueError("empty scene: no bodies to view")
        # the camera orbits the origin (the scene is centered there): park
        # the image plane in front of the whole soup -- the soup vertices
        # already carry the bodies' extent
        lo, hi = soup["p"].min(0), soup["p"].max(0)
        corners = np.array(
            [
                [x, y, z]
                for x in (lo[0], hi[0])
                for y in (lo[1], hi[1])
                for z in (lo[2], hi[2])
            ]
        )
        self.cam = OrbitCamera(
            vfov=1.0, dist=2.0 * float(np.linalg.norm(hi - lo)), az=az, el=el
        )
        self._shadows = shadows
        self._edges = (edges is not None, edge_width)
        self.raster = Raster(
            soup, occ, S, light_scale=light_scale, sky=sky, edges=edges, device=device
        )
        if canvas is None:  # the frontend default: rendercanvas' wx backend
            from rendercanvas.wx import RenderCanvas

            canvas = RenderCanvas(size=size, title=title, max_fps=max_fps)
        self.canvas = canvas
        self._ctx = canvas.get_wgpu_context()
        # tachyon quantizes display values directly (no gamma), so never
        # let an srgb surface format re-encode the shader's output
        preferred = self._ctx.get_preferred_format(device.adapter)
        self._fmt = preferred.removesuffix("-srgb")
        self._ctx.configure(device=device, format=self._fmt)
        # frame with the canvas' ACTUAL size (the backend may clamp the
        # requested one to the screen)
        cw, ch = canvas.get_logical_size()
        self.cam.vfov = self._frame(corners, cw / ch)
        canvas.add_event_handler(
            self._handle, "pointer_down", "pointer_move", "pointer_up", "wheel"
        )
        self._dragging, self._last = False, (0.0, 0.0)
        self._stale, self._nav_time = False, 0.0
        canvas.request_draw(self._draw)

    def _frame(self, corners, aspect):
        """zoomToBox's ortho rule from the scene box's view-space extents
        (ittyon.fit_vfov; `aspect` is the canvas' width/height)."""
        view = self.cam.view()
        c = corners @ view[:3, :3].T + view[:3, 3]
        return fit_vfov(
            float(np.ptp(c[:, 0])), float(np.ptp(c[:, 1])), 1.0 / aspect
        )

    def _draw(self):
        moving = time.perf_counter() - self._nav_time <= SETTLE
        light = key_light_dir(self.cam.view())
        if self._shadows is not None and (
            (MODE == "live" and moving) or (self._stale and not moving)
        ):
            self.raster.set_shadows(self._shadows(light))
            self._stale = False
        elif self._stale:  # "freeze", still moving: poll again next frame
            self.canvas.request_draw()
        w, h = self.canvas.get_physical_size()
        tex = self._ctx.get_current_texture()
        self.raster.draw(
            tex.create_view(),
            w,
            h,
            self.cam.view(),
            self.cam.vfov,
            light,
            format=self._fmt,
            clear=(*BG, 1.0),
            edges=self._edges[0],
            edge_width=self._edges[1],
        )

    def _handle(self, ev):
        kind = ev["event_type"]
        if kind == "pointer_down" and ev["button"] == 1:
            self._dragging, self._last = True, (ev["x"], ev["y"])
        elif kind == "pointer_move" and self._dragging:
            # OrbitMode divides by the DEVICE-pixel height; the drag deltas
            # are logical, so scale by the canvas' pixel ratio
            height = self.canvas.get_logical_size()[1] * self.canvas.get_pixel_ratio()
            self.cam.drag(ev["x"] - self._last[0], ev["y"] - self._last[1], height)
            self._last = (ev["x"], ev["y"])
            self._navigated()
        elif kind == "pointer_up":
            self._dragging = False
        elif kind == "wheel":
            self.cam.wheel(ev["dy"])
            self._navigated()

    def _navigated(self):
        # static shadows (shadows=None) never need a refresh, but the view
        # itself always does
        self._nav_time = time.perf_counter()
        self._stale = self._shadows is not None
        self.canvas.request_draw()


def view(pos, quat, tindex, facets, colors, alphas=None, edges=None, **kwargs):
    """Open the interactive orthographic window (rendercanvas "wx" backend)
    and run its loop until the window is closed.

    Same scene arguments as ittyon.build_soup (plus Viewer keyword arguments);
    `edges=True` turns on the facet-boundary ink for this template at
    `edge_width` scene units: builds the buffers, computes the AO once,
    wires ittyon.shadows as the shadow-refresh callback for this scene
    (per-body alphas feed the one-alpha physics), opens the window."""
    from rendercanvas.wx import loop

    az = kwargs.pop("az", AZ0)
    el = kwargs.pop("el", EL0)
    device = kwargs.pop("device", None)
    d_cut_diam = kwargs.pop("d_cut_diam", AO_CUTOFF_DIAM)
    alpha_b = None if alphas is None else np.asarray(alphas, float)[tindex]
    soup = build_soup(pos, quat, tindex, facets, colors, alphas)
    cam = OrbitCamera(1.0, 1.0, az, el)  # orientation only: for the light
    occ, S = compute(
        pos, quat, facets, key_light_dir(cam.view()), d_cut_diam, alpha_b, device
    )
    Viewer(
        soup,
        occ,
        S,
        shadows=lambda light: shadows(
            pos, quat, facets, light, d_cut_diam, alpha_b, device
        ),
        edges=facets if edges else None,
        **kwargs,
    )
    loop.run()
