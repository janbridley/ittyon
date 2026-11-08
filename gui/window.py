"""The rendercanvas window: buffers in, camera controls out.

`Viewer` takes the scene's buffers -- `soup` (om.build_soup), `occ`/`S`
(flat om.compute arrays) -- and passes the UI controls back into the
renderer's calls: every frame hands the current (view, vfov, light) to
om.Raster.draw, and once navigation settles it hands the turned light to
the `shadows(light) -> S` callback (bind om.shadows to your scene) for a
shadow-buffer refresh.  No scene descriptors live here; nothing in the
renderer imports this package.
"""

import time

import numpy as np

from ovmini import (
    AO_CUTOFF_DIAM,
    AO_LIGHT_SCALE,
    AO_SKY,
    BG,
    Raster,
    build_soup,
    compute,
    get_device,
    key_light_dir,
    shadows,
)

from .camera import AZ0, EL0, OrbitCamera

SETTLE = 0.15  # s without navigation before shadows are refreshed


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
        title="ovmini",
        size=(900, 700),
        max_fps=60.0,
        format=None,
        az=AZ0,
        el=EL0,
        light_scale=AO_LIGHT_SCALE,
        sky=AO_SKY,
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
        self.raster = Raster(
            soup, occ, S, light_scale=light_scale, sky=sky, device=device
        )
        if canvas is None:  # the frontend default: rendercanvas' wx backend
            from rendercanvas.wx import RenderCanvas

            canvas = RenderCanvas(size=size, title=title, max_fps=max_fps)
        self.canvas = canvas
        self._ctx = canvas.get_wgpu_context()
        # tachyon quantizes display values directly (no gamma), so never
        # let an srgb surface format re-encode the shader's output
        preferred = self._ctx.get_preferred_format(device.adapter)
        self._fmt = format or preferred.removesuffix("-srgb")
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
        """zoomToBox's ortho rule from the scene box's view-space extents:
        fit the larger extent, with OVITO's 0.55 margin factor."""
        view = self.cam.view()
        c = corners @ view[:3, :3].T + view[:3, 3]
        w, h = float(np.ptp(c[:, 0])), float(np.ptp(c[:, 1]))
        return (w * (1.0 / aspect) if 1.0 / aspect > h / w else h) * 0.55

    def _draw(self):
        if self._stale:  # refresh shadows once navigation settles
            if time.perf_counter() - self._nav_time > SETTLE:
                self.raster.set_shadows(self._shadows(key_light_dir(self.cam.view())))
                self._stale = False
            else:
                self.canvas.request_draw()  # poll again next frame
        w, h = self.canvas.get_physical_size()
        tex = self._ctx.get_current_texture()
        self.raster.draw(
            tex.create_view(),
            w,
            h,
            self.cam.view(),
            self.cam.vfov,
            key_light_dir(self.cam.view()),
            format=self._fmt,
            clear=(*BG, 1.0),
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
        if self._shadows is None:  # static shadows: nothing to refresh
            return
        self._stale = True
        self._nav_time = time.perf_counter()
        self.canvas.request_draw()


def view(pos, quat, tindex, facets, colors, **kwargs):
    """Open the interactive orthographic window (rendercanvas "wx" backend)
    and run its loop until the window is closed.

    Same scene arguments as om.build_soup (plus Viewer keyword arguments):
    builds the buffers, computes the AO once, wires om.shadows as the
    shadow-refresh callback for this scene, opens the window."""
    from rendercanvas.wx import loop

    az = kwargs.pop("az", AZ0)
    el = kwargs.pop("el", EL0)
    device = kwargs.pop("device", None)
    d_cut_diam = kwargs.pop("d_cut_diam", AO_CUTOFF_DIAM)
    soup = build_soup(pos, quat, tindex, facets, colors)
    cam = OrbitCamera(1.0, 1.0, az, el)  # orientation only: for the light
    occ, S = compute(pos, quat, facets, key_light_dir(cam.view()), d_cut_diam, device)
    Viewer(
        soup,
        occ,
        S,
        shadows=lambda light: shadows(pos, quat, facets, light, d_cut_diam, device),
        **kwargs,
    )
    loop.run()
