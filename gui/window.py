"""The rendercanvas window: buffers in, camera controls out.

`Viewer` takes the scene's buffers -- `soup` (ittyon.build_soup), `occ`/`S`
(flat ittyon.compute arrays) -- and passes the UI controls back into the
renderer's calls: every frame hands the current (view, vfov, light) to
ittyon.Raster.draw, and when the camera-locked key light turns it hands the
new light to the `shadows(light) -> S` callback (bind ittyon.shadows to your
scene) for a shadow-buffer refresh.  No scene descriptors live here;
nothing in the renderer imports this package.

`MainWindow` composes the front end: the canvas (a rendercanvas
RenderWidget) on the left, the tile sidebar (gui.sidebar.Sidebar) on the
right, one wx frame around both.  `view()` is the one-liner that binds a
scene (gui.scene.Scene) and opens it.
"""

import time

import numpy as np
import wx

from ittyon import (
    AO_CUTOFF_DIAM,
    AO_LIGHT_SCALE,
    AO_SKY,
    BG,
    Raster,
    fit_vfov,
    get_device,
    key_light_dir,
)

from .camera import AZ0, EL0, OrbitCamera
from .scene import Scene
from .sidebar import Sidebar
from .tiles import OpacityTile, RenderTile

SETTLE = 0.15  # s without navigation before shadows are refreshed


def _scene_extent(soup, sprites, capsules=None):
    """(corners, center, diag) of the scene's bounding box: the soup
    vertices plus the sprite centers grown by their radii, plus BOTH
    endpoints of every capsule grown by the largest capsule radius (the
    frame includes the cell outline) -- the box a scene bounding box would
    carry.  `sprites`/`capsules` None/empty = none of that kind."""
    n_sprites = 0 if sprites is None else len(sprites)
    n_capsules = 0 if capsules is None else len(capsules)
    pts = [soup["p"]] if len(soup) else []
    if n_sprites:
        pts.append(np.asarray(sprites["p"], np.float64))
    if n_capsules:
        pts.append(np.vstack([np.asarray(capsules["p0"], np.float64),
                              np.asarray(capsules["p1"], np.float64)]))
    allp = np.vstack(pts) if pts else np.zeros((1, 3))
    pad = max(
        float(sprites["r"].max()) if n_sprites else 0.0,
        float(capsules["r"].max()) if n_capsules else 0.0,
    )
    lo, hi = allp.min(0) - pad, allp.max(0) + pad
    corners = np.array(
        [
            [x, y, z]
            for x in (lo[0], hi[0])
            for y in (lo[1], hi[1])
            for z in (lo[2], hi[2])
        ]
    )
    return corners, 0.5 * (lo + hi), float(np.linalg.norm(hi - lo))


# The process-wide wx application.  wxPhoenix does NOT keep the Python
# App object alive: dropping the last reference garbage-collects it (the
# C++ wxTheApp with it), and the next wx.Timer or guarded call raises
# "The wx.App object must be created first!" -- rendercanvas' own WxLoop
# stores its app for the same reason.  MainWindow creates the app through
# this helper so the reference survives the window.
_APP = None


def ensure_app():
    """The process-wide wx.App, created on first use (None never returned)."""
    global _APP
    if _APP is None and wx.App.GetInstance() is None:
        _APP = wx.App()
        wx.App.SetInstance(_APP)
    elif _APP is None:  # someone else's app (an embedding host): use it
        _APP = wx.App.GetInstance()
    return _APP
# What happens to the shadows while the camera moves (the AO never changes:
# it does not depend on the light, so it is computed once and always exact;
# the camera-locked key light is what turns).
#   "live":   re-run the shadows-only dispatch in every moving frame
#             (~9 ms at 13 824 bodies with the grid cell lists, a few ms
#             for typical scenes) --
#             every frame is byte-identical to render_rgba, nothing pops.
#   "freeze": rasterize the settled shadows while moving, pop the refresh
#             in once navigation settles (196 fps at 13 824 bodies).
MODE = "live"


class Viewer:
    """An interactive window over one scene: left-drag orbits the scene's
    bounding-box center, the wheel zooms, and every frame rasterizes
    through the same Raster path as render_rgba.  Capsules (bonds, the
    cell outline) ride along as analytic overlays -- exact spherocylinders,
    no physics, no dispatch."""

    def __init__(
        self,
        soup,
        occ,
        S,
        *,
        shadows=None,
        sprites=None,
        capsules=None,
        pixels=None,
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
        n_sprites = 0 if sprites is None else len(sprites)
        if not len(soup) and not n_sprites:
            raise ValueError("empty scene: no bodies to view")
        # the camera orbits the SCENE's bounding-box center (off-center
        # scenes, e.g. the FCC block in [0, 7]^3, frame centered): park the
        # image plane in front of the whole scene -- the soup vertices, the
        # sprite centers (grown by their radii) and the capsules' endpoints
        # (grown by their radius) carry the extent
        corners, center, diag = _scene_extent(soup, sprites, capsules)
        self.cam = OrbitCamera(
            vfov=1.0,
            dist=2.0 * diag,
            az=az,
            el=el,
            center=center,  # orbit and frame the SCENE, not the origin
        )
        self._shadows = shadows
        self._pixels = pixels  # -> PixelScene at the light (sphere scenes)
        self._edges = (edges is not None, edge_width)
        self._edge_tmpl = edges  # the ink's template (set_scene rebuilds)
        self._light_scale, self._sky = light_scale, sky
        self.raster = Raster(
            soup, occ, S, light_scale=light_scale, sky=sky, edges=edges,
            device=device, sprites=sprites if n_sprites else None,
            capsules=capsules,
            pixel=pixels(light_key := key_light_dir(self.cam.view())) if pixels else None,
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
        self.cam.vfov = self._frame(corners, cw / ch if ch else 1.0)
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
        refresh = (MODE == "live" and moving) or (self._stale and not moving)
        if refresh and self._shadows is not None:
            self.raster.set_shadows(self._shadows(light))
        if refresh and self._pixels is not None:
            # the spheres shade per pixel under the turning key light: the
            # PixelScene's light-dependent tables follow the camera
            self.raster.set_pixel(self._pixels(light))
        if refresh:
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

    @property
    def light(self):
        """The camera-locked key light at the current camera (what _draw
        shades with; OVITO's headlight turns with the view)."""
        return key_light_dir(self.cam.view())

    def set_buffers(self, soup=None, occ=None, S=None, sprites=None, capsules=None):
        """Swap scene buffers in place: no new Raster, no pipeline or
        attachment churn -- the sidebar tiles' live-update path.  `soup`
        must hold the same vertex count (per-type opacity edits do),
        `occ`/`S` the matching shading arrays, `sprites` the sphere
        sprites, `capsules` the capsule array at ANY count (adding or
        removing bonds live; an empty array removes them -- set_capsules
        rewrites one buffer); any argument may be None to keep the current
        one.  The next frame draws the new buffers."""
        if soup is not None:
            self.raster.set_soup(soup)
        if occ is not None:
            self.raster.set_occ(occ)
        if S is not None:
            self.raster.set_shadows(S)
        if sprites is not None:
            self.raster.set_sprites(sprites)
        if capsules is not None:
            self.raster.set_capsules(capsules)
        self.canvas.request_draw()

    def set_scene(
        self,
        soup,
        occ,
        S,
        *,
        shadows=None,
        sprites=None,
        capsules=None,
        pixels=None,
        edges=None,
        edge_width=None,
    ):
        """Swap the WHOLE scene: a new Raster at the new buffers -- any
        vertex count, unlike `set_buffers`, which may only rewrite the
        current one's contents.  The camera keeps its vantage (az/el) and
        is re-framed on the new extent (center, distance, vfov), so pass
        `occ`/`S` at the CURRENT light (the re-frame does not turn it);
        `shadows`/`pixels` re-bind to the new scene, `capsules` swaps the
        analytic overlay (no physics), and one defensive shadow refresh
        still runs at the next frame.  `edges` re-binds the ink exactly
        like the constructor (a Facets turns it on for that template, None
        turns it off); `edge_width` overrides the width.  The next frame
        draws the new scene."""
        n_sprites = 0 if sprites is None else len(sprites)
        if not len(soup) and not n_sprites:
            raise ValueError("empty scene: no bodies to view")
        self._shadows = shadows
        self._pixels = pixels
        self._edge_tmpl = edges
        width = self._edges[1] if edge_width is None else edge_width
        self._edges = (edges is not None, width)
        corners, center, diag = _scene_extent(soup, sprites, capsules)
        self.cam.center, self.cam.dist = center, 2.0 * diag
        self.raster = Raster(
            soup,
            occ,
            S,
            light_scale=self._light_scale,
            sky=self._sky,
            edges=edges,
            device=self.device,
            sprites=sprites if n_sprites else None,
            capsules=capsules,
            pixel=pixels(key_light_dir(self.cam.view())) if pixels else None,
        )
        cw, ch = self.canvas.get_logical_size()
        self.cam.vfov = self._frame(corners, cw / ch if ch else 1.0)
        self._stale = shadows is not None  # one defensive refresh next frame
        self._dragging = False  # a drag across a swap would fight the camera
        self.canvas.request_draw()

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


class MainWindow(wx.Frame):
    """The full interactive window: the render canvas on the left, the
    tile sidebar on the right -- two separate windows in one frame, so
    the canvas keeps its own event surface (orbit/zoom) and the sidebar
    its own widgets, and neither sees the other's input.

    `scene` (gui.scene.Scene) supplies the buffers and dispatches;
    `tiles` picks the sidebar's content: None installs the standard set
    (RenderTile + OpacityTile, wired to the scene), a list of Tile
    objects is mounted as given, an empty list leaves the sidebar empty.
    `sidebar_width` is pixels, or None (default) for the font-derived
    width (30 monospace characters, gui.sidebar.WIDTH_CHARS).  Extra
    keyword arguments go to the Viewer (az, el, max_fps, sky, ...).
    Public and ready for custom tiles: `viewer`, `scene`, `sidebar`,
    `canvas`."""

    def __init__(
        self,
        scene,
        tiles=None,
        *,
        title="ittyon",
        size=(1180, 720),
        sidebar_width=None,
        **viewer_kwargs,
    ):
        ensure_app()  # a frame needs an application that STAYS referenced
        super().__init__(None, title=title, size=size)
        self.scene = scene
        self.sidebar = Sidebar(self, width=sidebar_width)
        from rendercanvas.wx import RenderWidget  # the embeddable canvas

        sw = self.sidebar.GetMinSize().width  # the font-derived default or
        self.canvas = RenderWidget(  # the caller's pixels
            self,
            size=(size[0] - sw, size[1]),
            max_fps=viewer_kwargs.get("max_fps", 60.0),
        )
        row = wx.BoxSizer(wx.HORIZONTAL)
        row.Add(self.canvas, 1, wx.EXPAND)
        row.Add(self.sidebar, 0, wx.EXPAND)
        self.SetSizer(row)
        self.Show()  # real widget sizes before the Viewer frames the scene
        az, el = viewer_kwargs.get("az", AZ0), viewer_kwargs.get("el", EL0)
        occ, S = scene.compute(key_light_dir(OrbitCamera(1.0, 1.0, az, el).view()))
        # the scene's ink defaults, overridable like any Viewer keyword
        viewer_kwargs.setdefault("edges", scene.edge_template)
        viewer_kwargs.setdefault("edge_width", scene.edge_width)
        sprites = scene.sprites()
        viewer_kwargs.setdefault(
            "capsules", scene.capsules if len(scene.capsules) else None
        )
        self.viewer = Viewer(
            scene.soup(),
            occ,
            S,
            shadows=scene.shadows,
            pixels=scene.pixel,
            sprites=sprites if len(sprites) else None,
            canvas=self.canvas,
            **viewer_kwargs,
        )
        self._install(tiles)
        self.Bind(wx.EVT_CLOSE, self._on_close)

    def run(self):
        """Run the event loop until the window is closed."""
        from rendercanvas.wx import loop

        loop.run()

    # ------------------------------------------------------------- the tiles
    def _install(self, tiles):
        """Mount the requested tile set: None -> the standard set, False ->
        none (the plain view-only window, as gui.view documents), a list ->
        as given.  Reject anything else with a clear message: a bool other
        than False here used to half-build the frame and crash wx at
        teardown."""
        if tiles is None:
            tiles = self.default_tiles()
        elif tiles is False:
            tiles = []
        try:
            tiles = list(tiles)
        except TypeError as e:
            raise TypeError(
                f"tiles must be None (the standard set), False (none) or a "
                f"list of Tile objects, got {tiles!r}"
            ) from e
        for tile in tiles:
            self.sidebar.add(tile)

    def default_tiles(self):
        """The standard sidebar, wired to this window's scene and viewer:
        the GSD loader on top (OS open dialog -> `load` swaps the scene in
        the live window), the render controls below, then the per-type
        opacity sliders."""
        from .gsd import GSDTile  # late: gsd imports this module

        return [
            GSDTile(self._load_gsd, title="GSD"),
            RenderTile(
                lambda w, h: self.scene.render(
                    self.viewer.cam.view(), self.viewer.cam.vfov, w, h
                ),
                title="Render",
            ),
            OpacityTile(
                self.scene.alphas,
                on_change=self._set_alphas,
                colors=self.scene.colors,
                title="Opacity",
            ),
        ]

    # ------------------------------------------------------------ the loads
    def load(self, scene, *, title=None):
        """Swap `scene` into the LIVE window: the Viewer gets a new Raster
        (any vertex count), the camera keeps its vantage and re-frames on
        the new extent, and the standard OpacityTile is rebuilt for the new
        types -- no window is closed, the canvas keeps its event surface.
        `title` (optional) renames the frame, e.g. to the loaded file's
        name.  The sidebar's tiles read this window's scene/viewer
        dynamically, so every mounted tile follows the swap."""
        light = self.viewer.light  # az/el survive the re-frame, so the
        occ, S = scene.compute(light)  # buffers are computed at the light
        sprites = scene.sprites()  # the set_scene call re-frames under
        self.viewer.set_scene(
            scene.soup(),
            occ,
            S,
            shadows=scene.shadows,
            pixels=scene.pixel,
            sprites=sprites if len(sprites) else None,
            capsules=scene.capsules if len(scene.capsules) else None,
            edges=scene.edge_template,
            edge_width=scene.edge_width,
        )
        self.scene = scene
        if title is not None:
            self.SetTitle(str(title))
        for tile in self.sidebar.tiles:  # the per-type sliders: new types
            if isinstance(tile, OpacityTile):
                self.sidebar.replace(
                    tile,
                    OpacityTile(
                        scene.alphas,
                        on_change=self._set_alphas,
                        colors=scene.colors,
                        title=tile.title,
                    ),
                )
                break

    def _load_gsd(self, frame):
        """The GSDTile's callback: a GSDFrame -> the Scene it describes
        (the type palette, all opaque) swapped into the live window, the
        file's name in the title bar."""
        from .gsd import scene_from  # late: gsd imports this module

        self.load(
            scene_from(frame, device=self.scene.device), title=frame.path.name
        )

    def _set_alphas(self, alphas, settled):
        """The OpacityTile's callback.  Transient ticks rewrite only the
        soup's display alphas (one buffer upload); a settled gesture
        re-runs the dispatch so the one-alpha physics -- translucent
        occluders weighting the AO product, translucent blockers
        transmitting 1-alpha of the shadow light -- matches the display
        again.  The transient is the same deal as the window's frozen
        shadows while orbiting: exact at settle."""
        self.scene.set_alphas(alphas)
        sprites = self.scene.sprites()
        if not settled:
            self.viewer.set_buffers(soup=self.scene.soup(),
                                    sprites=sprites if len(sprites) else None)
        else:
            # the PixelScene's per-body alphas went stale with the soup's:
            # rebuild it at the next refresh (the light has not moved)
            self.scene._pixel = None
            occ, S = self.scene.compute(self.viewer.light)
            self.viewer.set_buffers(self.scene.soup(), occ, S,
                                    sprites=sprites if len(sprites) else None)

    def _on_close(self, event):
        try:  # stop the canvas' draws before the frame goes
            self.canvas.close()
        except RuntimeError:  # the widget is already gone
            pass
        event.Skip()


def view(
    pos,
    quat,
    tindex,
    facets,
    colors,
    alphas=None,
    edges=None,
    capsules=None,
    tiles=None,
    **kwargs,
):
    """Open the interactive orthographic window (rendercanvas "wx" backend)
    and run its loop until the window is closed.

    Same scene arguments as ittyon.build_soup (plus Viewer keyword
    arguments).  The window is the render canvas with the tile sidebar on
    its right (gui.Sidebar): `tiles=None` (default) installs the standard
    set -- RenderTile (resolution boxes + a render-to-PNG button with an
    OS save dialog) and OpacityTile (one opacity slider per particle
    type) -- a list of gui.Tile objects is mounted as given (tiles that
    need the viewer want their own MainWindow), and `tiles=False` opens
    the plain view-only window, no sidebar.  `edges=True` turns on the
    facet-boundary ink for this template at `edge_width` scene units.
    `capsules` (build_capsules' array) rides along as the analytic overlay
    it is: exact spherocylinders, no physics, framed with the scene."""
    from rendercanvas.wx import loop

    device = kwargs.pop("device", None)
    d_cut_diam = kwargs.pop("d_cut_diam", AO_CUTOFF_DIAM)
    edge_width = kwargs.pop("edge_width", 0.05)  # the ink's one source of
    scene = Scene(  # truth: both paths below re-inject it into the Viewer
        pos,
        quat,
        tindex,
        facets,
        colors,
        alphas,
        d_cut_diam=d_cut_diam,
        edges=bool(edges),
        edge_width=edge_width,
        capsules=capsules,
        device=device,
    )
    if tiles is False:  # the plain view-only window
        cam = OrbitCamera(
            1.0, 1.0, kwargs.get("az", AZ0), kwargs.get("el", EL0)
        )  # orientation only: for the light
        occ, S = scene.compute(key_light_dir(cam.view()))
        kwargs.setdefault("edges", scene.edge_template)  # the ink defaults,
        kwargs.setdefault("edge_width", scene.edge_width)  # overridable
        sprites = scene.sprites()
        Viewer(scene.soup(), occ, S, shadows=scene.shadows, pixels=scene.pixel,
               sprites=sprites if len(sprites) else None,
               capsules=scene.capsules if len(scene.capsules) else None,
               **kwargs)
    else:
        MainWindow(scene, tiles=tiles, **kwargs)
    loop.run()
