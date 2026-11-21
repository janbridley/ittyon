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

import contextlib
import time

import numpy as np
import wx

from ittyon import (
    AO_CUTOFF_DIAM,
    AO_LIGHT_SCALE,
    AO_SKY,
    BG,
    CAPSULE_DTYPE,
    Raster,
    fit_vfov,
    get_device,
    key_light_dir,
    scene_bounds,
)

from .camera import AZ0, EL0, OrbitCamera, Turntable4D
from .edit import ExpressionSelectionTile, ModifyPropertyTile, SceneEdits
from .expr import evaluate
from .overlay import OverlayTile, overlay_records
from .player import FrameBar, Player
from .scene import Scene
from .sidebar import Sidebar
from .statepoint import StatepointTile, read_statepoint, statepoint_overlay
from .tiles import CheckTile, RenderTile

SETTLE = 0.15  # s without navigation before shadows are refreshed
_NO_CAPSULES = np.empty(0, dtype=CAPSULE_DTYPE)


def _viewer_buffers(scene, az=AZ0, el=EL0):
    """(soup, occ, S, sprites) at the default vantage's camera-locked key
    light: the buffers a fresh Viewer needs, computed once -- the exact
    values the settled window shows (MainWindow and the plain view-only
    window both start here)."""
    cam = OrbitCamera(1.0, 1.0, az, el)  # orientation only: for the light
    occ, S = scene.compute(key_light_dir(cam.view()))
    sprites = scene.sprites()
    return scene.soup(), occ, S, (sprites if len(sprites) else None)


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
# A 4D turn's EXACT refresh always waits for the settle, under either
# policy: its per-pixel tables cost seconds at a dense projection (a 4D
# packing collapses into a dense 3D one), so no per-frame policy can
# carry it -- the drag path moves the display cheaply and the settle
# refresh replaces the physics once.  The pending turn is its own flag
# (_turned4d), not part of the shadow staleness: a plain orbit or zoom of
# a 4D scene changes nothing 4D and pays no rebuild.
MODE = "live"


class Viewer:
    """An interactive window over one scene: left-drag orbits the scene's
    bounding-box center, the wheel zooms, and every frame rasterizes
    through the same Raster path as render_rgba.  Capsules (bonds, the
    cell outline) ride along as analytic overlays -- exact spherocylinders,
    no physics, no dispatch.

    A 4D scene adds a SECOND navigation surface: with `hyper` bound (the
    scene's `rotate`, `(rotation, exact) -> (soup, occ, S, sprites,
    capsules)`) SHIFT-drag turns the fourth dimension through this
    Viewer's own `Turntable4D` (`.turn4d`) instead of orbiting -- the
    3D camera never moves while the projection does.  `corners` (an
    (8, 3) array) overrides the framing extents, so a 4D scene frames
    once on its projection-invariant bounding cube and no turn ever
    needs a re-frame.  Both stay duck-typed on purpose: no scene class
    is imported here, the Viewer takes callables and arrays.

    `tick` (None until a window binds one) is called at the START of
    every draw, before anything else.  It is the trajectory player's one
    hook: a canvas never runs two draws at once, so whatever the tick
    loads is on screen no later than the draw it started, and the frame
    can never change while a draw is still in flight (gui.player).

    `overlays` (gui.Overlay objects, also `set_overlays`) are 2D panels
    composited over the finished image after every 3D pass: their boxes
    are fractions of the render window, their content rasterizes lazily
    at the panel's pixel size at draw time, and they follow resizes.
    """

    @staticmethod
    def _check_scene(soup, sprites):
        """The Viewer needs something to draw: soup triangles or sprites."""
        n_sprites = 0 if sprites is None else len(sprites)
        if not len(soup) and not n_sprites:
            raise ValueError("empty scene: no bodies to view")

    def _raster(self, soup, occ, S, *, sprites=None, capsules=None,
                edges=None, pixels=None):
        """The Raster for one scene's buffers at this Viewer's fixed
        shading constants; `pixels` builds the spheres' PixelScene at the
        CURRENT camera-locked key light."""
        n_sprites = 0 if sprites is None else len(sprites)
        raster = Raster(
            soup, occ, S, light_scale=self._light_scale, sky=self._sky,
            edges=edges, device=self.device,
            sprites=sprites if n_sprites else None,
            capsules=capsules if self._outline else None,
            pixel=pixels(key_light_dir(self.cam.view())) if pixels else None,
        )

        self._capsules = capsules
        return raster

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
        fourd=None,
        overlays=None,
        device=None,
    ):
        self.device = device = device or get_device()
        self._check_scene(soup, sprites)
        # the 4D binding as ONE record (see _fourd): the scene's rotate,
        # the rotation it was BUILT at (the turntable syncs to it -- a
        # pre-turned scene must not jump), and its framing cube
        self._hyper, rotation, self._corners = self._fourd(fourd)
        # the camera orbits the SCENE's bounding-box center (off-center
        # scenes, e.g. the FCC block in [0, 7]^3, frame centered): park the
        # image plane in front of the whole scene -- the soup vertices, the
        # sprite centers (grown by their radii) and the capsules' endpoints
        # (grown by their radius) carry the extent
        corners, center, diag = self._extent(soup, sprites, capsules)
        self.cam = OrbitCamera(
            vfov=1.0,
            dist=2.0 * diag,
            az=az,
            el=el,
            center=center,  # orbit and frame the SCENE, not the origin
        )
        self._shadows = shadows
        self._pixels = pixels  # -> PixelScene at the light (sphere scenes)
        self._outline = True
        # the secondary turntable lives HERE, not in the scene: it survives
        # every scene swap (MainWindow builds the new scene at its rotation,
        # like az/el survive a file load), and no `fourd` leaves this Viewer
        # a plain 3D one -- Shift is not a modifier there
        self.turn4d = Turntable4D() if self._hyper is not None else None
        if self.turn4d is not None:
            self._sync_turn4d(rotation)
        self._turned4d = False  # a turn waits for its settle: the poll token
        self._edges = (edges is not None, edge_width)
        self._edge_tmpl = edges  # the ink's template (set_scene rebuilds)
        self._light_scale, self._sky = light_scale, sky
        self.raster = self._raster(soup, occ, S, sprites=sprites,
                                   capsules=capsules, edges=edges,
                                   pixels=pixels)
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
        self.tick = None  # the draw-start hook (a trajectory player)
        # the 2D panels over the render (gui.Overlay): rasterized lazily
        # at draw time, since their boxes are fractions of the target
        self._overlays = list(overlays) if overlays else []
        self._ov_view = None  # the view state follow_view panels rendered at
        self.on_overlays_changed = None  # the mount's refresh hook
        canvas.add_event_handler(self._resized, "resize")
        canvas.request_draw(self._draw)

    @staticmethod
    def _fourd(fourd):
        """`fourd` unpacked: (rotate, rotation, corners), each None for a
        3D window.  The record keeps the Viewer's contract -- a callable and
        arrays -- while ONE keyword (rather than three parallel optionals)
        carries the one 4D shape the scene classes have."""
        if fourd is None:
            return None, None, None
        try:
            rotate, rotation, corners = fourd
        except (TypeError, ValueError):
            raise TypeError(
                f"fourd needs (rotate, rotation, corners), got {fourd!r}"
            ) from None
        if rotate is None:
            raise ValueError("fourd needs the scene's rotate callable")
        corners = None if corners is None else np.asarray(corners, np.float64)
        return rotate, rotation, corners

    def _extent(self, soup, sprites, capsules):
        """(corners, center, diag) for the framing and the depth bracket:
        scene_bounds' own box, or the framing override -- a 4D scene's
        rotation-invariant cube, whose OWN center and diagonal then place
        the eye and the zoom-to-box fit (the initial projection's can be
        much smaller than a turned one; taking them from the cube makes
        the fit and the clipping bracket rotation-proof)."""
        corners, center, diag, _, _ = scene_bounds(
            soup["p"] if len(soup) else None, sprites, capsules
        )
        if self._corners is None:
            return corners, center, diag
        lo, hi = self._corners.min(0), self._corners.max(0)
        return self._corners, 0.5 * (lo + hi), float(np.linalg.norm(hi - lo))

    def _sync_turn4d(self, rotation) -> None:
        """Point the turntable at the rotation the bound scene was BUILT
        at (None resets it to the identity view): a pre-turned scene -- a
        load carrying the old vantage, a view_gsd(rotation=...) -- hands
        its rotation over, so the first SHIFT-drag composes onto what is
        on screen instead of jumping in from a stale turn."""
        if rotation is None:
            self.turn4d.reset()
        else:
            self.turn4d.rotation = rotation

    def _frame(self, corners, aspect):
        """zoomToBox's ortho rule from the scene box's view-space extents
        (ittyon.fit_vfov; `aspect` is the canvas' width/height)."""
        view = self.cam.view()
        c = corners @ view[:3, :3].T + view[:3, 3]
        return fit_vfov(
            float(np.ptp(c[:, 0])), float(np.ptp(c[:, 1])), 1.0 / aspect
        )

    def _draw(self):
        if self.tick is not None:
            # FIRST: a bound player may swap the scene here, at the start
            # of a draw that then presents it -- never between draws, and
            # never while an earlier draw is still in flight
            self.tick()
        moving = time.perf_counter() - self._nav_time <= SETTLE
        light = key_light_dir(self.cam.view())
        # the 2D panels FIRST: a view that moved re-rasterizes them HERE,
        # before the 3D refresh below spends its time (a 4D settle costs
        # seconds), so a follow_view card never trails the render -- it
        # already shows the vantage the render is about to produce
        w, h = self.canvas.get_physical_size()
        self._follow_overlays()
        records = overlay_records(self._overlays, w, h)
        # the settle refresh (stopped + something pending): a 4D turn
        # rides the same gate as freeze-mode's shadows
        settle = not moving and (self._stale or self._turned4d)
        refresh = (MODE == "live" and moving) or settle
        if settle and self._hyper is not None:
            # the exact reprojection at the current turn, FIRST -- so the
            # pixel refresh below builds and binds the fresh PixelScene at
            # this light (a draw between the two would composite stale
            # per-pixel tables).  A settle with NO turn (a plain orbit or
            # zoom of a 4D scene) is a no-op inside `rotate` (the
            # same-rotation early-out), so the route can always re-sync --
            # which is also what refreshes a scene just swapped in
            self.set_buffers(*self._hyper(self.turn4d.rotation, exact=True))
            self._turned4d = False
        if refresh and self._shadows is not None:
            self.raster.set_shadows(self._shadows(light))
        if refresh and self._pixels is not None:
            # the spheres shade per pixel under the turning key light: the
            # PixelScene's light-dependent tables follow the camera
            self.raster.set_pixel(self._pixels(light))
        if refresh:
            self._stale = False
        if self._stale or self._turned4d:
            # a refresh still pends -- freeze mode before the settle, or a
            # 4D turn under "live" (its exact refresh only runs at settle):
            # poll again next frame
            self.canvas.request_draw()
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
            overlays=records,
        )

    @property
    def overlays(self) -> tuple:
        """The mounted 2D panels (gui.Overlay), top to bottom of the
        composite order: the LAST one draws on top."""
        return tuple(self._overlays)

    def set_overlays(self, overlays) -> None:
        """Replace the mounted panels (an iterable of gui.Overlay); the
        next draw rasterizes the visible ones at their boxes' pixel size.
        `on_overlays_changed` (if a window bound one) hears the swap, so
        a mounted manager tile can rebuild its rows."""
        self._overlays = list(overlays) if overlays else []
        self._ov_view = None  # report the view to the panels afresh
        if self.on_overlays_changed is not None:
            self.on_overlays_changed()
        self.canvas.request_draw()

    def _resized(self, _event):
        # a panel's box is a fraction: the next draw re-rasterizes it at
        # the new pixel size on its own (the record's size check)
        self.canvas.request_draw()

    @property
    def settled(self) -> bool:
        """True when no navigation is in progress -- the settle clock ran
        out.  The gate the window's own expensive refreshes wait for, and
        the one a pending exact frame rebuild waits for too (a rebuild
        that costs seconds never lands mid-drag)."""
        return time.perf_counter() - self._nav_time > SETTLE

    def _follow_overlays(self):
        """follow_view panels at the CURRENT view, called at the start of
        every draw: when the camera or (on a 4D window) the turn moved
        since they last rasterized, each goes stale -- the records built
        right after re-rasterize them BEFORE the 3D refresh runs, so a
        following card shows the vantage the render is about to produce,
        never the one before it -- and reads the new state: the camera as
        `.view`, the turn as `.rotation` (None off a 4D window).  A no-op
        while the view stands still, so settled windows draw nothing
        extra."""
        if not any(ov.follow_view for ov in self._overlays):
            return
        rotation = self.turn4d.rotation if self.turn4d is not None else None
        view = self.cam.view()
        state = (
            view.tobytes(),
            self.cam.vfov,
            None if rotation is None
            else rotation.q_l.tobytes() + rotation.q_r.tobytes(),
        )
        if state == self._ov_view:
            return
        self._ov_view = state
        for ov in self._overlays:
            if ov.follow_view:
                ov.view = (view.copy(), self.cam.vfov)
                ov.rotation = rotation
                ov.mark_stale()

    @property
    def outline(self) -> bool:
        return self._outline

    def set_outline(self, on: bool) -> None:
        """Show or hide the scene's capsules."""
        on = bool(on)
        if on == self._outline:
            return
        self._outline = on
        capsules = self._capsules if on else None
        self.raster.set_capsules(_NO_CAPSULES if capsules is None else capsules)
        self.canvas.request_draw()

    @property
    def light(self):
        """The camera-locked key light at the current camera (what _draw
        shades with; OVITO's headlight turns with the view)."""
        return key_light_dir(self.cam.view())

    def set_buffers(self, soup=None, occ=None, S=None, sprites=None,
                    capsules=None, pixel=None):
        """Swap scene buffers in place: no new Raster, no pipeline or
        attachment churn -- the sidebar tiles' live-update path, and the
        4D drag path's own event-driven feedback (the `hyper` callable
        returns this tuple, positionally).  `soup` must hold the same
        vertex count (per-type opacity edits do), `occ`/`S` the matching
        shading arrays, `sprites` the sphere sprites, `capsules` the
        capsule array at ANY count (adding or removing bonds live; an
        empty array removes them -- set_capsules rewrites one buffer);
        any argument may be None to keep the current one (a 4D turn
        passes None for the three it does not carry); `pixel` swaps the
        spheres' per-pixel tables (the opacity edit's rebuilt PixelScene
        -- the tiles never reach through to the Raster).  The next frame
        draws the new buffers."""
        if soup is not None:
            self.raster.set_soup(soup)
        if occ is not None:
            self.raster.set_occ(occ)
        if S is not None:
            self.raster.set_shadows(S)
        if sprites is not None:
            self.raster.set_sprites(sprites)
        if capsules is not None:
            self._capsules = capsules
            if self._outline:
                self.raster.set_capsules(capsules)
        if pixel is not None:
            self.raster.set_pixel(pixel)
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
        reframe=True,
        refresh=True,
        fourd=None,
    ):
        """Swap the WHOLE scene: a new Raster at the new buffers -- any
        vertex count, unlike `set_buffers`, which may only rewrite the
        current one's contents.  The camera keeps its vantage (az/el) and
        by default is re-framed on the new extent (center, distance,
        vfov), so pass `occ`/`S` at the CURRENT light (the re-frame does
        not turn it); `reframe=False` keeps the framing too -- for edit
        rebuilds of the SAME data, and for trajectory playback, where a
        per-frame re-frame would jitter the camera.  `shadows`/`pixels`
        re-bind to the new scene, `capsules` swaps the analytic overlay
        (no physics), and one defensive shadow refresh still runs at the
        next frame unless `refresh=False` -- the playback setting: a
        played frame is computed at the current light already, so the
        defensive dispatch would only repeat it.
        `fourd` re-binds the 4D path exactly like `shadows` -- the
        constructor's own record, (rotate, rotation, corners); None
        UNBINDS it, degrading the window to plain 3D, and the Viewer
        keeps its `turn4d` across the swap.  A pre-turned scene must hand
        its rotation over (None resets -- otherwise it is snapped to the
        turntable's at the next settle, a visible turn).  The settle
        route makes the defensive refresh free: a bound 4D window
        re-syncs at every settle, and `Scene4D.rotate` returns early at
        the same rotation.  `edges` re-binds the ink exactly like the
        constructor (a Facets turns it on for that template, None turns
        it off); `edge_width` overrides the width.  The next frame draws
        the new scene."""
        self._check_scene(soup, sprites)
        self._shadows = shadows
        self._pixels = pixels
        self._hyper, rotation, self._corners = self._fourd(fourd)
        if self._hyper is not None and self.turn4d is None:
            self.turn4d = Turntable4D()  # the turn state survives the swap
        if self.turn4d is not None:
            self._sync_turn4d(rotation)
        self._turned4d = False  # the settle route re-syncs any 4D swap
        self._edge_tmpl = edges
        width = self._edges[1] if edge_width is None else edge_width
        self._edges = (edges is not None, width)
        corners, center, diag = self._extent(soup, sprites, capsules)
        if reframe:
            self.cam.center, self.cam.dist = center, 2.0 * diag
        self.raster = self._raster(soup, occ, S, sprites=sprites,
                                   capsules=capsules, edges=edges,
                                   pixels=pixels)
        if reframe:
            cw, ch = self.canvas.get_logical_size()
            self.cam.vfov = self._frame(corners, cw / ch if ch else 1.0)
        self._stale = shadows is not None and refresh  # one defensive refresh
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
            dx, dy = ev["x"] - self._last[0], ev["y"] - self._last[1]
            self._last = (ev["x"], ev["y"])
            # every event re-decides, so Shift can be pressed and released
            # mid-drag; on a 3D scene (no hyper bound) Shift is not a
            # modifier and the plain orbit runs
            if self._hyper is not None and "Shift" in (ev.get("modifiers") or ()):
                # SHIFT-drag turns the FOURTH dimension: one screen-anchored
                # w-plane increment onto the turntable, then the cheap drag
                # buffers right away (event-driven feedback -- the exact
                # refresh waits for the settle, see _draw)
                self.turn4d.drag(dx, dy, height, self.cam.view())
                self._turned4d = True  # the exact refresh waits for settle
                self.set_buffers(*self._hyper(self.turn4d.rotation, exact=False))
            else:
                self.cam.drag(dx, dy, height)
            self._navigated()
        elif kind == "pointer_up":
            self._dragging = False
        elif kind == "wheel":
            self.cam.wheel(ev["dy"])
            self._navigated()

    def _navigated(self):
        # static shadows (shadows=None) never need a refresh, but the view
        # itself always does.  A 4D TURN does not mark anything stale: it
        # pends on _turned4d (set by the drag itself), so an orbit or zoom
        # of a 4D scene refreshes only what actually changed
        self._nav_time = time.perf_counter()
        self._stale = self._shadows is not None
        self.canvas.request_draw()


class MainWindow(wx.Frame):
    """The full interactive window: the render canvas on the left, the
    tile sidebar on the right -- two separate windows in one frame, so
    the canvas keeps its own event surface (orbit/zoom) and the sidebar
    its own widgets, and neither sees the other's input.  Under both runs
    the transport bar (`gui.player.FrameBar` over `gui.player.Player`),
    in view exactly when the loaded trajectory holds more than one frame:
    play/pause, one-frame steps, a scrub slider and a frame-number entry
    (type a number, Enter jumps), with SPACE toggling
    playback and LEFT/RIGHT stepping one frame wherever the focus sits
    (a text entry keeps its own keys).  The bar's clock is the draw
    loop: a frame loads at the START of a draw and never between draws,
    so a slow frame holds the counter until its draw is complete.

    `scene` (gui.scene.Scene) supplies the buffers and dispatches;
    `tiles` picks the sidebar's content: None installs the standard set
    (GSD, Render, Cell, Overlays, and Statepoint), a list of Tile objects
    is mounted as given, an empty list leaves just the pair below.  In
    EVERY case the Expression Selection / Modify Property pair rides
    along too (appended when the list omits it -- the standing
    select-then-edit pipeline; remove it from the sidebar to opt out).
    `frame` (optional) is the `gui.gsd.GSDFrame` the scene was built from
    -- the loaded frame the expression cells and edits read (view_gsd
    passes it; a scene with no GSD data behind it leaves those tiles
    waiting for a file). A signac statepoint beside the trajectory can
    be displayed as an overlay.
    `sidebar_width` is pixels, or None (default)
    for the font-derived width (30 monospace characters,
    gui.sidebar.WIDTH_CHARS).  Extra keyword arguments go to the Viewer
    (az, el, max_fps, sky, ...).  Public and ready for custom tiles:
    `viewer`, `scene`, `sidebar`, `canvas`, `player`, `bar`."""

    def __init__(
        self,
        scene,
        tiles=None,
        *,
        frame=None,
        title="ittyon",
        size=(1180, 720),
        sidebar_width=None,
        **viewer_kwargs,
    ):
        ensure_app()  # a frame needs an application that STAYS referenced
        super().__init__(None, title=title, size=size)
        self.scene = scene
        # the loaded GSD frame and the per-body edit state (None until a
        # GSDFrame arrives: the expression/modify tiles wait for it)
        self._frame = None
        self.edits = SceneEdits(len(scene.pos)) if frame is not None else None
        self._highlight = False
        if frame is not None:
            self._frame = frame
        self.sidebar = Sidebar(self, width=sidebar_width)
        from rendercanvas.wx import RenderWidget  # the embeddable canvas

        sw = self.sidebar.GetMinSize().width  # the font-derived default or
        self.canvas = RenderWidget(  # the caller's pixels
            self,
            size=(size[0] - sw, size[1]),
            max_fps=viewer_kwargs.get("max_fps", 60.0),
        )
        # the trajectory player under the canvas row: its counter starts
        # at the loaded frame, and the bar stays hidden until a
        # multi-frame trajectory is in the window
        self.player = Player(
            1 if self._frame is None else self._frame.n_frames,
            frame=0 if self._frame is None else self._frame.frame,
        )
        # the frame player's two-phase state: the frame whose exact
        # rebuild pends behind an instant preview, when the last frame
        # changed, and how long the last exact rebuild took (the choice
        # between exact-per-frame and preview-while-playing)
        self._pending_exact = None
        self._frame_time = 0.0
        self._build_secs = 0.0
        self.bar = FrameBar(self, self.player, self._player_changed)
        row = wx.BoxSizer(wx.HORIZONTAL)
        row.Add(self.canvas, 1, wx.EXPAND)
        row.Add(self.sidebar, 0, wx.EXPAND)
        col = wx.BoxSizer(wx.VERTICAL)
        col.Add(row, 1, wx.EXPAND)
        col.Add(self.bar, 0, wx.EXPAND)
        self.SetSizer(col)
        self.Show()  # real widget sizes before the Viewer frames the scene
        self.Layout()  # the bar's row settles now: the canvas' size is real
        az, el = viewer_kwargs.get("az", AZ0), viewer_kwargs.get("el", EL0)
        soup, occ, S, sprites = _viewer_buffers(scene, az, el)
        # the scene's ink defaults, overridable like any Viewer keyword
        viewer_kwargs.setdefault("edges", scene.edge_template)
        viewer_kwargs.setdefault("edge_width", scene.edge_width)
        viewer_kwargs.setdefault(
            "capsules", scene.capsules if len(scene.capsules) else None
        )
        # a 4D scene binds the secondary turntable (its `rotate`) and frames
        # on its projection-invariant cube -- duck-typed on purpose: this
        # module imports no scene class, the Viewer takes callables and
        # arrays.  A 3D scene binds neither: the window is plain 3D.
        if getattr(scene, "rotate", None) is not None:
            # (rotate, rotation, corners): the turntable starts at the
            # scene's OWN rotation, so a pre-turned scene (a load carrying
            # the vantage, view_gsd(rotation=...)) never jumps
            viewer_kwargs.setdefault(
                "fourd", (scene.rotate, scene.rotation, scene.frame_corners())
            )
        self.viewer = Viewer(
            soup,
            occ,
            S,
            shadows=scene.shadows,
            pixels=scene.pixel,
            sprites=sprites,
            canvas=self.canvas,
            **viewer_kwargs,
        )
        # the player's clock IS the draw loop: the tick runs first in every
        # draw, so a frame can only change once the previous draw finished
        self.viewer.tick = self._play_tick
        # the overlay manager follows panel swaps; the panels themselves
        # rasterize inside each draw (their boxes are fractions of it)
        self.viewer.on_overlays_changed = self._sync_overlay_tile
        self._statepoint = None
        with contextlib.suppress(ImportError):
            self._statepoint = statepoint_overlay(visible=False)
        if self._statepoint is not None:
            self.viewer.set_overlays([*self.viewer.overlays, self._statepoint])
        if frame is not None:
            self._load_statepoint(frame.path)
        self._sync_bar()
        self._install(tiles)
        self.Bind(wx.EVT_CLOSE, self._on_close)
        self.Bind(wx.EVT_CHAR_HOOK, self._on_key)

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
        teardown.  Whatever the list holds, the Expression Selection /
        Modify Property pair rides in EVERY window with a sidebar (the
        standing select-then-edit pipeline) -- appended when the caller's
        tiles omit it, never duplicated; remove it from the sidebar to
        opt a window out."""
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
        for tile in self._missing_pair(tiles):
            self.sidebar.add(tile)

    def _missing_pair(self, tiles):
        """The select/edit tiles `tiles` omits (in mount order): the pair
        every window carries unless the caller brought their own."""
        pair = []
        if not any(isinstance(t, ExpressionSelectionTile) for t in tiles):
            pair.append(ExpressionSelectionTile(
                self._run_cell, self._on_select, self._on_highlight))
        if not any(isinstance(t, ModifyPropertyTile) for t in tiles):
            pair.append(ModifyPropertyTile(self._on_modify, self._on_reset_edits))
        return pair

    def default_tiles(self):
        """The standard sidebar controls for this window."""
        from .gsd import GSDTile  # late: gsd imports this module

        return [
            GSDTile(self._load_gsd, title="GSD"),
            RenderTile(
                self._render_png,
                title="Render",
                filename=self._render_stem,
            ),
            CheckTile("outline", self.viewer.set_outline, checked=True, title="Cell"),
            OverlayTile(self.viewer, self._wake, title="Overlays"),
            StatepointTile(self._statepoint, self._wake, title="Statepoint"),
        ]

    def _render_png(self, w, h):
        return self.scene.render(
            self.viewer.cam.view(), self.viewer.cam.vfov, w, h,
            overlays=overlay_records(self.viewer.overlays, w, h),
            capsules=None if self.viewer.outline else _NO_CAPSULES,
        )

    def _render_stem(self) -> str:
        turn = getattr(self.scene, "rotation", None)
        if turn is None:
            return "ittyon"
        axis = turn.inverted().rotate((1.0, 0.0, 0.0, 0.0))
        return "ittyon_" + "_".join(f"{v:.3f}".replace("-0.000", "0.000") for v in axis)

    # ------------------------------------------------------------ the loads
    def load(self, scene, *, title=None, reframe=True, refresh=True):
        """Swap `scene` into the LIVE window: the Viewer gets a new Raster
        (any vertex count), the camera keeps its vantage and (unless
        `reframe=False`) re-frames on the new extent -- no window is
        closed, the canvas keeps its event surface.  A 4D scene re-binds
        the turntable path (`hyper`) and frames on its own corners; a 3D
        one unbinds both, so the same window degrades to plain 3D (the
        GSD tile can load either).  `title` (optional) renames the frame,
        e.g. to the loaded file's name.  `reframe=False` and
        `refresh=False` are the playback settings: a played frame keeps
        the framing (no per-frame camera jitter) and skips the defensive
        shadow refresh (its buffers were computed at the current light).
        The sidebar's tiles read this window's scene/viewer dynamically,
        so every mounted tile follows the swap."""
        light = self.viewer.light  # az/el survive the re-frame, so the
        occ, S = scene.compute(light)  # buffers are computed at the light
        sprites = scene.sprites()  # the set_scene call re-frames under
        rotate = getattr(scene, "rotate", None)  # a 4D scene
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
            reframe=reframe,
            refresh=refresh,
            fourd=(
                (rotate, scene.rotation, scene.frame_corners())
                if rotate is not None else None
            ),
        )
        self.scene = scene
        if title is not None:
            self.SetTitle(str(title))

    def _rotation_for(self, frame):
        """The vantage a NEW scene of `frame` is built at: the window's
        current one, carried only between frames of the same dimension (a
        3D frame has nothing to turn, and scene_from refuses one)."""
        return getattr(self.scene, "rotation", None) if frame.is4d else None

    def _load_gsd(self, frame, *, reframe=True, refresh=True):
        """The GSDTile's callback: a GSDFrame -> the Scene it describes
        swapped into the live window, the file's name in the title bar.
        The frame becomes the LOADED frame and the whole pipeline re-runs
        on it: the cell (already live) re-selects, the LIVE edits
        re-derive onto that selection (their values survive the file --
        the pipeline is the same, the data under it is new), and one
        scene build carries both.  The player counter snaps to the loaded
        frame (`Player.reset`), so every load path -- a file open, a
        played step, a scrub -- leaves one truth.  A PLAYED frame passes
        `reframe=False, refresh=False`: the camera holds (no per-frame
        jitter) and the buffers were already computed at the current
        light."""
        from .gsd import GSDTile, scene_from  # late: gsd imports this module

        self._frame = frame
        live = dict(self.edits.live) if self.edits is not None else {}
        self.edits = SceneEdits(len(frame.pos))
        self.edits.live = live
        mask, self._highlight = None, False
        for tile in self.sidebar.tiles:
            if isinstance(tile, ExpressionSelectionTile):
                mask = tile.evaluate_current()  # the cell, re-run silently
                self._highlight = tile.highlight and mask is not None
            elif isinstance(tile, ModifyPropertyTile):
                tile.say(self.edits.summary())
        if mask is None:
            self.edits.clear_selection()  # a failed cell edits nothing
        else:
            self.edits.select(mask)  # re-derives the live ops
        self.load(
            scene_from(
                frame,
                device=self.scene.device,
                # the 4D vantage survives a file load exactly like az/el
                rotation=self._rotation_for(frame),
                **self.edits.scene_kwargs(),
            ),
            title=frame.path.name,
            reframe=reframe,
            refresh=refresh,
        )
        self._apply_tint()
        if refresh:  # exact playback rebuilds pass refresh=False
            self._load_statepoint(frame.path)
        self.player.reset(frame.n_frames, frame.frame)
        for tile in self.sidebar.tiles:  # the tile's two lines follow
            if isinstance(tile, GSDTile):
                tile.show(frame)
        self._sync_bar()
        # this WAS the exact rebuild: nothing cheaper pends behind it
        self._pending_exact = None
        self._frame_time = time.perf_counter()
        for ov in self.viewer.overlays:  # captions follow the frames
            if ov.follow_frames:
                ov.frame_changed(frame)

    def _load_statepoint(self, path):
        card = getattr(self, "_statepoint", None)
        if card is None:
            return
        card.state.load(read_statepoint(path))
        card.visible = card.state.statepoint is not None
        card.mark_stale()
        for tile in self.sidebar.tiles:
            if isinstance(tile, (StatepointTile, OverlayTile)):
                tile.sync()
        self._wake()

    # ---------------------------------------------------- the frame player
    def _player_changed(self):
        """A transport command ran (button, slider, key): wake the draw
        loop.  The command only QUEUED a frame -- the frame itself loads
        at the start of the next draw, never between draws."""
        self._wake()

    def _wake(self):
        """One draw, please: every idle-side edit (a transport command, an
        overlay edit) schedules the draw that applies it."""
        self.canvas.request_draw()

    def _sync_overlay_tile(self):
        """The viewer's overlay list changed (set_overlays): the manager
        tile rebuilds its rows."""
        for tile in self.sidebar.tiles:
            if isinstance(tile, OverlayTile):
                tile.sync()

    def _toggle_play(self):
        """SPACE (and the bar's middle button): flip playback."""
        if self.player.n_frames > 1:
            self.player.toggle()
            self.bar.sync()
            self._player_changed()

    def _step_frame(self, delta):
        """LEFT/RIGHT (and the bar's step buttons): queue one frame in
        `delta`'s direction (clipped at the ends)."""
        if self.player.n_frames > 1:
            self.player.step(delta)
            self.bar.sync()
            self._player_changed()

    def _play_tick(self):
        """The Viewer's draw hook (first thing in every draw): the ONE
        place the loaded frame may change, in two phases.  The INSTANT
        phase swaps the new frame's display buffers over the current
        shading (`_show_frame`: a buffer rewrite, no physics) so a step,
        a scrub or a played frame is on screen in the very draw that
        asked for it.  The EXACT phase rebuilds the whole scene --
        compute, PixelScene, the standing pipeline -- once the changing
        settles (0.15 s of quiet, navigation included), and while
        PLAYING whenever the last rebuild kept up with the rate: fast
        scenes stay exact frame to frame, a dense 4D projection whose
        rebuild costs seconds plays as instant previews and goes exact
        when it pauses.  Nothing is ever read, built or queued ahead of
        the screen -- the counter advances on the draw loop's clock."""
        if self._frame is None:
            return
        target = self.player.due_target()
        if target is not None and target != self._frame.frame:
            from .gsd import read_frame  # late: gsd imports this module

            try:
                # four_d carried from the loaded frame: a 4D file stays 4D
                # at any frame, even one whose charge chunk is all zeros
                g = read_frame(
                    self._frame.path, target, four_d=self._frame.is4d
                )
            except Exception as e:  # a bad read is content, not a crash
                self._frame_failed(e)
                return
            if self.player.playing and self._build_secs <= max(
                self.player.interval, 2.0 * SETTLE
            ):  # the rebuild keeps up with the rate: exact, per frame
                self._load_exact(g)
            else:  # the instant preview; the exact rebuild pends
                self._show_frame(g)
        if self.player.playing or self._pending_exact is not None:
            self.canvas.request_draw()  # the loop stays alive / polls on
        if (
            self._pending_exact is not None
            and self.viewer.settled
            and time.perf_counter() - self._frame_time > SETTLE
        ):
            g, self._pending_exact = self._pending_exact, None
            self._load_exact(g)

    def _load_exact(self, frame):
        """The exact half of a frame change: the full `_load_gsd` rebuild,
        timed (the measurement chooses exact-or-preview while playing)
        and failure-safe."""
        t0 = time.perf_counter()
        try:
            self._load_gsd(frame, reframe=False, refresh=False)
        except Exception as e:  # a bad frame is content, not a crash
            self._pending_exact = None
            self._frame_failed(e)
            return
        self._build_secs = time.perf_counter() - t0

    def _frame_failed(self, error):
        """A frame that cannot be read or built: playback pauses, the
        counter re-syncs to whatever the screen holds (it must never run
        on from a frame the screen missed), the reason is RUNG and shown
        on the transport bar (a refused jump otherwise reads as the bar
        ignoring you -- the classic case is a trajectory whose FIRST
        frame is empty, a delta-encoding artifact some writers leave),
        and the full text lands on the GSD tile's status line."""
        self.player.pause()
        self.player.reset(self._frame.n_frames, self._frame.frame)
        self.bar.sync()
        self.bar.error(str(error))
        with contextlib.suppress(Exception):  # a bellless embed still works
            wx.Bell()  # instant feedback: the jump was refused
        self._say_gsd(str(error))

    def _show_frame(self, frame):
        """The instant half of a frame change: the new frame's DISPLAY
        buffers swapped in place -- positions, sprites, the cell outline
        -- over the CURRENT shading, possible because a trajectory's
        frames share their counts: one buffer rewrite, no pipeline churn,
        no physics.  The AO/shadow tables stay from the frame before it
        (the 4D drag's own preview semantics: the geometry moves now,
        the physics catches up), and the exact rebuild pends on
        `_pending_exact` for the settle.  A frame whose counts moved
        (nothing cheap about it) takes the exact rebuild at once."""
        from .gsd import GSDTile, scene_from  # late: gsd imports this module

        try:
            scene = scene_from(
                frame,
                device=self.scene.device,
                rotation=self._rotation_for(frame),
                **self.edits.scene_kwargs(),
            )
            mask = self.edits.selection if self.edits is not None else None
            if self._highlight and mask is not None and mask.any():
                scene.set_tint(mask)  # the highlight survives the preview
            soup, sprites = scene.soup(), scene.sprites()
            same = (
                len(soup) == len(self.scene.soup())
                and len(sprites) == len(self.scene.sprites())
            )
        except Exception as e:  # nothing cheap about this frame
            self._frame_failed(e)
            return
        if not same:
            self._load_exact(frame)
            return
        self.viewer.set_buffers(
            soup=soup,
            sprites=sprites if len(sprites) else None,
            capsules=scene.capsules if len(scene.capsules) else None,
        )
        self._frame = frame
        self._frame_time = time.perf_counter()
        self._pending_exact = frame
        self.player.reset(frame.n_frames, frame.frame)
        for tile in self.sidebar.tiles:
            if isinstance(tile, GSDTile):
                tile.show(frame)
        self._sync_bar()
        for ov in self.viewer.overlays:  # captions follow, throttled: the
            if ov.follow_frames:  # settle's unthrottled call lands the last
                ov.frame_changed(frame, throttle=0.1)

    def _sync_bar(self):
        """The transport after any load or state change: in view exactly
        when the loaded trajectory holds more than one frame, and reading
        the player back onto its widgets."""
        multi = self.player.n_frames > 1
        if multi != self.bar.IsShown():
            self.bar.Show(multi)
            self.Layout()
        self.bar.sync()

    def _say_gsd(self, message):
        """A playback error, on the GSD tile's status line -- the same
        place a failed open lands."""
        from .gsd import GSDTile  # late: gsd imports this module

        for tile in self.sidebar.tiles:
            if isinstance(tile, GSDTile):
                tile.say(message[:120])

    def _on_key(self, event):
        """SPACE plays/pauses, LEFT/RIGHT step one frame -- heard wherever
        the focus sits in the window (the hook is on the frame, so it
        runs before any child sees the key).  A text entry keeps every
        key (the expression cell, the resolution boxes, the fps spin),
        and a one-frame trajectory has nothing to play: both cases pass
        the key on.  Handled keys are consumed."""
        key = event.GetKeyCode()
        if (
            key not in (wx.WXK_SPACE, wx.WXK_LEFT, wx.WXK_RIGHT)
            or self.player.n_frames <= 1
            or self._typing(event.GetEventObject())
        ):
            event.Skip()
            return
        if key == wx.WXK_SPACE:
            self._toggle_play()
        else:
            self._step_frame(-1 if key == wx.WXK_LEFT else 1)

    # the windows whose keys are their own: text entries -- the arrows
    # move the caret and space types -- from the expression cell and the
    # resolution boxes to the fps spin (a spin is its own native control,
    # not a wx.TextEntry subclass, so it rides here by name)
    TEXT_ENTRIES = (wx.TextEntry, wx.SpinCtrl, wx.SpinCtrlDouble, wx.SearchCtrl)

    @staticmethod
    def _typing(window):
        """True when `window` (the focus) is a text entry: its keys -- and
        its arrows -- are its own, not the transport's."""
        return isinstance(window, MainWindow.TEXT_ENTRIES)

    # -------------------------------------------------- select and modify
    def _run_cell(self, code):
        """The expression tile's evaluator: run one cell of Python against
        the LOADED frame (gui.expr.evaluate; `frame`, `np`, `N` bound)."""
        if self._frame is None:
            raise ValueError("no GSD data: open a trajectory in the GSD tile")
        return evaluate(code, self._frame.gsd_frame)

    def _on_select(self, mask, highlight):
        """A cell ran (live, by hand, or Ctrl+Enter): the mask becomes the
        selection, the LIVE edits re-derive onto it (the pipeline follows
        the selection), and the highlight follows the checkbox."""
        if self.edits is None:
            return
        self.edits.select(mask)
        self._highlight = bool(highlight)
        self._push_edits()
        self._apply_tint()

    def _on_highlight(self, on):
        """The highlight checkbox alone: a display change, nothing else."""
        self._highlight = bool(on)
        self._apply_tint()

    def _apply_tint(self):
        """(Re)apply or clear the selection highlight on the current scene
        and selection: a color-column rewrite, one soup/sprite upload."""
        mask = self.edits.selection if self.edits is not None else None
        if self._highlight and mask is not None and mask.any():
            self.scene.set_tint(mask)
        else:
            self.scene.set_tint()
        sprites = self.scene.sprites()
        self.viewer.set_buffers(soup=self.scene.soup(),
                                sprites=sprites if len(sprites) else None)

    def _push_edits(self, reframe=False):
        """Push the edits to the screen: a live scale rebuilds the scene
        (each (type, scale) group its own exact template; the framing
        holds unless `reframe`), a live opacity rewrites the per-body
        alphas (one dispatch, no rebuild).  The modify tile's status line
        follows."""
        kwargs = self.edits.scene_kwargs()
        if "scales" in kwargs:
            self.load(self._rebuild_scene(), reframe=reframe)
            self._apply_tint()
        elif "body_alphas" in kwargs:
            self.scene.set_body_alphas(self.edits.alphas)
            sprites = self.scene.sprites()
            occ, S = self.scene.compute(self.viewer.light)
            # the alphas bake into the PER-PIXEL physics too: set_body_alphas
            # dropped the PixelScene, so bind the rebuilt one -- otherwise
            # the next draw would keep shading at the old opacities until
            # something navigated
            self.viewer.set_buffers(
                self.scene.soup(), occ, S,
                sprites=sprites if len(sprites) else None,
                pixel=self.scene.pixel(self.viewer.light),
            )
        for tile in self.sidebar.tiles:
            if isinstance(tile, ModifyPropertyTile):
                tile.say(self.edits.summary())

    def _rebuild_scene(self):
        """The loaded frame back through `scene_from`, carrying the edits
        (scale groups become their own exact templates; fixed opacities
        ride the per-body alphas) -- and the 4D vantage, so an
        expression-edit rebuild never rewinds the turn."""
        from .gsd import scene_from  # late: gsd imports this module

        return scene_from(
            self._frame,
            device=self.scene.device,
            # the edits rebuild the LOADED frame: the same dimension gate
            rotation=self._rotation_for(self._frame),
            **self.edits.scene_kwargs(),
        )

    def _on_modify(self, op, value):
        """The modify tile's callback -> the status line it shows: make
        (`op`, `value`) LIVE on the current selection (Apply), then push.
        From here on every selection change re-derives it."""
        if self._frame is None or self.edits is None:
            return "no GSD data: open a trajectory in the GSD tile"
        try:
            count = self.edits.apply(op, value)
        except ValueError as e:
            return str(e)
        self._push_edits()
        self._apply_tint()
        unit = "x" if op == "scale" else ""
        return f"{op} {unit}{value:g} live on {count} of {self.edits.n} bodies"

    def _on_reset_edits(self):
        """The modify tile's Reset: every live edit gone, the selection
        and the cell stay, the plain frame back."""
        if self._frame is None or self.edits is None:
            return "no GSD data: open a trajectory in the GSD tile"
        self.edits.reset()
        self.load(self._rebuild_scene())
        self._apply_tint()
        return "cleared every edit"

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
    gsd_frame=None,
    **kwargs,
):
    """Open the interactive orthographic window (rendercanvas "wx" backend)
    and run its loop until the window is closed.

    Same scene arguments as ittyon.build_soup (plus Viewer keyword
    arguments).  The window is the render canvas with the tile sidebar on
    its right (gui.Sidebar): `tiles=None` (default) installs the standard
    set of GSD, render, outline and overlay controls. Every window with a
    sidebar also carries the Expression Selection and Modify Property
    tiles (a live cell of Python selects particles as you type; Apply
    makes a fixed scale or opacity follow that selection); a list of
    gui.Tile objects is mounted as given with that pair appended, and
    `tiles=False` opens the plain view-only window, no sidebar.
    `gsd_frame` (optional) is the `gui.gsd.GSDFrame` behind the scene --
    pass it (as view_gsd does) and the expression cells have their
    `frame` binding, a multi-frame trajectory wakes the transport
    bar under the canvas (gui.player: SPACE plays/pauses, LEFT/RIGHT
    step, and the frame only ever changes at a draw's start), and a
    `signac_statepoint.json` beside the file supplies the statepoint card.
    `edges=True`
    turns on the facet-boundary ink for
    this template at `edge_width` scene units.  `capsules`
    (build_capsules' array) rides along as the analytic overlay it is:
    exact spherocylinders, no physics, framed with the scene."""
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
        soup, occ, S, sprites = _viewer_buffers(
            scene, kwargs.get("az", AZ0), kwargs.get("el", EL0)
        )
        kwargs.setdefault("edges", scene.edge_template)  # the ink defaults,
        kwargs.setdefault("edge_width", scene.edge_width)  # overridable
        Viewer(soup, occ, S, shadows=scene.shadows, pixels=scene.pixel,
               sprites=sprites,
               capsules=scene.capsules if len(scene.capsules) else None,
               **kwargs)
    else:
        MainWindow(scene, tiles=tiles, frame=gsd_frame, **kwargs)
    loop.run()
