"""The trajectory player: the pure state machine (the counter, the fps
gate, the draw-time rule), the Viewer's tick wiring on an offscreen
canvas, and the read path playback drives.  The wx widgets need a window
server and skip without one; the state machine and the gating run
everywhere.
"""

import time
from types import SimpleNamespace

import numpy as np
import pytest

wx = pytest.importorskip("wx")  # gui imports wx at package load

from gui import (  # noqa: E402
    AZ0,
    DEFAULT_FPS,
    EL0,
    OrbitCamera,
    Player,
)


class Clock:
    """A frozen clock the tests step by hand (perf_counter's domain)."""

    def __init__(self, t=1000.0):
        self.t = float(t)

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += float(dt)


# ----------------------------------------------------------- the state
def test_player_starts_clipped_and_still():
    p = Player(6, frame=3)
    assert (p.n_frames, p.frame, p.target) == (6, 3, 3)
    assert not p.playing and p.fps == DEFAULT_FPS and p.interval > 0
    assert Player(6, frame=9).frame == 5  # clipped into range
    assert Player(6, frame=-3).frame == 0
    assert Player(0, frame=2).n_frames == 1  # an empty file holds "one" frame


def test_one_frame_trajectory_cannot_play():
    p = Player(1)
    assert p.toggle() is False and p.playing is False
    p.step(1)
    assert p.due_target() == 0 and p.frame == 0  # nothing to step to
    p.playing = True
    p.reset(1, 0)  # a reset never leaves one frame playing
    assert not p.playing


def test_reset_snaps_the_counter_and_drops_the_pending():
    p = Player(6, frame=1)
    p.step(2)  # a pending command
    p.reset(6, 4)
    assert p.frame == 4 and p.target == 4
    p.playing = True
    p.reset(6, 5)
    assert p.playing  # playing survives a load while frames remain
    p.reset(1, 0)
    assert not p.playing  # ... but not a one-frame file


def test_steps_clip_at_the_ends_and_accumulate():
    p = Player(4, frame=1)
    p.step(1)
    assert p.target == 2  # pending, one draw away
    p.step(1)
    assert p.target == 3  # two clicks before a draw: two frames
    p.step(1)
    assert p.target == 3  # the last frame: a step never wraps
    p.step(-5)
    assert p.target == 0
    p.seek(99)
    assert p.target == 3
    p.seek(-1)
    assert p.target == 0


def test_fps_is_validated_and_sets_the_interval():
    p = Player(2, fps=30)
    assert p.interval == pytest.approx(1.0 / 30.0)
    p.fps = 10
    assert p.interval == pytest.approx(0.1)
    for bad in (0, -5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            p.fps = bad
    with pytest.raises(ValueError):
        Player(2, fps=0)


# ------------------------------------------------------------- the gate
def test_a_paused_player_advances_never():
    clk = Clock()
    p = Player(4, frame=0, clock=clk)
    p.step(1)
    assert p.due_target() == 1  # THE draw: the pending command consumes
    assert p.due_target() is None  # nothing new until it is loaded
    p.reset(4, 1)  # the load receipt
    clk.advance(1e6)  # time alone advances nothing while paused
    assert p.due_target() is None


def test_auto_advance_waits_for_the_interval_then_wraps():
    clk = Clock()
    p = Player(3, frame=0, fps=10, clock=clk)  # interval 0.1
    p.toggle()
    assert p.due_target() == 1  # a fresh player plays at its first draw
    p.reset(3, 1)
    assert p.due_target() is None  # the interval runs from the ADVANCE
    clk.advance(p.interval / 2)
    assert p.due_target() is None  # not due yet: the frame stays
    clk.advance(p.interval)
    assert p.due_target() == 2  # due at the next draw
    p.reset(3, 2)
    clk.advance(p.interval)
    assert p.due_target() == 0  # playing wraps at the last frame
    p.reset(3, 0)
    assert p.playing


def test_no_loop_stops_playing_at_the_last_frame():
    clk = Clock()
    p = Player(2, frame=1, fps=10, loop=False, clock=clk)
    p.toggle()
    clk.advance(p.interval)
    assert p.due_target() is None and p.playing is False


def test_the_draw_gates_a_slow_frame():
    """THE rule: the counter moves only inside a draw.  Frames that take
    0.25 s to render (the interval is 0.1 s) hold for exactly the draw:
    every draw advances exactly one frame, none is skipped, none is
    queued -- and however far the clock runs between draws, the counter
    stands still until a draw asks again."""
    clk = Clock()
    p = Player(5, frame=0, fps=10, clock=clk)
    p.toggle()
    loaded = []
    for _ in range(4):  # four draws, each 0.25 s long
        target = p.due_target()  # the tick, at this draw's start
        clk.advance(0.25)  # ... the frame loads and renders
        if target is not None:
            loaded.append(target)
            p.reset(5, target)
    assert loaded == [1, 2, 3, 4]  # one per draw: the draw IS the clock


def test_the_interval_gates_a_fast_frame():
    """The same walk the other way: draws every 0.06 s, interval 0.1 s --
    the polling draws between due times load nothing, so the fps cap
    holds even though the canvas draws faster."""
    clk = Clock()
    p = Player(6, frame=0, fps=10, clock=clk)
    p.toggle()
    loaded = []
    for _ in range(6):
        target = p.due_target()
        clk.advance(0.06)
        if target is not None:
            loaded.append(target)
            p.reset(6, target)
    assert loaded == [1, 2, 3]  # three advances in six draws


def test_a_pending_command_wins_over_the_clock():
    clk = Clock()
    p = Player(4, frame=0, fps=10, clock=clk)
    p.toggle()
    p.seek(3)  # a scrub while playing
    clk.advance(5 * p.interval)  # the auto-advance is also due
    assert p.due_target() == 3  # the user's command goes first
    p.reset(4, 3)
    clk.advance(p.interval)
    assert p.due_target() == 0  # back to the cadence, wrapping


# ------------------------------------------------- the window's key rule
def test_space_and_arrows_are_the_transport_keys():
    """The CHAR_HOOK decision, driven through the handler with no wx
    window: space toggles, the arrows step (clipped at the ends), a
    one-frame trajectory and any other key pass the event on."""
    from gui.window import MainWindow

    win = MainWindow.__new__(MainWindow)
    win.player = Player(3, frame=1)
    win.bar = SimpleNamespace(sync=lambda: None)  # no widgets: no wx window
    win.canvas = SimpleNamespace(request_draw=lambda: None)

    def key(code, window=None):
        skipped = []
        win._on_key(
            SimpleNamespace(
                GetKeyCode=lambda: code,
                GetEventObject=lambda: window,
                Skip=lambda: skipped.append(None),
            )
        )
        return skipped

    assert key(wx.WXK_SPACE) == []  # consumed: the transport is toggled
    assert win.player.playing
    assert key(wx.WXK_RIGHT) == []  # one frame forward
    assert win.player.target == 2
    assert key(wx.WXK_RIGHT) == []  # clipped at the last frame
    assert win.player.target == 2
    assert key(wx.WXK_LEFT) == []
    assert win.player.target == 1
    assert key(wx.WXK_UP) == [None]  # every other key passes through
    assert key(wx.WXK_SPACE) == []
    assert not win.player.playing
    win.player.reset(1, 0)  # nothing to play: the keys go back
    assert key(wx.WXK_SPACE) == [None]
    assert key(wx.WXK_LEFT) == [None]


def test_text_entries_keep_their_keys():
    """The typing guard's class list: the real text widgets are covered,
    the plain controls are not (isinstance against real widgets needs a
    window server -- the widget-level test below covers that)."""
    from gui.window import MainWindow

    t = MainWindow.TEXT_ENTRIES
    assert wx.TextEntry in t  # the base: TextCtrl, ComboBox inherit it
    for entry in t:
        assert issubclass(entry, t)
    for c in (wx.TextCtrl, wx.ComboBox):
        assert issubclass(c, t)
    for plain in (wx.Button, wx.Slider, wx.Panel, wx.Window):
        assert not issubclass(plain, t)


# ------------------------------------------------- the read path playback
def _write(path, frames):
    gh = pytest.importorskip("gsd.hoomd")
    with gh.open(name=str(path), mode="w") as t:
        for f in frames:
            t.append(f)
    return path


def _frame(n, shift, charge=None):
    gh = pytest.importorskip("gsd.hoomd")
    f = gh.Frame()
    f.particles.N = n
    f.particles.position = (
        np.arange(3 * n, dtype=np.float64).reshape(n, 3) * 0.25 + shift
    )
    if charge is not None:
        f.particles.charge = charge
    f.particles.orientation = np.tile((1.0, 0.0, 0.0, 0.0), (n, 1))
    f.particles.types = ["A"]
    f.particles.typeid = np.zeros(n, np.int64)
    f.particles.type_shapes = [{}]
    f.configuration.box = [8.0, 8.0, 8.0, 0.0, 0.0, 0.0]
    return f


def test_playback_reads_each_frame_and_holds_the_dimension(tmp_path):
    """The exact read _play_tick makes, over a 3D and a 4D trajectory:
    every frame index in turn, and the dimension CARRIED from the loaded
    frame -- a 4D file stays 4D at a frame whose charge chunk is all
    zeros (where the per-frame inference would flip it to 3D)."""
    pytest.importorskip("gsd.hoomd")
    from gui import read_frame, scene_from
    from gui.scene import Scene, Scene4D

    p3 = _write(
        tmp_path / "traj3d.gsd",
        [_frame(3, 0.0), _frame(3, 1.0), _frame(3, 2.0)],
    )
    g = read_frame(p3, 0)
    for k, shift in ((1, 1.0), (2, 2.0)):
        g = read_frame(g.path, k, four_d=g.is4d)  # _play_tick's read
        assert (g.frame, g.is4d) == (k, False)
        assert np.allclose(g.pos, np.arange(9).reshape(3, 3) * 0.25 + shift)
        assert isinstance(scene_from(g), Scene)

    charges = [np.array([0.5, -1.5, 2.25])] * 3 + [np.zeros(3)]
    p4 = _write(
        tmp_path / "traj4d.gsd",
        [_frame(3, float(k), charge=c) for k, c in enumerate(charges)],
    )
    g = read_frame(p4, 0)
    assert g.is4d and isinstance(scene_from(g), Scene4D)
    for k in (1, 2, 3):
        g = read_frame(g.path, k, four_d=g.is4d)
        assert (g.frame, g.is4d) == (k, True)  # frame 3 carries zero charge
        assert isinstance(scene_from(g), Scene4D)
    assert read_frame(p4, 3).is4d is False  # the carry is what holds 4D


def test_playback_keeps_the_4d_vantage_across_frames(tmp_path):
    """A stepped 4D frame rebuilds at the window's rotation -- the
    _rotation_for carry -- so playing never rewinds the turn."""
    pytest.importorskip("gsd.hoomd")
    from gui import DoubleVersor, read_frame, scene_from

    rot = DoubleVersor.simple((1.0, 0.0, 0.0), 0.5)
    p4 = _write(
        tmp_path / "vantage.gsd",
        [
            _frame(3, float(k), charge=np.array([0.5, -1.5, 2.25]))
            for k in range(3)
        ],
    )
    g = read_frame(p4, 0)
    scene = scene_from(g, rotation=rot)
    for k in (1, 2):
        g = read_frame(g.path, k, four_d=g.is4d)
        scene = scene_from(g, rotation=scene.rotation)
        assert np.allclose(scene.rotation.to_matrix(), rot.to_matrix())


# ----------------------------------------------- the tick on a real Viewer
def _bare_window(frame):
    """A MainWindow with only what _play_tick touches -- no wx window, no
    widgets: the tick's own logic runs headless."""
    from gui.window import MainWindow

    win = MainWindow.__new__(MainWindow)
    win._frame = frame
    win.player = Player(frame.n_frames, frame=frame.frame)
    win.bar = SimpleNamespace(sync=lambda: None, IsShown=lambda: True,
                              error=lambda _m: None)
    win.canvas = SimpleNamespace(request_draw=lambda: None)
    win.Layout = lambda: None
    win.sidebar = SimpleNamespace(tiles=())
    # the two-phase frame state, as __init__ leaves it
    win._pending_exact = None
    win._frame_time = 0.0
    win._build_secs = 0.0
    win._highlight = False  # no selection highlight without tiles
    win.viewer = SimpleNamespace(settled=True, overlays=())
    return win


def test_a_refused_frame_is_rung_and_explained(tmp_path, monkeypatch):
    """A trajectory whose FIRST frame is EMPTY (a delta-encoding artifact
    some writers leave -- the repo's own 4D file carries one): clicking
    the slider's start or entering frame 1 targets it, the reader refuses
    it, and the refusal must be LOUD -- paused, the counter back at the
    on-screen frame, the reason rung onto the bar and the GSD tile --
    not a silent no-op that reads as the bar ignoring you."""
    gh = pytest.importorskip("gsd.hoomd")
    from gui import read_frame

    empty = gh.Frame()  # N defaults to 0: no particles at all
    p = _write(tmp_path / "traj.gsd", [empty, _frame(3, 0.0), _frame(3, 1.0)])
    with pytest.raises(ValueError, match="no particles"):
        read_frame(p, 0)  # what the reader says about it

    win = _bare_window(read_frame(p, 1))  # the window stands at frame 1
    errors = []
    win.bar = SimpleNamespace(
        sync=lambda: None, IsShown=lambda: True,
        error=errors.append,
    )
    rung = []
    monkeypatch.setattr("gui.window.wx.Bell", lambda: rung.append(1))
    win.player.seek(0)  # the slider's very start / the box's "0"
    win._play_tick()  # the asking draw
    assert not win.player.playing
    assert win.player.frame == 1  # the counter never left the screen
    assert rung == [1]  # rung
    assert errors and "no particles" in errors[0]  # and said on the bar
    assert win._pending_exact is None  # nothing pends behind a refusal


def test_a_failed_frame_pauses_and_resyncs(tmp_path, monkeypatch):
    """A frame that cannot be READ or BUILT is content, not a crash:
    playback pauses, the counter re-syncs to what the screen holds, and
    the error lands on the GSD tile's status line."""
    pytest.importorskip("gsd.hoomd")
    from gui import read_frame
    from gui.gsd import GSDTile

    p = _write(tmp_path / "traj.gsd", [_frame(3, 0.0), _frame(3, 1.0)])
    win = _bare_window(read_frame(p, 0))
    win.player.toggle()
    monkeypatch.setattr(
        "gui.gsd.read_frame", lambda *a, **k: (_ for _ in ()).throw(
            ValueError("frame 1 is unreadable")
        )
    )
    win._play_tick()
    assert not win.player.playing  # paused, not crashed
    assert win.player.frame == 0  # the counter back at the on-screen frame

    monkeypatch.setattr("gui.gsd.read_frame", read_frame)  # the read works again
    win2 = _bare_window(read_frame(p, 0))
    win2.player.toggle()

    def half_load(frame, **_k):  # the real path sets the LOADED frame first
        win2._frame = frame
        raise ValueError("frame 1 carries a shape ittyon cannot draw")

    win2._load_gsd = half_load
    win2.sidebar = SimpleNamespace(
        tiles=(GSDTile(lambda g: None),)  # unbuilt: `say` is patched below
    )
    said = []
    monkeypatch.setattr(GSDTile, "say", lambda self, text: said.append(text))
    win2._play_tick()
    assert not win2.player.playing
    assert win2.player.frame == 1  # the load advanced _frame; the counter agrees
    assert said and "cannot draw" in said[0]


def test_a_step_previews_instantly_then_settles_exact(tmp_path):
    """The two phases of a frame change, on a bare window over a real
    trajectory and real scenes: the step's very tick swaps the new
    frame's DISPLAY buffers in place (no set_scene, no rebuild -- the
    instant pass), pends the exact rebuild, and once the changing
    settles the full `_load_gsd` runs and clears the pend."""
    pytest.importorskip("gsd.hoomd")
    from gui import read_frame, scene_from
    from gui.edit import SceneEdits

    p = _write(tmp_path / "traj.gsd", [_frame(3, 0.0), _frame(3, 1.0)])
    win = _bare_window(read_frame(p, 0))
    win.edits = SceneEdits(3)
    win.scene = scene_from(read_frame(p, 0))  # the on-screen scene
    swaps, scenes = [], []
    win.viewer = SimpleNamespace(
        settled=True,
        overlays=(),
        set_buffers=lambda **kw: swaps.append(kw),
        set_scene=lambda *a, **kw: scenes.append(a),
        light=np.eye(3) @ (0.0, 0.0, 1.0),
    )
    win._load_gsd = lambda frame, **kw: (
        scenes.append(frame),  # the exact rebuild, recorded
        setattr(win, "_pending_exact", None),
        setattr(win, "_frame", frame),
        setattr(win, "_frame_time", time.perf_counter()),
    )

    win.player.step(1)  # a paused step: the instant path
    win._play_tick()
    assert len(swaps) == 1 and not scenes  # NO rebuild: buffers only
    assert "soup" in swaps[0] or "sprites" in swaps[0]
    assert win._pending_exact is not None  # the exact half pends
    assert win._frame.frame == 1  # ... while the screen already shows it
    assert win.player.frame == 1

    win._frame_time = 0.0  # the burst went quiet (and the view settled)
    win._play_tick()
    assert scenes and win._pending_exact is None  # the exact rebuild ran
    assert not win.player.playing


def test_playing_stays_exact_while_the_rebuild_keeps_up(tmp_path):
    """While PLAYING, a rebuild that fits the rate is exact, per frame --
    no preview, no pend; the measurement comes from the last one."""
    pytest.importorskip("gsd.hoomd")
    from gui import read_frame

    p = _write(tmp_path / "traj.gsd", [_frame(3, 0.0), _frame(3, 1.0)])
    win = _bare_window(read_frame(p, 0))
    win._build_secs = 0.001  # the last rebuild was quick
    exact = []
    win._show_frame = lambda g: exact.append("preview")  # must NOT run
    win._load_gsd = lambda g, **kw: exact.append(g.frame)
    win.player.toggle()
    win._play_tick()
    assert exact == [1]  # the exact path, frame 1, no preview


def test_a_slow_rebuild_plays_previews(tmp_path):
    """... and one that cannot keep up with the rate plays as instant
    previews (the dense-4D case), the exact rebuild pending behind
    them until playback pauses."""
    pytest.importorskip("gsd.hoomd")
    from gui import read_frame

    p = _write(tmp_path / "traj.gsd", [_frame(3, 0.0), _frame(3, 1.0)])
    win = _bare_window(read_frame(p, 0))
    win._build_secs = 30.0  # seconds: no keeping up at any rate
    previews = []
    win._show_frame = lambda g: previews.append(g.frame)
    win._load_gsd = lambda g, **kw: previews.append("EXACT")  # must NOT run
    win.player.toggle()
    win._play_tick()
    assert previews == [1]  # the preview; the exact half pends


def test_a_step_lands_instantly_on_the_viewer(tmp_path, device):
    """The instant pass on a REAL Viewer, end to end: the draw a step
    asks for already shows the new frame -- set_buffers alone, the
    7 ms class, no rebuild -- the exact rebuild pends behind it, and
    the settle lands it (the shading refines)."""
    rendercanvas = pytest.importorskip("rendercanvas.offscreen")
    pytest.importorskip("gsd.hoomd")
    import ittyon
    from gui import Viewer, read_frame, scene_from
    from gui.edit import SceneEdits

    p = _write(tmp_path / "traj.gsd", [_frame(9, 0.0), _frame(9, 4.0)])
    g0 = read_frame(p, 0)
    scene0 = scene_from(g0, device=device)
    sprites = scene0.sprites()
    light = ittyon.key_light_dir(OrbitCamera(1.0, 1.0, AZ0, EL0).view())
    canvas = rendercanvas.OffscreenRenderCanvas(size=(128, 128))
    viewer = Viewer(scene0.soup(), *scene0.compute(light),
                    shadows=scene0.shadows, pixels=scene0.pixel,
                    sprites=sprites, canvas=canvas, device=device)
    canvas.draw()
    img0 = canvas.draw()
    win = _bare_window(g0)
    win.edits = SceneEdits(len(g0.pos))
    win.scene = scene0
    win.viewer = viewer
    win.canvas = canvas
    exact = []

    def load_exact(g, **_kw):  # the full rebuild, recorded
        exact.append(g.frame)
        scene = scene_from(g, device=device)
        viewer.set_scene(scene.soup(), *scene.compute(viewer.light),
                         shadows=scene.shadows, pixels=scene.pixel,
                         sprites=scene.sprites(), reframe=False,
                         refresh=False)
        win.scene = scene
        win._pending_exact = None
        win._frame_time = time.perf_counter()

    win._load_gsd = load_exact
    viewer.tick = win._play_tick
    win.player.step(1)
    img1 = canvas.draw()  # THE asking draw
    assert (img1 != img0).any()  # the new frame is already on screen
    assert exact == []  # ... without one rebuild
    assert win._pending_exact is not None
    win._frame_time = 0.0  # the burst settled, the view quiet
    canvas.draw()
    assert exact == [1]  # the exact rebuild ran
    assert win._pending_exact is None


class Harness:
    """MainWindow's playback wiring, distilled to what the Viewer sees:
    a tick the Viewer calls at every draw's start, the due frame swapped
    in place (the same set_scene a played frame takes), and the loads it
    made -- one entry per ADVANCE, never more than one per draw."""

    def __init__(self, viewer, canvas, frames, player):
        self.viewer, self.canvas = viewer, canvas
        self.frames, self.player = frames, player
        self.current = 0
        self.loads = []
        viewer.tick = self.tick

    def tick(self):
        target = self.player.due_target()
        if target is not None:
            self.current = target
            self.viewer.set_scene(
                *self.frames[target], shadows=self.shadows,
                reframe=False, refresh=False,  # the played-frame settings
            )
            self.loads.append(target)
            self.player.reset(self.player.n_frames, target)
        if self.player.playing:
            self.canvas.request_draw()  # the loop stays alive

    def shadows(self, light):
        return self.frames[self.current][2]


def test_playback_on_the_viewer_gates_every_advance_on_a_draw(rng, device):
    """The whole loop on an offscreen canvas: the tick runs first in each
    draw, so a frame that is slow to load simply holds the counter --
    exactly one advance per draw, none between draws -- and the image on
    screen follows the counter."""
    rendercanvas = pytest.importorskip("rendercanvas.offscreen")
    from conftest import prism_template, random_scene

    import ittyon
    from gui import Viewer

    fac = prism_template(5)
    colors = [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)]
    light0 = ittyon.key_light_dir(OrbitCamera(1.0, 1.0, AZ0, EL0).view())
    frames = []
    for seed in (7, 8):  # two frames of one trajectory: one template
        pos, quat, tid = random_scene(np.random.default_rng(seed), 8, fac)
        occ, S = ittyon.compute(pos, quat, fac, light0, device=device)
        frames.append((ittyon.build_soup(pos, quat, tid, fac, colors), occ, S))
    canvas = rendercanvas.OffscreenRenderCanvas(size=(128, 128))
    viewer = Viewer(frames[0][0], *frames[0][1:], canvas=canvas, device=device)
    canvas.draw()  # compile the pipelines once, outside the counting
    before = canvas.draw()  # frame 0 as the raster shows it
    player = Player(2, fps=1e6)  # the cap is irrelevant: the draw gates
    h = Harness(viewer, canvas, frames, player)
    player.toggle()
    images = []
    for _ in range(3):
        loads = len(h.loads)
        images.append(canvas.draw())  # the tick runs at this draw's start
        assert len(h.loads) == loads + 1  # ONE advance, then the draw
    assert h.loads == [1, 0, 1]  # wrapping at the two-frame end
    assert (images[0] != images[1]).any() and (images[1] != images[2]).any()
    assert (before != images[0]).any()  # frame 0 -> frame 1 moved

    player.pause()  # paused: draws still happen (navigation), loads do not
    for _ in range(2):
        loads = len(h.loads)
        canvas.draw()
        assert len(h.loads) == loads
    player.step(-1)  # a step waits for its draw, then loads there
    assert h.loads == [1, 0, 1] and player.target == 0
    canvas.draw()
    assert h.loads == [1, 0, 1, 0]


def test_playback_scene_swap_skips_the_defensive_refresh(rng, device):
    """The played frame's load path: `refresh=False` leaves nothing stale
    (the buffers were computed at the current light), while a plain swap
    still arms the one defensive shadow refresh."""
    rendercanvas = pytest.importorskip("rendercanvas.offscreen")
    from conftest import prism_template, random_scene

    import ittyon
    from gui import Viewer

    fac = prism_template(5)
    colors = [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)]
    light0 = ittyon.key_light_dir(OrbitCamera(1.0, 1.0, AZ0, EL0).view())
    frames = []
    for seed in (7, 9):
        pos, quat, tid = random_scene(np.random.default_rng(seed), 6, fac)
        occ, S = ittyon.compute(pos, quat, fac, light0, device=device)
        frames.append((ittyon.build_soup(pos, quat, tid, fac, colors), occ, S))
    canvas = rendercanvas.OffscreenRenderCanvas(size=(96, 96))
    viewer = Viewer(frames[0][0], *frames[0][1:], canvas=canvas, device=device)
    canvas.draw()
    viewer.set_scene(*frames[1], shadows=lambda l: frames[1][2],
                     reframe=False, refresh=False)
    assert viewer._stale is False  # the played frame: nothing pending
    viewer.set_scene(*frames[0], shadows=lambda l: frames[0][2],
                     reframe=False)  # a plain swap re-arms the refresh
    assert viewer._stale is True
    canvas.draw()


# ------------------------------------------------------- the bar, headless
class _Entry:
    """The frame entry, faked: text, focus, and what was written."""
    text = "1"
    focused = False

    def GetValue(self):
        return self.text

    def ChangeValue(self, text):
        self.text = text

    def HasFocus(self):
        return self.focused

    def SetSelection(self, _from, _to):
        pass


class _Slider:
    value, high = 0, 1
    sets = 0  # SetValue calls (a dragging native slider must hear none)

    def GetValue(self):
        return self.value

    def SetValue(self, value):
        self.sets += 1
        self.value = value

    def GetMax(self):
        return self.high

    def SetMax(self, high):
        self.high = high


class _Label:
    text = ""

    def GetLabel(self):
        return self.text

    def SetLabel(self, text):
        self.text = text


class _Button(_Label):
    """A glyph button, faked: its hidden label and the icon it carries."""
    bitmap = None
    swaps = 0

    def SetBitmap(self, bitmap):
        self.bitmap = bitmap
        self.swaps += 1


def _bare_bar(player, text="1"):
    """A FrameBar over fake widgets: the handlers' own logic runs with no
    window server -- the widget-level test below drives the real ones."""
    from gui.player import FrameBar

    bar = FrameBar.__new__(FrameBar)
    bar.player = player
    bar._on_change = None
    bar._slider = _Slider()
    bar._entry = _Entry()
    bar._entry.text = text
    bar._of = _Label()
    bar._play = _Button()
    bar._fps = _Label()
    bar._shown_playing = None
    bar._icons = {"play": "PLAY", "pause": "PAUSE"}  # the swapped glyphs
    bar.Layout = lambda: None
    return bar


def test_the_bar_binds_every_slider_event():
    """EVT_SLIDER alone is not portable (macOS reports it late or never),
    so the scrub binds the whole native scroll family -- the constant
    exists, names real wx events, and covers the two that matter."""
    from gui import FrameBar

    assert {"EVT_SLIDER", "EVT_SCROLL_CHANGED", "EVT_SCROLL_THUMBTRACK"} <= set(
        FrameBar.SLIDER_EVENTS
    )
    for name in FrameBar.SLIDER_EVENTS:
        assert hasattr(wx, name), name


def test_the_glyph_canvas_starts_transparent():
    """The canvas a glyph draws on: alpha everywhere zero (InitAlpha alone
    leaves it OPAQUE, and SetAlpha's int overload is per-pixel -- both
    traps this pins, with no window server needed)."""
    from gui.player import _blank_image

    img = _blank_image(8)
    assert img.GetWidth() == img.GetHeight() == 8 and img.HasAlpha()
    assert not any(img.GetAlpha())  # a bytearray of zeros, not 255s


def test_the_glyph_geometry_places_every_piece():
    """Each glyph piece lands where its unit-square geometry says: the
    play triangle right of center, the pause bars at the two sides, the
    chevrons mirrored (an open path's box is its points')."""
    from gui.player import _GLYPHS, _blank_image, _glyph_path

    px = 100  # a round scale, so the unit coordinates ARE the pixels
    try:  # a few headless builds cannot make a graphics context at all
        gc = wx.GraphicsContext.Create(_blank_image(px))
    except Exception as e:
        pytest.skip(f"no graphics context without a display: {e}")

    def place(piece):
        x, y, w, h = _glyph_path(gc, piece[1], px, piece[0] == "fill").GetBox()
        return pytest.approx((x, y, w, h))

    play, = _GLYPHS["play"]
    assert place(play) == (36, 25, 38, 50)  # leans right of center
    bar1, bar2 = _GLYPHS["pause"]
    assert place(bar1) == (30, 25, 14, 50)  # two equal bars...
    assert place(bar2) == (56, 25, 14, 50)  # ...with a gap between
    prev, = _GLYPHS["prev"]
    next_, = _GLYPHS["next"]
    chevron = (37, 22, 26, 56)  # mirrored: the same extent both ways
    assert place(prev) == chevron and place(next_) == chevron


def test_a_blank_rasterization_falls_back_to_text(monkeypatch):
    """A wx that cannot rasterize into an image must not kill the window:
    the bundle raises, `_rasterize` swallows it to {}, and `sync` swaps
    the play button's TEXT instead of its bitmap."""
    from gui.player import FrameBar, _glyph_bundle

    def blank(kind, size, colour):
        from gui.player import _blank_image

        return _blank_image(size)  # renders nothing: no ink anywhere

    monkeypatch.setattr("gui.player._glyph_image", blank)
    with pytest.raises(RuntimeError, match="rasterized to nothing"):
        _glyph_bundle("play", 16, None)

    def boom(kind, size, colour):
        raise RuntimeError("no renderer")

    monkeypatch.setattr("gui.player._glyph_bundle", boom)
    assert FrameBar._rasterize(16, None) == {}

    bar = _bare_bar(Player(4, frame=0))
    bar._icons = {}  # the fallback: the label IS the button
    bar.sync()
    assert bar._play.GetLabel() == "Play" and bar._play.bitmap is None
    bar.player.toggle()
    bar.sync()
    assert bar._play.GetLabel() == "Pause" and bar._play.bitmap is None


def test_the_bar_scrubs_through_the_slider():
    p = Player(5, frame=1)
    bar = _bare_bar(p)
    changes = []
    bar._on_change = lambda: changes.append(None)
    bar._slider.value = 3  # a drag landed here
    bar._on_slider(None)
    assert p.target == 3 and bar._entry.text == "4"
    assert changes == [None]
    bar._on_slider(None)  # a duplicate report (a port firing twice)
    assert p.target == 3 and changes == [None, None]  # one idle draw, no load


def test_the_frame_entry_jumps_clips_and_reverts():
    p = Player(5, frame=1)
    bar = _bare_bar(p, text="4")
    changes = []
    bar._on_change = lambda: changes.append(None)
    bar._commit()
    assert p.target == 3 and bar._entry.text == "4" and changes == [None]
    bar._entry.text = "99"  # past the end: clipped, and the box says where
    bar._commit()
    assert p.target == 4 and bar._entry.text == "5"
    bar._entry.text = "-7"  # before the start
    bar._commit()
    assert p.target == 0 and bar._entry.text == "1"
    bar._entry.text = "half-typed"  # an edit in flight: no jump, snap back
    bar._commit()
    assert p.target == 0 and bar._entry.text == "1"
    assert changes == [None] * 3  # the garbage commanded nothing


def test_sync_never_touches_an_unchanged_slider():
    """A scrub in flight must not hear from the bar: SetMax and SetValue
    only run when the range or the target actually CHANGED (a native
    slider being dragged fights a programmatic one -- the thumb snaps,
    tracking ends, the scrub sticks)."""
    p = Player(9, frame=3)
    bar = _bare_bar(p)
    bar.sync()
    first = bar._slider.sets
    bar.sync()  # nothing moved: the slider hears nothing at all
    bar.sync()
    assert bar._slider.sets == first
    p.step(1)  # the target moved: exactly one SetValue
    bar.sync()
    assert bar._slider.sets == first + 1
    p.reset(4, 0)  # the trajectory shrank: SetMax, and the value follows
    bar.sync()
    assert bar._slider.high == 3 and bar._slider.sets == first + 2


def test_sync_leaves_an_edit_in_progress_alone():
    p = Player(9, frame=3)
    bar = _bare_bar(p, text="5")
    bar.sync()
    assert bar._entry.text == "4" and bar._of.text == "of 9"
    p.step(-1)
    bar._entry.focused = True  # the user is typing
    bar._entry.text = "7"
    bar.sync()
    assert bar._entry.text == "7"  # their number survives a load
    assert bar._slider.value == 2  # the slider still followed
    bar._entry.focused = False
    bar.sync()
    assert bar._entry.text == "3"  # ... and resyncs once they leave


def test_sync_swaps_the_play_glyph_once_per_change():
    """The play button carries an icon, swapped only when the state turns:
    a hidden label rides along for screen readers."""
    p = Player(4, frame=0)
    bar = _bare_bar(p)
    bar.sync()
    assert bar._play.bitmap == "PLAY" and bar._play.GetLabel() == "Play"
    p.toggle()
    bar.sync()
    assert bar._play.bitmap == "PAUSE" and bar._play.GetLabel() == "Pause"
    bar.sync()  # no change: the glyph is not re-swapped
    assert bar._play.swaps == 2 and bar._play.bitmap == "PAUSE"
    p.pause()
    bar.sync()
    assert bar._play.bitmap == "PLAY" and bar._play.swaps == 3


# ------------------------------------------------------------ the wx bar
def test_gsd_tile_show_follows_a_played_frame(sidebar, tmp_path):
    """The GSD tile keeps step with the transport: `show` (what a played
    frame calls) refreshes the file name, the frame tooltip and the
    counts without reading or announcing anything."""
    pytest.importorskip("gsd.hoomd")
    from gui import GSDTile, read_frame

    p = _write(tmp_path / "traj.gsd", [_frame(3, 0.0), _frame(3, 1.0)])
    loaded = []
    tile = sidebar.add(GSDTile(loaded.append))
    tile._load(p, 0)
    assert len(loaded) == 1 and "frame 1/2" in tile._field.GetToolTip().GetTip()
    tile.show(read_frame(p, 1))  # the played frame's announcement
    assert len(loaded) == 1  # no re-read, no second load
    assert "frame 2/2" in tile._field.GetToolTip().GetTip()
    assert tile._note.GetLabel() == "3 bodies: A 3"


def test_frame_bar_builds_and_follows_the_player(app):
    """The transport on a real window, laid out exactly as MainWindow
    mounts it (a sizer row under the canvas): it reads the player, the
    buttons and the slider drive it, the frame entry jumps (and clips,
    and reverts), every command reports once -- and the FIXED items keep
    their width: a proportion-0 sizer item gets its minimum size, so the
    entry's min is the width it should be (the 1 px squeeze regression).
    """
    import wx

    from gui import FrameBar

    frame = wx.Frame(None, title="t", size=(900, 220))
    p = Player(5, frame=1)
    changes = []
    bar = FrameBar(frame, p, lambda: changes.append(None))
    box = wx.BoxSizer(wx.VERTICAL)
    box.Add(bar, 0, wx.EXPAND)
    frame.SetSizer(box)
    frame.Show()
    try:
        # the glyph boxes: three characters wide, all three the same, and
        # the glyph centered in them (a bitmap-only button centers)
        box = bar._prev.GetSize().width
        assert box == pytest.approx(bar._button_px, abs=4)
        assert box == bar._play.GetSize().width == bar._next.GetSize().width
        assert bar._entry.GetSize().width > bar._entry.GetTextExtent("0" * 5)[0]
        assert bar._of.GetSize().width > 8  # "of N" is text, not a sliver
        assert bar._slider.GetSize().width > 300  # the stretch item fills
        assert bar._entry.GetValue() == "2" and bar._of.GetLabel() == "of 5"
        assert bar._slider.GetValue() == 1 and bar._play.GetLabel() == "Play"
        assert bar._play.GetBitmap().IsOk()  # the glyph, not the text
        assert bar._fps.GetValue() == int(DEFAULT_FPS)
        bar._toggle()
        assert p.playing and bar._play.GetLabel() == "Pause"
        bar._step(1)
        assert p.target == 2 and bar._slider.GetValue() == 2
        bar._slider.SetValue(4)
        bar._on_slider(None)
        assert p.target == 4 and bar._entry.GetValue() == "5"
        bar._on_slider(None)  # a repeat seek of the same frame
        assert p.target == 4
        assert changes == [None] * 3  # one report per command, nothing else
        p.reset(2, 0)
        bar.sync()
        assert bar._slider.GetMax() == 1
        assert bar._entry.GetValue() == "1" and bar._of.GetLabel() == "of 2"
        # the entry: a number jumps (clipped into range), garbage reverts
        bar._entry.SetValue("2")
        bar._commit()
        assert p.target == 1 and bar._entry.GetValue() == "2"
        bar._entry.SetValue("99")
        bar._commit()
        assert p.target == 1 and bar._entry.GetValue() == "2"  # clipped, shown
        bar._entry.SetValue("later")
        bar._commit()
        assert p.target == 1 and bar._entry.GetValue() == "2"  # snapped back
        assert len(changes) == 5  # two jumps; the garbage jumped nowhere
    finally:
        frame.Destroy()


def test_the_glyphs_render_transparent_and_shaped(app):
    """The drawn icons: each glyph rasterizes into a transparent square
    with ink only where the geometry says -- the play triangle leans
    right of center, the pause bars leave a gap at center -- and the
    bundles carry the scale variants wx picks per display."""
    import wx

    from gui.player import _glyph_bundle, _glyph_image

    frame = wx.Frame(None)
    frame.Show()  # fonts and colours are real
    try:
        ink = wx.Colour(0, 0, 0)
        play, pause = (_glyph_image(k, 32, ink) for k in ("play", "pause"))
        assert play.HasAlpha() and pause.HasAlpha()

        def opaque(img, x, y):
            return img.GetAlpha(x, y) > 128

        assert not opaque(play, 1, 1) and not opaque(play, 30, 30)  # corners
        assert opaque(play, 18, 16)  # the triangle's body...
        assert not opaque(play, 8, 16)  # ...leans right of center
        assert opaque(pause, 11, 16) and opaque(pause, 21, 16)  # two bars
        assert not opaque(pause, 16, 16)  # the gap between them
        cover = sum(opaque(play, x, y) for x in range(32) for y in range(32))
        assert 32 * 32 * 0.05 < cover < 32 * 32 * 0.6
        for kind in ("play", "pause", "prev", "next"):
            bundle = _glyph_bundle(kind, 16, ink)
            assert bundle.IsOk() and bundle.GetBitmap(wx.Size(16, 16)).IsOk()
    finally:
        frame.Destroy()


def test_frame_bar_typing_guard_on_real_widgets(sidebar):
    """The key guard against real widgets: the expression tile's editor
    keeps its keys (space types, arrows move the caret), the bar's own
    buttons do not."""
    import wx

    from gui import ExpressionSelectionTile, MainWindow

    tile = sidebar.add(
        ExpressionSelectionTile(lambda c: np.ones(2, bool), lambda m, h: None)
    )
    assert MainWindow._typing(tile._editor)  # space types a space there
    for control in (tile._check, sidebar):
        assert not MainWindow._typing(control)
    import gui.player as player_mod

    frame = wx.Frame(None)
    bar = player_mod.FrameBar(frame, Player(2), None)
    for control in (bar._play, bar._slider, bar._prev):
        assert not MainWindow._typing(control)
    assert MainWindow._typing(bar._fps)  # the spin edits its own number
    frame.Destroy()
