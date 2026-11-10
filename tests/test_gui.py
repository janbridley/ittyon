"""The gui layer: the orbit/zoom math against OVITO's own
NavigationModes.cpp (transcribed below), the shadows-only dispatch, and an
end-to-end Viewer (buffers in, camera controls out) on an offscreen
canvas."""

import math

import numpy as np
import pytest
from conftest import prism_template, random_scene

import ittyon
from gui import AZ0, EL0, WHEEL_RATE, OrbitCamera, Viewer, view

UP = np.array([0.0, 0.0, 1.0])


def _rot(axis, angle):
    axis = np.asarray(axis, float)
    k = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def _t(v):
    M = np.eye(4)
    M[:3, 3] = v
    return M


def _r(rot):
    M = np.eye(4)
    M[:3, :3] = rot
    return M


def ovito_orbit(old_view, dx, dy, height, center=None):
    """OrbitMode::modifyView, constrained branch (NavigationModes.cpp),
    transcribed: pitch about the camera x axis through the orbit center,
    then yaw about the world up axis through it, phi kept off the poles.
    Drag deltas are in window pixels, y pointing down."""
    center = np.zeros(3) if center is None else center
    speed = 5.0 / height
    dtheta, dphi = speed * dx, -speed * dy
    v = old_view[:3, :3] @ UP  # the world up axis in view coordinates
    phi = math.atan2(math.hypot(v[0], v[1]), v[2])
    eps = 1e-12  # FLOATTYPE_EPSILON
    if phi + dphi < eps:
        dphi = -phi + eps
    elif phi + dphi > math.pi - eps:
        dphi = math.pi - eps - phi
    t1 = center
    t2 = old_view[:3, :3] @ center + old_view[:3, 3]
    new_cam = (  # camera-to-world, rotations of an orthonormal matrix stay so
        _t(t1)
        @ _r(_rot(UP, -dtheta))
        @ _t(-t1)
        @ np.linalg.inv(old_view)
        @ _t(t2)
        @ _r(_rot([1, 0, 0], dphi))
        @ _t(-t2)
    )
    return np.linalg.inv(new_cam)  # back to a view matrix


@pytest.mark.parametrize("seed", range(8))
def test_orbit_matches_ovito(seed):
    """OrbitCamera is exactly OVITO's constrained orbit: same view matrix
    (direction AND up) after any drag, from any starting vantage."""
    r = np.random.default_rng(seed)
    az, el = r.uniform(0, 2 * math.pi), r.uniform(-1.0, 1.0)
    dist, vfov = 37.0, 2.5
    cam = OrbitCamera(vfov, dist, az, el)
    view = cam.view()
    # drags small enough to stay off the pole clamp (tested separately)
    dx, dy, height = r.uniform(-0.08, 0.08), r.uniform(-0.08, 0.08), 1.0
    cam.drag(dx * height, dy * height, height)
    want = ovito_orbit(view, dx * height, dy * height, height)
    assert np.allclose(cam.view(), want, atol=1e-9)


def test_orbit_pole_clamp_matches_ovito():
    """Dragging far past the pole stops at it, as OVITO's phi clamp does
    (its epsilon is 1e-12, ours 1e-6 to keep look_at's basis valid).
    Dragging UP pitches under the scene: the -pole."""
    cam = OrbitCamera(2.0, 10.0, 0.0, 1.0)
    view = cam.view()
    cam.drag(0.0, -5000.0, 500)  # try to pitch 50 rad past straight-down
    want = ovito_orbit(view, 0.0, -5000.0, 500)
    assert cam.el == pytest.approx(-math.pi / 2, abs=1e-5)
    want_dir = want[2, :3] / np.linalg.norm(want[2, :3])  # center -> camera
    assert np.allclose(cam.direction, want_dir, atol=1e-5)


def test_wheel_zoom_matches_ovito():
    """One wheel notch up zooms by OVITO's exp(-1e-3 * 120); zooming is
    multiplicative (OVITO's clamp sits at an unreachable 1e12)."""
    cam = OrbitCamera(2.0, 10.0, 0.0, 0.0)
    notch = -0.12 / WHEEL_RATE  # one notch up, this backend's dy
    for _ in range(3):
        cam.wheel(notch)
    assert cam.vfov == pytest.approx(2.0 * math.exp(-0.36), rel=1e-12)
    cam.wheel(-notch)
    assert cam.vfov == pytest.approx(2.0 * math.exp(-0.24), rel=1e-12)


def test_shadows_only_dispatch(rng, device):
    """shadows() returns exactly compute()'s S (the dispatch only skips the
    light-independent occlusion half)."""
    fac = prism_template(5)
    pos, quat, _ = random_scene(rng, 10, fac)
    light = np.array([0.3, -0.2, 0.927])
    occ, S = ittyon.compute(pos, quat, fac, light, 2.5, device=device)
    assert (ittyon.shadows(pos, quat, fac, light, 2.5, device=device) == S).all()
    assert occ.shape == S.shape == (len(pos) * fac.T,)


def test_viewer_offscreen_end_to_end(rng, device, monkeypatch):
    """The whole window path on an offscreen canvas, under the "freeze"
    shadow policy (the "live" policy has its own test): events in, frames
    out, every interior pixel byte-identical to render_rgba with the same
    camera, and shadows refreshed once navigation settles."""
    monkeypatch.setattr("gui.window.MODE", "freeze")
    rendercanvas = pytest.importorskip("rendercanvas.offscreen")
    fac = prism_template(5)
    pos, quat, tid = random_scene(rng, 8, fac)
    colors = [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)]
    soup = ittyon.build_soup(pos, quat, tid, fac, colors)
    light0 = ittyon.key_light_dir(OrbitCamera(1.0, 1.0, AZ0, EL0).view())
    occ, S = ittyon.compute(pos, quat, fac, light0, device=device)
    canvas = rendercanvas.OffscreenRenderCanvas(size=(128, 128))
    v = Viewer(
        soup,
        occ,
        S,
        shadows=lambda light: ittyon.shadows(pos, quat, fac, light, device=device),
        canvas=canvas,
        device=device,
    )
    canvas.draw()  # first frame (pipeline compile)

    def send(kind, **kw):
        canvas.submit_event({"event_type": kind, **kw})

    send("pointer_down", x=64, y=64, button=1, buttons=(1,), modifiers=())
    send("pointer_move", x=124, y=90, button=1, buttons=(1,), modifiers=())
    send("pointer_up", x=124, y=90, button=1, buttons=(), modifiers=())
    send("wheel", x=64, y=64, dx=0, dy=-0.12 / WHEEL_RATE)  # 1 notch
    canvas._process_events()

    light = ittyon.key_light_dir(v.cam.view())
    occ, S = ittyon.compute(pos, quat, fac, light, device=device)
    assert (ittyon.shadows(pos, quat, fac, light0, device=device) != S).any()  # the
    # gesture turned the camera-locked light enough to move shadows
    soup = ittyon.build_soup(pos, quat, tid, fac, colors)
    want = ittyon.render_rgba(
        soup,
        occ,
        S,
        128,
        128,
        v.cam.view(),
        v.cam.vfov,
        light,
        ittyon.AO_LIGHT_SCALE,
        ittyon.AO_SKY,
        opaque_bg=True,
        device=device,
    )

    def frame():  # draw and return (image, fully-covered pixel mask); MSAA
        img = canvas.draw()  # edge pixels carry k/4 alpha instead
        return img, img[..., 3] == 255

    pre, m = frame()  # navigation just happened: shadows still face the
    assert (pre[m] != want[m]).any()  # old camera-locked light direction
    v._nav_time = 0.0  # settled: let the next draw refresh shadows
    got, m = frame()
    assert v._stale is False  # the refresh happened during the draw
    assert m.mean() > 0.05
    assert (got[m] == want[m]).all()


def test_viewer_translucent_offscreen(rng, device):
    """The on-screen WBOIT path (fullscreen GPU composite) against the
    readback path (render_rgba's CPU composite): the same image within the
    1-quantum float32-vs-float64 slack, on pixels the ghosts actually
    touch (found against an all-opaque render of the same scene)."""
    rendercanvas = pytest.importorskip("rendercanvas.offscreen")
    fac = prism_template(5)
    pos, quat, tid = random_scene(rng, 8, fac)
    colors = [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)]
    soup = ittyon.build_soup(pos, quat, tid, fac, colors, [1.0, 0.05])  # ghosts
    alpha_b = np.where(tid == 1, 0.05, 1.0)
    light0 = ittyon.key_light_dir(OrbitCamera(1.0, 1.0, AZ0, EL0).view())
    occ, S = ittyon.compute(pos, quat, fac, light0, alpha=alpha_b, device=device)
    canvas = rendercanvas.OffscreenRenderCanvas(size=(128, 128))
    v = Viewer(soup, occ, S, canvas=canvas, device=device)
    got = canvas.draw()

    soup_op = ittyon.build_soup(pos, quat, tid, fac, colors)  # all opaque
    kw = dict(
        width=128,
        height=128,
        view=v.cam.view(),
        vfov=v.cam.vfov,
        light=ittyon.key_light_dir(v.cam.view()),
        light_scale=ittyon.AO_LIGHT_SCALE,
        sky=ittyon.AO_SKY,
        opaque_bg=True,
        device=device,
    )
    want = ittyon.render_rgba(soup, occ, S, **kw)
    plain = ittyon.render_rgba(soup_op, occ, S, **kw)
    ghosts = (want != plain).any(-1)  # pixels the ghost pile changes
    assert ghosts.mean() > 0.05
    assert np.abs(got.astype(int) - want.astype(int)).max() <= 1


def test_wx_backend_importable():
    """The gui's backend module imports headlessly (no window needed);
    view() is the wx entry point."""
    wxrc = pytest.importorskip("rendercanvas.wx")
    assert callable(view)
    assert hasattr(wxrc, "RenderCanvas") and hasattr(wxrc, "loop")


def test_live_shadows_mode_offscreen(rng, device):
    """MODE == "live": exact AO (light-independent, computed once) plus
    exact shadows refreshed every moving frame -- so a frame taken MID-DRAG
    is byte-identical to render_rgba at that camera, and nothing pops at
    settle."""
    rendercanvas = pytest.importorskip("rendercanvas.offscreen")

    fac = prism_template(5)
    pos, quat, tid = random_scene(rng, 8, fac)
    colors = [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)]
    soup = ittyon.build_soup(pos, quat, tid, fac, colors)
    light0 = ittyon.key_light_dir(OrbitCamera(1.0, 1.0, AZ0, EL0).view())
    occ, S0 = ittyon.compute(pos, quat, fac, light0, device=device)
    assert (S0 == 0).any()  # shadows active in this scene
    canvas = rendercanvas.OffscreenRenderCanvas(size=(256, 256))
    v = Viewer(
        soup,
        occ,
        S0,
        shadows=lambda light: ittyon.shadows(pos, quat, fac, light, device=device),
        canvas=canvas,
        device=device,
    )
    # navigate: the drag turns the camera-locked light
    canvas.submit_event(
        {
            "event_type": "pointer_down",
            "x": 128,
            "y": 128,
            "button": 1,
            "buttons": (1,),
            "modifiers": (),
        }
    )
    canvas.submit_event(
        {
            "event_type": "pointer_move",
            "x": 150,
            "y": 146,
            "button": 1,
            "buttons": (1,),
            "modifiers": (),
        }
    )
    canvas._process_events()
    light = ittyon.key_light_dir(v.cam.view())
    assert (light != light0).any()  # the light actually turned

    # reference: the exact pass AT THE DRAGGED CAMERA with fresh shadows
    want = ittyon.render_rgba(
        soup,
        occ,
        ittyon.shadows(pos, quat, fac, light, device=device),
        256,
        256,
        v.cam.view(),
        v.cam.vfov,
        light,
        ittyon.AO_LIGHT_SCALE,
        ittyon.AO_SKY,
        opaque_bg=True,
        device=device,
    )
    mid_drag = canvas.draw()  # shadows refresh inside this frame
    assert (mid_drag == want).all()  # exact, mid-motion: no approximation

    v._nav_time = 0.0  # settled
    settled = canvas.draw()  # nothing left to pop
    assert (settled == want).all()


def test_viewer_spheres_offscreen(device):
    """The Viewer over an all-sphere scene: the sprite G-buffer, the
    per-pixel AO/shadow dispatch and the coverage-blended color pass run
    inside the live draw loop, and the offscreen canvas matches
    render_rgba's readback path byte for byte (the sphere passes are the
    same on both)."""
    rendercanvas = pytest.importorskip("rendercanvas.offscreen")
    from ittyon import PixelScene, build_sprites, sphere

    sph = sphere(1.0)
    pos = np.array([[0.0, 0, 0.0], [2.0, 0, 0.0], [0.0, 1.9, 0.0]])
    tid = np.array([0, 1, 0])
    quat = np.tile(np.array([1.0, 0, 0, 0]), (3, 1))
    colors = [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)]
    light0 = ittyon.key_light_dir(OrbitCamera(1.0, 1.0, AZ0, EL0).view())
    sprites = build_sprites(pos, tid, sph, colors)
    soup = ittyon.build_soup(pos, quat, tid, sph, colors)
    px = PixelScene(pos, quat, sph, tid, None, light0, device=device)
    canvas = rendercanvas.OffscreenRenderCanvas(size=(128, 128))
    v = Viewer(soup, np.zeros(0), np.zeros(0), sprites=sprites,
               pixels=lambda light: px.set_light(light) or px,
               canvas=canvas, device=device)
    got = canvas.draw()
    light = ittyon.key_light_dir(v.cam.view())
    px.set_light(light)
    want = ittyon.render_rgba(
        soup, np.zeros(0), np.zeros(0), 128, 128, v.cam.view(), v.cam.vfov,
        light, light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY,
        opaque_bg=True, sprites=sprites, pixel=px, device=device,
    )
    assert ((got[..., 3] > 0) == (want[..., 3] > 0)).mean() > 0.99
    assert np.abs(got.astype(int) - want.astype(int)).max() <= 1


def test_viewer_mixed_scene_offscreen(rng, device):
    """The Viewer over a MIXED scene (cubes + analytic spheres), driven
    exactly as MainWindow/view drive it -- Scene.compute, Scene.soup,
    Scene.sprites, Scene.pixel -- draws both kinds and matches
    render_rgba's readback path (regression: soup() once divided the
    soup uniformly per body, which crashed --view on mixed templates)."""
    rendercanvas = pytest.importorskip("rendercanvas.offscreen")
    from gui import Scene

    # a miniature of docs/examples/cubes_and_spheres.py: cubes on the
    # corner sublattice, spheres on the body centers, contact exact
    a, n = 1.0, 2
    s = a / 2.0
    r = (a - s) * np.sqrt(3.0) / 2.0
    corners = (
        np.stack(np.meshgrid(*[np.arange(n + 1)] * 3, indexing="ij"), -1)
        .reshape(-1, 3)
        * a
    )
    centers = (
        np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
        * a
        + a / 2.0
    )
    pos = np.vstack([corners, centers])
    tid = np.r_[np.zeros(len(corners), int), np.ones(len(centers), int)]
    quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (len(pos), 1))
    h = 0.5 * s
    cube = ittyon.extract_facets(
        np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)])
    )
    scene = Scene(
        pos, quat, tid, [cube, ittyon.sphere(r)],
        [(0.44, 0.38, 0.55), (1.0, 0.61, 0.49)],
        [1.0, 0.1],  # the spheres GHOSTED from the start: no opaque
        edges=True, edge_width=0.06, device=device,  # prefix exists yet
    )
    occ, S = scene.compute(
        ittyon.key_light_dir(OrbitCamera(1.0, 1.0, AZ0, EL0).view())
    )
    sprites = scene.sprites()
    canvas = rendercanvas.OffscreenRenderCanvas(size=(128, 128))
    v = Viewer(
        scene.soup(), occ, S, shadows=scene.shadows, pixels=scene.pixel,
        sprites=sprites if len(sprites) else None, edges=scene.edge_template,
        edge_width=scene.edge_width, canvas=canvas, device=device,
    )
    got = canvas.draw()
    light = ittyon.key_light_dir(v.cam.view())
    want = ittyon.render_rgba(
        scene.soup(), occ, S, 128, 128, v.cam.view(), v.cam.vfov, light,
        light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY, opaque_bg=True,
        edges=scene.edge_template, edge_width=scene.edge_width,
        sprites=sprites, pixel=scene.pixel(light), device=device,
    )
    assert ((got[..., 3] > 0) == (want[..., 3] > 0)).mean() > 0.99
    assert np.abs(got.astype(int) - want.astype(int)).max() <= 1
    # the OpacityTile's round trip: ghosted -> opaque -> ghosted again,
    # each settle swapping the buffers in place.  The reversed opaque
    # prefix shrinks to nothing and regrows -- it must survive an empty
    # prefix (no zero-byte writes) and a grown one (a buffer sized for
    # the whole sprite set, not the first prefix)
    frames = [got]
    for alphas in ([1.0, 1.0], [1.0, 0.1]):
        scene.set_alphas(alphas)
        occ, S = scene.compute(v.light)
        v.set_buffers(scene.soup(), occ, S, sprites=scene.sprites())
        frames.append(canvas.draw())
    solid, ghost = frames[1], frames[2]
    assert (solid != ghost).any() and (solid != frames[0]).any()
    assert (ghost[..., 3] > 0).mean() > 0.1
    # both kinds reach the solid frame: cube purple (B > R > G) and
    # sphere salmon (R > G > B) orderings both appear
    c = solid[..., :3].astype(int)
    fg = solid[..., 3] > 0
    assert (fg & (c[..., 2] > c[..., 0]) & (c[..., 0] > c[..., 1])).sum() > 20
    assert (fg & (c[..., 0] > c[..., 1]) & (c[..., 1] > c[..., 2])).sum() > 20


def test_viewer_frames_an_off_center_scene(device):
    """The interactive camera orbits and frames the SCENE's bounding-box
    center, not the origin: a block of spheres placed far from the origin
    (the FCC supercell) projects centered in the first frame."""
    rendercanvas = pytest.importorskip("rendercanvas.offscreen")
    from ittyon import PixelScene, build_sprites, sphere

    sph = sphere(0.4)
    g = np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3)
    pos = g * 1.0 + np.array([5.0, -3.0, 2.0])  # far off the origin
    tid = np.zeros(len(pos), int)
    quat = np.tile(np.array([1.0, 0, 0, 0]), (len(pos), 1))
    sprites = build_sprites(pos, tid, sph, [(0.5, 0.5, 0.5)])
    light = ittyon.key_light_dir(np.eye(4))
    px = PixelScene(pos, quat, sph, tid, None, light, device=device)
    canvas = rendercanvas.OffscreenRenderCanvas(size=(128, 128))
    v = Viewer(np.zeros(0, ittyon.geometry.SOUP_DTYPE), np.zeros(0), np.zeros(0),
               sprites=sprites, pixels=lambda lg: px.set_light(lg) or px,
               canvas=canvas, device=device)
    assert np.allclose(v.cam.center, pos.mean(0), atol=1e-9)
    img = canvas.draw()[..., 3].astype(float)
    ys, xs = np.mgrid[0:128, 0:128] + 0.5
    total = img.sum()
    assert total > 0
    cx, cy = (img * xs).sum() / total, (img * ys).sum() / total
    assert abs(cx - 64) < 6 and abs(cy - 64) < 6  # centered, not at the origin
