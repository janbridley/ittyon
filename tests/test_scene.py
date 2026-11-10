"""The gui's Scene binding: every buffer and dispatch it hands out is
ittyon's own, value for value, and the live buffer-swap path (Raster
set_soup/set_occ/set_shadows through Viewer.set_buffers) draws exactly
what a fresh render_rgba draws at the same camera and alphas."""

import numpy as np
import pytest
from conftest import cube_template, prism_template, random_scene

import ittyon
from gui import Scene, Viewer
from gui.camera import AZ0, EL0, OrbitCamera


def scene_of(rng, n, alphas=None):
    fac = prism_template(5)
    pos, quat, tid = random_scene(rng, n, fac)
    colors = [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)]
    return Scene(pos, quat, tid, fac, colors, alphas), (pos, quat, tid, fac, colors)


def test_soup_matches_build_soup_for_every_alpha(rng, device):
    """Scene.soup() is build_soup's array byte for byte, at any alphas --
    the cached opaque geometry with only the alpha column rewritten."""
    scene, (pos, quat, tid, fac, colors) = scene_of(rng, 8, [1.0, 0.05])
    for alphas in ([1.0, 1.0], [1.0, 0.05], [0.3, 0.9], [0.0, 1.0]):
        scene.set_alphas(alphas)
        want = ittyon.build_soup(pos, quat, tid, fac, colors, alphas)
        assert scene.soup().tobytes() == want.tobytes(), alphas
    assert scene.n_types == 2
    assert scene.alphas.tolist() == [0.0, 1.0]  # a copy: callers cannot
    scene.alphas[:] = 0.5  # mutate the Scene's state through it
    assert scene.alphas.tolist() == [0.0, 1.0]


def test_compute_and_shadows_match_dispatches(rng, device):
    """Scene's dispatches are ittyon.compute/shadows with per-body alphas
    from the per-type state (None = all opaque, value for value)."""
    scene, (pos, quat, tid, fac, colors) = scene_of(rng, 8, [1.0, 0.05])
    light = np.array([0.3, -0.2, 0.927])
    alpha_b = np.asarray([1.0, 0.05])[tid]
    occ, S = scene.compute(light)
    assert occ.dtype == S.dtype == np.float64
    want_occ, want_S = ittyon.compute(
        pos, quat, fac, light, device=device, alpha=alpha_b
    )
    assert (occ == want_occ).all() and (S == want_S).all()
    assert (scene.shadows(light) == want_S).all()  # the refresh callback
    assert (scene.occ == want_occ).all()  # and cached for render
    scene.set_alphas([1.0, 0.4])  # alphas invalidate the cached occlusion
    assert scene.occ is None
    occ2, _ = scene.compute(light)
    assert (
        occ2
        == ittyon.compute(
            pos, quat, fac, light, device=device, alpha=np.where(tid, 0.4, 1.0)
        )[0]
    ).all()


def test_scene_alphas_validated(rng):
    _, (pos, quat, tid, fac, colors) = scene_of(rng, 4)
    scene = Scene(pos, quat, tid, fac, colors, None)
    assert scene.alphas.tolist() == [1.0, 1.0]  # None = all opaque
    with pytest.raises(ValueError, match="one entry per type"):
        scene.set_alphas([1.0])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        scene.set_alphas([1.0, 1.2])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        Scene(pos, quat, tid, fac, colors, [1.0, -0.1])


def test_soup_matches_build_soup_for_mixed_templates(rng, device):
    """soup() is build_soup byte for byte for MIXED template lists too --
    where bodies contribute DIFFERENT corner counts (a sphere none, a
    cube 36, each polyhedron 3 per its own template's triangles), so the
    alpha column must repeat per body at that body's own count, not at
    one uniform slice.  A uniform slice crashes when the counts happen to
    differ (the --view segfault) and silently misassigns alphas when they
    happen to match."""
    import ittyon as it

    prism, cube = prism_template(5), cube_template(0.3)
    sph = it.sphere(0.8)
    pos, quat, tid = random_scene(rng, 9, prism)
    colors = [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)]
    for name, tmpl in (
        ("cubes + spheres", [cube_template(0.5), sph]),
        ("prisms + spheres", [prism, sph]),
        ("two polyhedra", [prism, cube]),
    ):
        scene = Scene(pos, quat, tid, tmpl, colors)
        for alphas in ([1.0, 1.0], [1.0, 0.05], [0.3, 0.9], [0.0, 1.0]):
            scene.set_alphas(alphas)
            want = it.build_soup(pos, quat, tid, tmpl, colors, alphas)
            got = scene.soup()
            assert len(got) == len(want), (name, alphas)
            assert got.tobytes() == want.tobytes(), (name, alphas)


def test_mixed_scene_ink_template(rng, device):
    """edge_template hands the Raster the ONE Facets of a mixed template
    list (the spheres carry no facets, so the cubes' global facet ids
    match its edge table) -- and the ink is refused outright when the
    scene has several polyhedron templates or none, instead of crashing
    inside the edge-table build."""
    import ittyon as it

    pos, quat, tid = random_scene(rng, 8, prism_template(5))
    colors = [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)]
    prism = prism_template(5)
    mixed = [prism, it.sphere(0.8)]
    plain = Scene(pos, quat, tid, mixed, colors, edges=True, edge_width=0.1)
    assert plain.edge_template is prism  # the list's one Facets, not the list
    assert Scene(pos, quat, tid, mixed, colors).edge_template is None  # off
    with pytest.raises(ValueError, match="one polyhedron template"):
        Scene(pos, quat, tid, [prism, cube_template()], colors, edges=True)
    with pytest.raises(ValueError, match="one polyhedron template"):
        Scene(pos, quat, tid, [it.sphere(0.8), it.sphere(0.5)], colors, edges=True)
    # and the resolved template renders ink end to end (Scene.render path)
    light = np.array([0.3, -0.2, 0.927])
    plain.compute(light)
    inked = plain.render(np.eye(4), 6.0, 96, 96)
    bare = Scene(pos, quat, tid, mixed, colors).render(  # ink off
        np.eye(4), 6.0, 96, 96
    )
    assert (inked[..., 3] == bare[..., 3]).all()
    assert (inked[..., :3] != bare[..., :3]).any()


def test_render_matches_render_rgba(rng, device):
    """Scene.render is render_rgba's exact path at the current alphas:
    byte-identical, at any camera and resolution the render tile may ask."""
    scene, (pos, quat, tid, fac, colors) = scene_of(rng, 8, [1.0, 0.05])
    for alphas in ([1.0, 1.0], [1.0, 0.05]):  # opaque and translucent soups
        scene.set_alphas(alphas)
        for az in (AZ0, AZ0 + 0.7):
            cam = OrbitCamera(1.0, 1.0, az, EL0)
            view = cam.view()
            light = ittyon.key_light_dir(view)
            occ, S = ittyon.compute(
                pos, quat, fac, light, device=device,
                alpha=np.asarray(alphas)[tid],
            )
            for w, h in ((96, 96), (160, 120)):  # a changed aspect too
                want = ittyon.render_rgba(
                    ittyon.build_soup(pos, quat, tid, fac, colors, alphas),
                    occ, S, w, h, view, cam.vfov, light,
                    light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY,
                    opaque_bg=True, device=device,
                )
                assert (scene.render(view, cam.vfov, w, h) == want).all()


def test_render_recomputes_stale_occ_and_shadows(rng, device):
    """After set_alphas, render() refills the occlusion itself and
    dispatches fresh shadows for the view's key light -- exactly what a
    fresh compute would give (the render tile never sees stale physics)."""
    scene, (pos, quat, tid, fac, colors) = scene_of(rng, 8, [1.0, 1.0])
    cam = OrbitCamera(1.0, 1.0, AZ0 + 0.3, EL0)
    view, light = cam.view(), None
    scene.compute(np.array([0.0, 0.0, 1.0]))  # any light: occ only
    scene.set_alphas([1.0, 0.2])  # invalidates occ
    assert scene.occ is None
    got = scene.render(view, cam.vfov, 80, 80)
    light = ittyon.key_light_dir(view)
    occ, S = ittyon.compute(
        pos, quat, fac, light, device=device,
        alpha=np.asarray([1.0, 0.2])[tid],
    )
    want = ittyon.render_rgba(
        ittyon.build_soup(pos, quat, tid, fac, colors, [1.0, 0.2]),
        occ, S, 80, 80, view, cam.vfov, light,
        light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY,
        opaque_bg=True, device=device,
    )
    assert (got == want).all()
    assert scene.occ is not None  # and cached again for the next render


def test_viewer_set_buffers_live_opacity(rng, device, monkeypatch):
    """The OpacityTile's exact update path, end to end on an offscreen
    canvas: a soup swap (all-opaque -> translucent) plus fresh occ/S draws
    byte-tolerance-identically to render_rgba at the same alphas -- with no
    Raster, pipeline or window rebuild in between (the same Viewer draws
    both states)."""
    rendercanvas = pytest.importorskip("rendercanvas.offscreen")
    monkeypatch.setattr("gui.window.MODE", "freeze")
    scene, (pos, quat, tid, fac, colors) = scene_of(rng, 8, [1.0, 1.0])
    canvas = rendercanvas.OffscreenRenderCanvas(size=(128, 128))
    occ, S = scene.compute(ittyon.key_light_dir(OrbitCamera(1, 1, AZ0, EL0).view()))
    viewer = Viewer(scene.soup(), occ, S, canvas=canvas, device=device)
    canvas.draw()  # first frame: pipelines compiled, all-opaque path

    scene.set_alphas([1.0, 0.05])  # the settled gesture's full update
    assert viewer.cam.vfov > 0
    occ, S = scene.compute(viewer.light)
    viewer.set_buffers(scene.soup(), occ, S)  # the tile's settled call
    got = canvas.draw()

    kw = dict(
        width=128, height=128, view=viewer.cam.view(), vfov=viewer.cam.vfov,
        light=ittyon.key_light_dir(viewer.cam.view()),
        light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY,
        opaque_bg=True, device=device,
    )
    want = ittyon.render_rgba(scene.soup(), occ, S, **kw)
    plain = ittyon.render_rgba(
        ittyon.build_soup(pos, quat, tid, fac, colors), occ, S, **kw
    )
    ghosts = (want != plain).any(-1)  # pixels the new opacity changes
    assert ghosts.mean() > 0.05  # the soup really went translucent
    assert np.abs(got.astype(int) - want.astype(int)).max() <= 1  # the
    # on-screen WBOIT composite vs render_rgba's CPU composite: <= 1 quantum

    viewer.set_buffers(soup=scene.soup())  # the transient drag tick: display
    got = canvas.draw()  # alphas only, no physics change between the two
    assert np.abs(got.astype(int) - want.astype(int)).max() <= 1

    scene.set_alphas([1.0, 1.0])  # and back to all-opaque: byte-exact again
    occ, S = scene.compute(viewer.light)
    viewer.set_buffers(scene.soup(), occ, S)
    got = canvas.draw()
    want = ittyon.render_rgba(scene.soup(), occ, S, **kw)
    covered = got[..., 3] == 255
    assert (got[covered] == want[covered]).all()
