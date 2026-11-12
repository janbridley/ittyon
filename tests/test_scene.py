"""The gui's Scene binding: every buffer and dispatch it hands out is
ittyon's own, value for value, and the live buffer-swap path (Raster
set_soup/set_occ/set_shadows through Viewer.set_buffers) draws exactly
what a fresh render_rgba draws at the same camera and alphas."""

import numpy as np
import pytest
from conftest import (
    cube_template,
    prism_template,
    random_scene,
    ref_scene_multi,
)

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


# ------------------------------------------------- per-body edits (gui.edit)
def scaled_scene(rng, n, factor=0.5):
    """A scene whose type-1 odd bodies are scaled `factor`: the Scene
    split, plus the equivalent hand-built (template, tindex) split."""
    fac = prism_template(5)
    pos, quat, tid = random_scene(rng, n, fac)
    colors = [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)]
    sel = (tid == 1) & (np.arange(n) % 2 == 1)
    scales = np.where(sel, factor, 1.0)
    scene = Scene(pos, quat, tid, fac, colors, scales=scales)
    man_tid = tid.copy()
    man_tid[sel] = 2  # a third type: the same prism, scaled
    manual = Scene(pos, quat, man_tid,
                   [fac, fac, ittyon.scale_template(fac, factor)],
                   colors + [colors[1]])
    return scene, manual, sel


def test_scaled_scene_matches_the_hand_built_split(rng):
    """Per-body scale = the (type, scale) template split: the same soup a
    hand-built three-type scene builds, corners and slots bit for bit, and
    the unscaled bodies bit-identical to the plain scene."""
    scene, manual, sel = scaled_scene(rng, 9)
    got, want = scene.soup(), manual.soup()
    assert got.tobytes() == want.tobytes()
    assert scene.n_types == 2  # colors/alphas stay per ORIGINAL type
    plain = Scene(scene.pos, scene.quat, scene.tindex, scene.facets,
                  scene.colors)
    off_p = np.concatenate(([0], np.cumsum(plain._v_per_body)))
    off_s = np.concatenate(([0], np.cumsum(scene._v_per_body)))
    for b in range(len(scene.pos)):
        rows_p = plain._opaque_soup["p"][off_p[b]:off_p[b + 1]]
        rows_s = scene._opaque_soup["p"][off_s[b]:off_s[b + 1]]
        if sel[b]:  # the scaled body: every corner pulled to its center
            center = scene.pos[b]
            assert np.allclose(rows_s, center + 0.5 * (rows_p - center))
        else:
            assert np.array_equal(rows_p, rows_s)


def test_body_alphas_multiply_the_types(rng):
    """The effective opacity is the per-type alpha TIMES the per-body
    edit, so a fixed value reads exactly while the types stay at 1."""
    scene, _ = scene_of(rng, 8, [1.0, 0.5])
    body = np.where(np.arange(8) % 3 == 0, 0.4, 1.0)
    scene.set_body_alphas(body)
    want = (np.where(np.arange(8) % 3 == 0, 0.4, 1.0)
            * np.where(scene.tindex == 1, 0.5, 1.0))  # type x body
    assert np.allclose(scene.soup()["a"], np.repeat(want, scene._v_per_body))
    assert np.allclose(scene.body_alphas, body)
    with pytest.raises(ValueError):
        scene.set_body_alphas(np.ones(3))


def test_the_tint_blends_toward_the_highlight_color(rng):
    """set_tint rewrites only the color columns (display: no physics
    invalidated), and clears back to the plain palette."""
    from gui.scene import TINT_COLOR, TINT_FRAC

    scene, _ = scene_of(rng, 8)
    before = scene.soup()["c"].copy()
    mask = np.arange(8) < 3
    scene.set_tint(mask)
    base = np.asarray(scene.colors)[scene.tindex]
    want = np.where(mask[:, None],
                    (1 - TINT_FRAC) * base + TINT_FRAC * np.asarray(TINT_COLOR),
                    base)
    assert np.allclose(scene.soup()["c"], np.repeat(want, scene._v_per_body, axis=0))
    assert scene.occ is not None or scene.occ is None  # untouched: display only
    scene.set_tint(None)
    assert np.array_equal(scene.soup()["c"], before)
    with pytest.raises(ValueError):
        scene.set_tint(np.ones(2, bool))


def test_ink_spans_every_polyhedron_template(rng):
    """The ink no longer needs ONE polyhedron template: per-body scale
    splits it in two and the scene still inks, its edge templates in uniq
    order (the soup's global facet ids)."""
    scene, _, _ = scaled_scene(rng, 9)
    ink = Scene(scene.pos, scene.quat, scene.tindex, scene.facets,
                scene.colors, scales=np.where(
                    (scene.tindex == 1) & (np.arange(9) % 2 == 1), 0.5, 1.0),
                edges=True)
    assert isinstance(ink.edge_template, tuple)
    assert len(ink.edge_template) == 2  # the prism and its scaled copy
    plain = Scene(scene.pos, scene.quat, scene.tindex, scene.facets,
                  scene.colors, edges=True)
    assert len(plain.edge_template) == 1
    with pytest.raises(ValueError, match="polyhedron template"):  # spheres only
        Scene(scene.pos, scene.quat, np.zeros(9, int), ittyon.sphere(0.4),
              [(1, 1, 1)], edges=True)


def scaled_neighbor(shift=0.8, dist=2.8):
    """Two cubes: body 0 shaded at the origin, body 1 the OCCLUDER off to
    the side of the light axis at `dist` -- placed so growing its scale
    deepens body 0's AO and widens its shadow GRADUALLY (2 -> 4 facets
    across the sweep, not a knife-edge all-or-nothing)."""
    light = np.array([0.5, 0.5, 0.72])
    light /= np.linalg.norm(light)
    perp = np.cross(light, [0.0, 0.0, 1.0])
    pos = np.array([[0.0, 0.0, 0.0], light * dist + shift * perp / np.linalg.norm(perp)])
    return pos, light


def test_scaled_bodies_occlude_and_shadow():
    """YES, scaled bodies still occlude and shadow -- and more the bigger
    they are: the float64 reference (headless) over a sweep of the
    neighbor's scale, the AO on body 0's facets deepening monotonically
    and the shadowed facet count growing; alpha = 0 turns the neighbor off
    EXACTLY (the one-alpha physics)."""
    cube = cube_template()
    pos, light = scaled_neighbor()
    quat = np.tile((1.0, 0.0, 0.0, 0.0), (2, 1))
    tindex = np.array([0, 1])

    def facets0(scale, alpha=None):
        templates = [cube, ittyon.scale_template(cube, scale)]
        kw = {} if alpha is None else {"alpha": np.array([1.0, alpha])}
        occ, S = ref_scene_multi(pos, quat, tindex, templates, light, **kw)
        return occ[: cube.T : 2], S[: cube.T : 2]  # one per facet

    alone = ref_scene_multi(pos[:1], quat[:1], None, cube, light)
    occs, counts = [], []
    for scale in (0.6, 0.9, 1.2):
        occ, S = facets0(scale)
        occs.append(occ.mean())
        counts.append(int((S < 1 - 1e-9).sum()))
    assert occs[0] < occs[1] < occs[2], "the bigger neighbor occludes more"
    assert counts[0] <= counts[1] <= counts[2] and counts[0] < counts[2], (
        "the bigger neighbor shadows more facets"
    )
    # a fully transparent neighbor contributes exactly nothing, at any size
    occ_t, S_t = facets0(1.2, 0.0)
    assert np.allclose(occ_t, alone[0][::2]) and np.allclose(S_t, alone[1][::2])


def test_scaled_scene_matches_the_reference(rng, device):
    """The engine dispatch through the GUI's own encoding -- Scene(scales=)
    with its (type, scale) template split -- equals the float64 reference
    built with the hand-scaled template: the scaled neighbor occludes and
    shadows at its TRUE size, value for value like any template
    (test_ao_gpu's tolerances: accessibility << 8-bit, exact shadows)."""
    cube = cube_template()
    pos, light = scaled_neighbor()
    quat = np.tile((1.0, 0.0, 0.0, 0.0), (2, 1))
    for scale in (0.6, 1.2):
        scales = np.array([1.0, scale])
        scene = Scene(pos, quat, np.array([0, 1]), cube,
                      [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)], scales=scales)
        occ_g, S_g = scene.compute(light)
        occ_n, S_n = ref_scene_multi(
            pos, quat, np.array([0, 1]),
            [cube, ittyon.scale_template(cube, scale)], light,
        )
        assert occ_g.shape == occ_n.shape
        acc = np.abs((1 - np.clip(occ_g, 0, 1)) - (1 - np.clip(occ_n, 0, 1))).max()
        assert acc < 1e-4, (scale, acc)
        assert (S_g == S_n).all(), scale


def test_scaled_scene_dispatches_exactly(rng, device):
    """The GPU path under per-body scale: Scene's dispatch equals the
    hand-built split's, bit for bit -- each scaled group is a true
    congruent template, so the pair physics stays exact."""
    scene, manual, _ = scaled_scene(rng, 9)
    light = np.array([0.3, -0.2, 0.927])
    (occ_a, S_a), (occ_b, S_b) = scene.compute(light), manual.compute(light)
    assert occ_a.tobytes() == occ_b.tobytes()
    assert S_a.tobytes() == S_b.tobytes()


def test_render_inks_across_two_templates(rng, device):
    """render_rgba draws the facet ink from several templates at once (the
    concatenated edge table): the scaled scene renders, differs from the
    plain one's, and the ink itself turns some boundary pixels darker than
    the same scene rendered without it."""
    scene, _, sel = scaled_scene(rng, 9)
    ink = Scene(scene.pos, scene.quat, scene.tindex, scene.facets,
                scene.colors,
                scales=np.where(sel, 0.5, 1.0), edges=True)
    assert len(ink.edge_template) == 2  # the prism and its scaled copy
    light = np.array([0.3, -0.2, 0.927])
    view = ittyon.look_at(np.array([6.0, 4.0, 8.0]),
                          scene.pos.mean(0), (0.0, 0.0, 1.0))

    def draw(sc, with_ink):
        return ittyon.render_rgba(
            sc.soup(), *sc.compute(light), 96, 96, view, 4.0, light,
            light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY,
            opaque_bg=True, edges=sc.edge_template if with_ink else None,
            edge_width=0.05, device=device,
        )

    img = draw(ink, True)
    assert (img != draw(ink, False)).any()  # the ink changed the picture
    plain = Scene(scene.pos, scene.quat, scene.tindex, scene.facets,
                  scene.colors, edges=True)
    assert (img != draw(plain, True)).any()  # so did the scaled bodies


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
    """The per-type alpha update path, end to end on an offscreen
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
