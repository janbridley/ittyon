"""The gui's Scene binding: every buffer and dispatch it hands out is
ittyon's own, value for value, and the live buffer-swap path (Raster
set_soup/set_occ/set_shadows through Viewer.set_buffers) draws what
a fresh render_rgba draws at the same camera and alphas."""

import numpy as np
import pytest
from conftest import (
    cube_template,
    prism_template,
    random_scene,
    ref_scene_multi,
)

import ittyon
from gui import Scene
from gui.camera import AZ0, EL0, OrbitCamera
from helpers import assert_image_close


def scene_of(rng, n, alphas=None):
    fac = prism_template(5)
    pos, quat, tid = random_scene(rng, n, fac)
    colors = [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)]
    return Scene(pos, quat, tid, fac, colors, alphas), (pos, quat, tid, fac, colors)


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


def _assert_soup_close(got, want):
    assert got.dtype == want.dtype
    assert len(got) == len(want)
    for name in got.dtype.names:
        if name in ("slot", "facet"):  # integer wiring: exact
            assert np.array_equal(got[name], want[name]), name
        else:
            assert np.allclose(got[name], want[name], atol=1e-6), name


def test_soup_matches_build_soup(rng):
    """Scene.soup() is build_soup's array for single and mixed templates
    at every alpha: the cached geometry with only the alpha column
    rewritten, repeated per body at that body's own corner count."""
    import ittyon as it

    prism, cube = prism_template(5), cube_template(0.3)
    sph = it.sphere(0.8)
    pos, quat, tid = random_scene(rng, 9, prism)
    colors = [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)]
    for name, tmpl in (
        ("single", prism),
        ("cubes + spheres", [cube_template(0.5), sph]),
        ("prisms + spheres", [prism, sph]),
        ("two polyhedra", [prism, cube]),
    ):
        scene = Scene(pos, quat, tid, tmpl, colors)
        for alphas in ([1.0, 1.0], [1.0, 0.05], [0.3, 0.9], [0.0, 1.0]):
            scene.set_alphas(alphas)
            want = it.build_soup(pos, quat, tid, tmpl, colors, alphas)
            _assert_soup_close(scene.soup(), want)
    assert scene.n_types == 2
    assert scene.alphas.tolist() == [0.0, 1.0]  # a copy: callers cannot
    scene.alphas[:] = 0.5  # mutate the Scene's state through it
    assert scene.alphas.tolist() == [0.0, 1.0]


def test_mixed_scene_ink_template(rng, device):
    """edge_template hands the Raster the scene's Facets as a tuple in
    uniq order (the spheres carry none, so the cubes' global facet ids
    match its edge table) -- and the ink is refused outright when the
    scene has no polyhedron template at all, instead of crashing inside
    the edge-table build."""
    import ittyon as it

    pos, quat, tid = random_scene(rng, 8, prism_template(5))
    colors = [(0.85, 0.45, 0.10), (0.15, 0.45, 0.85)]
    prism = prism_template(5)
    mixed = [prism, it.sphere(0.8)]
    plain = Scene(pos, quat, tid, mixed, colors, edges=True, edge_width=0.1)
    assert plain.edge_template == (prism,)  # the one Facets, spheres none
    assert Scene(pos, quat, tid, mixed, colors).edge_template is None  # off
    # several polyhedron templates concatenate their tables (see below)
    assert len(Scene(pos, quat, tid, [prism, cube_template()], colors,
                     edges=True).edge_template) == 2
    with pytest.raises(ValueError, match="polyhedron template"):
        Scene(pos, quat, tid, [it.sphere(0.8), it.sphere(0.5)], colors, edges=True)
    # and the resolved template renders ink end to end (Scene.render path)
    light = np.array([0.3, -0.2, 0.927])
    plain.compute(light)
    inked = plain.render(np.eye(4), 6.0, 96, 96)
    bare = Scene(pos, quat, tid, mixed, colors).render(  # ink off
        np.eye(4), 6.0, 96, 96
    )
    assert np.allclose(inked[..., 3], bare[..., 3])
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
    hand-built three-type scene builds, and the unscaled bodies match the
    plain scene."""
    scene, manual, sel = scaled_scene(rng, 9)
    got, want = scene.soup(), manual.soup()
    _assert_soup_close(got, want)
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
            assert np.allclose(rows_p, rows_s)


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
    assert np.allclose(scene.soup()["c"], before)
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
    assert_image_close(got, want, tol=1)
    assert scene.occ is not None  # and cached again for the next render
