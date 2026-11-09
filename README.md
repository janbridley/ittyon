# ittyon

A minimal, auditable renderer in the style of OVITO's **Tachyon** backend for scenes of
congruent convex bodies under an **orthographic camera**, with **exact analytic ambient
occlusion and key-light shadows**

## Usage

```python
import numpy as np
import ittyon

verts = np.array(  # ONE convex template: a cube
    [[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]
)
fac = ittyon.extract_facets(verts)  # hull -> coplanar facets (6 here)
pos = np.array([[0.0, 0, 0], [1.6, 0.3, 0.2]])  # body centers
quat = np.tile([1.0, 0, 0, 0], (2, 1))  # orientations (w, x, y, z)
light = ittyon.key_light_dir(ittyon.look_at([1.2, 1.2, 4], [0.8, 0.15, 0.1], (0, 0, 1)))

occ, S = ittyon.compute(pos, quat, fac, light)  # exact AO + shadows (GPU)
soup = ittyon.build_soup(pos, quat, np.zeros(2, int), fac, [(1.0, 0.6, 0.2)])
view = ittyon.look_at([1.2, 1.2, 4], [0.8, 0.15, 0.1], (0, 0, 1))
img = ittyon.render_rgba(  # (H, W, 4) uint8, straight alpha
    soup,
    occ,
    S,
    640,
    480,
    view,
    2.0,
    light,
    light_scale=ittyon.AO_LIGHT_SCALE,
    sky=ittyon.AO_SKY,
    opaque_bg=True,
)
```

`docs/examples/pentagonal_prisms.py` is the same pipeline end to end, reading the 13
824-prism GSD frame `268.gsd` (type 0 `#71618D` opaque, type 1 `#FF9B7D` at opacity 0.05
— a 95%-transparent ghost pile seen through the opaque one, ortho camera framed by
`zoomToBox`'s rule) and writing a PNG.

## The shading model

Tachyon's `full_shader` under OVITO's hardcoded defaults, with the occlusion `a(p)` and
shadow transmittance `S(p)` computed analytically:

```
col = C * ( 0.3 + 0.8 * ( 0.2 * 0.9 * max(N.L, 0) * S(p) + 0.8 * a(p) ) )
```

`sky = 0`, `light_scale = 1` degenerates to the plain `medium_shader`
`col = C * (0.3 + 0.8 * 0.9 * max(N.L, 0))`.

| element      | value                                                                                                                             | source                                                           |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| key light    | latitude +10°, longitude −10°, view-space → camera-locked headlight                                                               | OVITO manual, *Light direction* [4]                              |
| light color  | gray (0.9, 0.9, 0.9)                                                                                                              | `direct_light_intensity` [1] [3]                                 |
| material     | ambient 0.3, diffuse 0.8, specular 0                                                                                              | `getTachyonTexture()` [1]                                        |
| AO on        | direct light rescaled ×0.2, sky 0.8                                                                                               | `rt_rescale_lights(0.2)`, `ambient_occlusion_brightness` [1] [3] |
| N·L gate     | contributions below 0.001959 dropped                                                                                              | tachyon `MINCONTRIB` [2]                                         |
| quantization | clamp + `trunc(255·c)`, no gamma                                                                                                  | tachyon `trace.c` [2]                                            |
| shading      | double-sided (normal flipped to the ray)                                                                                          | tachyon `tri_normal`, `triangle.c` [2]                           |
| AA           | 4× MSAA, hardware resolve (2× fails on Metal)                                                                                     | flat facets: AA is an edge effect                                |
| camera       | orthographic only: `Viewport.fov` = vertical half-extent in world units; near/far auto-fit; the image plane through the eye clips | `Viewport.h` [5]; tachyon `camera.c` [2]                         |
| background   | transparent; `(1,1,1)` when opaque                                                                                                | `RenderSettings.cpp` [5]                                         |

## Mathematics

- **Occlusion** (`ao.wgsl`, driven by `ao_gpu.py`). Per shaded point, per occluder: only
  the *front-facing* triangles can be hit (convexity), and AO integrates over the upper
  hemisphere only, so each front triangle is clipped to the horizon half-space
  `{(x−p)·n ≥ 0}` and summed with the Lambert (1760) projected-solid-angle edge formula
  [6]: one `atan2` per edge, exact for any planar polygon. The clip is folded into the
  edge sum: a triangle crossed by a plane keeps one entry and one exit crossing, so the
  clipped sum is the surviving edges plus a single horizon chord. The template is
  carried as its hull facets' fan triangles — the triangles of one facet sum to the
  polygon exactly (solid angle is additive over the fan), which is what the float64
  polygon reference checks the triangle kernel against. Per-occluder terms combine
  multiplicatively, `occ = 1 − Πⱼ (1 − occⱼ)` (never fully blackens a buried facet); the
  product rule and its `[max term, clamped sum]` bracket are Kontkanen & Laine 2005,
  sec. 4.3 [7]. Occluders beyond `d_cut = 3 · 2r_b` are culled (each contributes <
  (r_b/d)²).
- **Shadows**. A directional light makes `S` constant across a triangle: `S = 0` iff
  some body crosses `p + tL` for `t > 0`, decided by the exact slab test against the
  body's triangle planes (each hull facet's plane, once per fan triangle — repeats leave
  the interval overlap unchanged). Self-shadowing never applies to convex bodies.
- **Neighbor scan** (`neighbors.wgsl`, included by `ao.wgsl` via `ittyon.load_wgsl`).
  The candidate pairs come from uniform-grid cell lists built in NumPy
  (`ao_gpu._cell_lists`: one `argsort` + `bincount` per grid — ~3 ms and ~1 MB at 13 824
  bodies — uploaded as CSR starts + sorted ids). The AO half bins body centers in 3D
  (`cell = d_cut/2`, a box-culled 7³ block); the shadow half bins them in the plane ⊥
  light (`cell = r_b/2`): the light is *directional*, so every ray is a parallel line
  and the candidate set is the column of bodies over a disk of radius `r_b` — unbounded
  forward, which the 2D projected grid captures exactly for any light direction. The
  lists are *supersets* of the pairs the kernel's own culls keep (query radius padded by
  0.1 % for f32 cell jitter), and a skipped pair multiplies both products by exactly 1.0
  — the query changes no result, only the enumeration cost, which is why its file is
  physics-free and template-agnostic (see Scope). Cell-list history, measured on the 13
  824-body frame with the pre-triangle polygon engine (Apple M1 Pro, wgpu 0.33; the
  current engine's absolute numbers are in Discretization below): the plain `O(N²)` scan
  the grid replaced took `compute` 289 / `shadows` 53 ms; with cell lists 222 / 9.2 ms,
  so about half of `compute` is the per-occluder Lambert/slab math of the ~229 occluders
  inside `d_cut` — work no neighbor structure can remove, making 2× its hard ceiling.
  CPU-built freud CSR lists (273–909 ms, 20–97 MB at the same N) were benchmarked and
  rejected: the list build alone exceeds the entire GPU baseline. Reproduce with
  `bench/ao_neighbors.py`.
- **Discretization**. One shade per FACET, one slot per TRIANGLE: flat shading samples
  each coplanar facet once, at its centroid, and the kernel replicates that (occ, S) to
  every triangle of the facet's fan — the soup's slots (`slot = body · T + triangle`)
  stay uniform within a planar face, so a subdivided facet never shows a seam. The
  occluder/blocker geometry, the template buffer and the soup are triangles throughout,
  which is the representation the mixed-scene kernels specialize on — triangle-triangle
  and triangle-sphere pairs, in one triangle-major layout. The original polygons survive
  in exactly one place, the facet-boundary ink: the edge table is keyed by the hull's
  coplanar facets, so a facet's fan subdivision draws no edge of its own. Measured cost
  of the triangle switch (prisms, K = 7 → T = 16, this machine, medians of 5): the
  synthetic 13 824-body prism lattice runs `compute` 66 → 109 ms (~1.7×: T front tests
  and edge sums per occluder where K polygons sufficed) with `shadows` 8.3 ms; the
  denser 13 824-body `268.gsd` frame (more occluders inside `d_cut`) runs 206 → 347 ms
  with `shadows` 13 ms. The dispatch + readback floor is ~2 ms (`shadows` sits on it to
  ~4 k bodies; `compute` at N = 1 000 is ~13 ms).

## API

```python
import numpy as np
import ittyon

fac = ittyon.extract_facets(template_vertices)  # hull -> coplanar facets
soup = ittyon.build_soup(pos, quat, typeid, fac, colors)  # flat-shaded soup
#                        alphas=[1.0, 0.05]  <- per-type opacity (optional)

view = ittyon.look_at(center, center + view_dir, (0, 0, 1))  # ortho camera:
# the eye is the image-window center; only it and the view direction matter
light = ittyon.key_light_dir(view)  # OVITO's default headlight
occ, S = ittyon.compute(pos, quat, fac, light)  # exact AO + shadows (GPU)
#                    alpha=per_body_opacity  <- one-alpha physics (optional)

vfov = ittyon.fit_vfov(box_w, box_h, height / width)  # zoomToBox's ortho rule
#       (the vertical half-extent that frames view-space box extents, 0.55 margin)

img = ittyon.render_rgba(  # -> (H, W, 4) uint8, straight alpha
    soup,
    occ,
    S,
    w,
    h,
    view,
    fov_y,  # vertical half-extent of the view, in world units
    light,
    light_scale=ittyon.AO_LIGHT_SCALE,
    sky=ittyon.AO_SKY,
    # edges=fac, edge_width=0.05  <- facet ink (optional, scene units)
)
```

The renderer is **orthographic only**, so the projection is not part of the API:
`render_rgba` composes it from `fov_y` (OVITO's ortho `Viewport.fov` — the view spans
`-fov_y..+fov_y` vertically and `±fov_y·w/h` horizontally) and from the soup's
view-space depth span, so there is no aspect or near/far to pick and the scene can never
clip itself. Geometry behind the image plane (through the eye) is not drawn, matching
tachyon's ortho rays, which only register hits at `t > 0`.

`render_rgba` takes any flat `occ`/`S` arrays, so tests (and callers) can inject known
values; `compute`'s arrays are indexed in the same body-major triangle-slot order the
soup carries per vertex (one shade per facet, replicated across its fan). Requires
numpy, scipy, rowan (quaternions), coxeter (the template hull's coplanar facets), and
wgpu. The GPU kernels live in standalone, lintable files composed verbatim at import:
`src/ittyon/ao.wgsl` (the AO + shadow physics), `src/ittyon/neighbors.wgsl` (its
cell-list query, pulled in by a `// #include` line that `ittyon.load_wgsl` expands) and
`src/ittyon/raster.wgsl` (the raster shader).

## Interactive view (`uv sync --group view`)

The gui lives in [`gui/`](gui) — a separate package with no role in the `ittyon`
distribution, consuming only the public renderer API: **buffers in** (`soup`, `occ`,
`S`), **camera controls back out** (view matrix, fov, light, into `ittyon.Raster.draw`
and the shadow refresh). The one-liner:

```python
from gui import view

view(pos, quat, typeid, fac, colors, title="ittyon")  # blocks until closed
```

opens a rendercanvas window (the **wx** backend): left-drag orbits the scene and the
wheel zooms, with OVITO's own navigation math — the constrained `OrbitMode::modifyView`
turntable (5/height rad per pixel, poles clamped) and `ZoomMode::zoom`'s ortho rule
`fov *= exp(−1e-3 · angleDelta.y)` [8] (wheel rate calibrated per platform to wx's
rotation units; note macOS "natural scrolling" may flip the zoom direction vs OVITO —
see `gui/camera.py`). The scene is assumed centered at the origin, so there is no
panning: zooming changes the orthographic `Viewport.fov` in world units. AO is computed
once (it does not depend on the light); shadows follow OVITO's camera-locked key light
and are refreshed by a shadows-only dispatch (`ittyon.shadows`) once a navigation
gesture settles — ~9 ms on the full 13 824-body frame (grid cell lists; was ~53 ms with
the plain O(N²) scan), while raster frames take ~4 ms. How the moving-frame shadows
behave is the `MODE` constant at the top of `gui/window.py` (a code choice, not a UI
control): **"live"** re-runs the shadows-only dispatch in every moving frame — each
frame is then byte-identical to `render_rgba` and nothing pops at all — while
**"freeze"** rasterizes the settled shadows during motion (196 fps at 13 824 bodies) and
pops the refresh in at settle. For embedding, `gui.Viewer` takes the buffers directly
(`soup`, `occ`, `S`, plus a `shadows(light) -> S` callback bound to your scene) and
drives any RenderCanvas (the tests drive one offscreen); `gui.OrbitCamera` is the pure
camera math.

### The sidebar: swappable tiles

`view` opens the full window — the render canvas on the left and a tile sidebar on the
right, two separate windows in one wx frame (`gui.MainWindow`), so the canvas keeps its
own event surface (orbit/zoom) and the sidebar its own widgets. The sidebar
(`gui.Sidebar`) is a scrolling stack of *tiles*: one `gui.Tile` subclass per panel,
swappable at runtime — `add`, `insert`, `remove`, `replace`, `move`, `clear` — where a
tile can hold widgets, text, or anything else wx can show. Each tile rides in a
`TileFrame` — a thin, drawn rounded rectangle (1 px stroke, ~⅓-row corners) — sized to
the sidebar's width *exactly*: the column reports a zero horizontal scroll rate and its
content wraps or shrinks, so a horizontal scrollbar cannot appear. All measures are
typographic (`gui.Units`, the system monospace font): widths in characters, heights in
text rows — `TextTile(..., rows=4)` is a four-line tile, the boxes are six characters
wide, the sidebar itself defaults to `WIDTH_CHARS` = 30 characters — so the layout
scales with the font and the display.

```python
from gui import MainWindow, OpacityTile, RenderTile, Scene, TextTile, Tile, view
import wx

view(pos, quat, typeid, fac, colors, tiles=False)  # plain view-only window
view(pos, quat, typeid, fac, colors)  # canvas + standard sidebar

scene = Scene(pos, quat, typeid, fac, colors, alphas)  # the window's scene binding
win = MainWindow(scene, tiles=[TextTile("drag orbits; the wheel zooms")])
win.sidebar.add(OpacityTile(scene.alphas, on_change=my_handler, colors=colors))
win.run()


class HelloTile(Tile):  # the extension point
    def build(self, parent):  # create widgets, return one
        self.window = wx.StaticText(parent, label="hello")
        return self.window


win.sidebar.replace(win.sidebar.tiles[0], HelloTile())  # swap in place
```

The standard set (mounted by default, wired to the window's `scene` and `viewer`):

- **`RenderTile`** — two text boxes for the resolution and a *Render PNG…* button that
  renders through `scene.render` at the **current camera** (`render_rgba`'s exact path,
  fresh shadows for the view's key light) and saves it where an OS save dialog says
  (`ittyon.write_png`, stdlib; a cancelled dialog cancels the render; the outcome is
  reported inside the tile). `fov` stays the vertical half-extent, so a render whose
  aspect differs from the window shows more or less sideways, as OVITO renders.
- **`OpacityTile`** — one slider per particle type (a color swatch each), the per-type
  `alphas` of `build_soup`/`compute`. While a slider drags, only the soup's display
  alphas are re-uploaded (`Raster.set_soup`: one buffer write, no pipeline churn); when
  the gesture settles, the AO + shadow dispatch re-runs so the one-alpha physics —
  translucent occluders weighting the occlusion product, translucent blockers
  transmitting `1 − alpha` of the shadow light — matches the display again. The
  transient is the same deal as the window's frozen shadows while orbiting: exact at
  settle.

## Validation (`.venv/bin/python -m pytest`)

- **Against Monte-Carlo**: polygon projected solid angle, whole-hull occlusion
  (below/above/straddling/oblique placements) and the all-faces signed-PSA identity: all
  within 4σ of cosine-weighted sampling, plus the far-field and whole-horizon limits.
- **Against brute force**: the shadow slab test vs Möller–Trumbore over every hull tri
- **The neighbor query changes no result**: the grid cell lists are supersets of the
  kernel's own cull balls, so the dispatch matches the NumPy reference exactly on every
  opaque shadow decision (with alpha, S carries only the f32 ulp of the alpha upload)
  across templates, per-type alphas and light directions including light ∥ z
  (`bench/ao_neighbors.py` re-checks and re-times it).
- **Against an independent NumPy reference**: the float64 port of the same math in
  `tests/conftest.py`; the GPU agrees on accessibility to < 1e-4 (8-bit output resolves
  ~4e-3) and on every shadow decision.
- **Against exact-union MC**: on dense clusters the union stays below the clamped sum
  (Kontkanen–Laine 2005 bound) and the product rule stays within [max term, clamped
  sum]; on sparse scenes the engine matches the union directly.
- **Byte-exact rendering**: hand-computed `medium_shader` and `full_shader` values
  (including the `C·0.3` buried floor, the MINCONTRIB gate, truncating quantization on
  x.5 values, transparent/opaque background, k/4 coverage alphas) and an end-to-end
  triangle-slot wiring check, and facet-uniform shading (one flat color per face).
- **Ortho camera**: framing and linearity checked through rendered pixels, moving the
  eye along the view axis changes no byte, depth ordering of stacked bodies, and
  geometry behind the image plane clips (tachyon's `t > 0` ortho rays).
- **Translucency** (`tests/test_transparency.py`): the one-alpha physics against the
  float64 reference, single-layer and over-operator exactness, the opaque-MSAA-edge
  regression, order independence and eye-distance invariance to the byte, two-layer
  bounds, scene-scale parity against an exact sorted painter (float64), facet-ink
  invariants, and the GUI's fullscreen composite vs the CPU composite.

## Translucency and facet edges

Per-type opacity (`build_soup(..., alphas=...)`), the matching per-body physics
(`compute(..., alpha=...)`: translucent occluders weight the AO product and transmit
`1-alpha` of the shadow light, Tachyon's `shadowfilter` rule) and rendering through
weighted blended OIT — two MSAA passes plus a composite, no geometry sorting, exact
alpha per sample, byte-identical to the plain renderer when every alpha is 1. The design
and its error bounds live in `render.py`'s docstrings; the validation numbers live in
`tests/test_transparency.py`. Passing the soup's `Facets` template as `edges=` draws an
`edge_width` (scene units) black facet-boundary line on the opaque bodies: an analytic
facet-plane distance with exact pixel-area coverage, color only.

## Scope (deliberately minimal)

Included: the exact AO + shadow kernel, the Tachyon raster semantics under one
orthographic camera, one convex template per scene (per-type *colors and opacities*
still select by typeid), the multiplicative occluder rule, opaque or translucent bodies,
transparent or white background, optional facet-edge ink.

The backend is TRIANGLE-based throughout: the kernel's template buffer, its occluder and
slab loops, the shading slots and the soup all speak the hull facets' fan triangles
(`slot = body · T + triangle`), so the kernels — and their memory access patterns —
specialize on triangle-triangle pairs, ready for mixed scenes. Flat shading still
samples one point per coplanar facet (its centroid) and replicates the value across the
fan — uniform shading across a face's simplices — so the *only* facet-indexed kernel
data is the K sample points; the polygons themselves feed just the ink pass. Planned,
noted where it bites: **several different convex templates in one scene** (per-body slot
bases, per-template triangle tables with their own `T_t` strides and `r_b`/`d_cut` — the
grid query takes the scene *maxima* and stays a superset, which is exactly why
`neighbors.wgsl` is kept physics-free and template-agnostic) and **analytic spheres**
(never meshed, not for the render and not for the AO/shadows: exact sphere-sphere and
sphere-triangle occlusion/shadow equations, in `SPHERES.md`).

## Sources

Every constant in the shading-model table above was checked against these (line-level
claims against the actual code, defaults against the current documentation):

1. OVITO 2.9.0, `src/plugins/tachyon/renderer/TachyonRenderer.cpp` — the open-source
   Tachyon plugin (the renderer moved into closed-source OVITO Pro in the 3.x line; the
   values that Pro documents today still match). Confirms `getTachyonTexture` (ambient
   0.3, diffuse 0.8, specular 0), the gray light of intensity
   `defaultLightSourceIntensity` (default 0.9), `rt_rescale_lights(scene, 0.2)`, the sky
   color `ambientOcclusionBrightness` (default 0.8), full vs medium shader selection,
   and `rt_camera_zoom(0.5/fov)` in the orthographic branch (`0.5/tan(fov/2)` in the
   perspective branch, which this renderer dropped):
   <https://gitlab.com/jamestiotio/ovito/-/blob/v2.9.0/src/plugins/tachyon/renderer/TachyonRenderer.cpp>
2. Tachyon 0.99 as bundled with OVITO — `tachyon.h` (`MINCONTRIB 0.001959`, the
   `rt_camera_zoom` semantics), `trace.c` (`(int)(c*255.0)` + clamp, no gamma),
   `shade.c` (`medium_shader`/`full_shader`, the `inten > MINCONTRIB` gate, the AO `2/N`
   prescale whose unoccluded expectation is 1), `triangle.c` (`tri_normal` flips the
   normal toward the incoming ray), `light.c` (a directional light's `shade_diffuse`
   returns the raw `N·L`), `camera.c` (`py = 1/zoom`, so OVITO's ortho `zoom = 0.5/fov`
   yields an image height of `2·fov`, the vertical half-extent; `cam_orthographic_ray`
   fires parallel rays from the image plane through the camera position —
   `projcent = center` — and, with `intersect.c`, only registers `t > 0` hits):
   <https://github.com/Compizfox/ovito-tachyon/tree/master/src/3rdparty/tachyon/tachyon>
3. OVITO Python reference, `ovito.vis.TachyonRenderer` — current Pro defaults
   (`direct_light_intensity` 0.9, `ambient_occlusion_brightness` 0.8):
   <https://docs.ovito.org/python/modules/ovito_vis.html#ovito.vis.TachyonRenderer>
4. OVITO manual, *Render settings → Effects → Light direction* — "The default direction
   is 10° latitude and −10° longitude", positive latitude up, positive longitude right:
   <https://docs.ovito.org/reference/rendering/render_settings.html>
5. OVITO core sources — `viewport/Viewport.h` ("Vertical camera angle in radians ... if
   the viewport uses a perspective projection", and the ortho `fov` "in world units"),
   `viewport/Viewport.cpp` (`Matrix4::ortho(-fov/aspect, ..., -fov, fov, ...)` — the
   ortho `fov` is the vertical half-extent; `zoomToBox`'s `0.55` framing factor and
   camera-at-box-center; `computeProjectionParameters` derives znear/zfar from the
   view-space scene box), `rendering/RenderSettings.cpp` (background `Color(1,1,1)`,
   "Transparent background" = `generateAlphaChannel`):
   <https://github.com/Compizfox/ovito-tachyon/tree/master/src/ovito/core>
6. Lambert's 1760 polygon formula, restated in modern terms by Heitz 2022, "Real-Time
   Shading with Free-Form Planar Area Lights Using LTCs", JCGT 11(1), and Arvo 1995,
   "Vertex-Based Formulations of Irradiance from Polygonal Sources":
   <https://jcgt.org/published/0011/01/01/>
7. Kontkanen & Laine 2005, "Ambient Occlusion Fields", I3D '05, sec. 4.3 —
   `max(Aa,Ab) ≤ Aab ≤ Aa+Ab` and `1 − Aab = (1 − Aa)(1 − Ab)`:
   <https://users.aalto.fi/~laines9/publications/kontkanen2005i3d_paper.pdf>
8. OVITO `NavigationModes.cpp` (constrained `OrbitMode::modifyView`: speed
   `5/window_height`, `deltaTheta = speed·dx`, `deltaPhi = −speed·dy`, phi kept in
   `(ε, π−ε)`; `ZoomMode::zoom` ortho branch `fov *= exp(−1e-3·steps)`), and
   `ViewportInputMode::wheelEvent` (`steps = angleDelta.y()`, 120 per notch):
   <https://github.com/Compizfox/ovito-tachyon/tree/master/src/ovito/gui/base/viewport>
