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
    capsules=ittyon.box_capsules([8, 8, 8, 0, 0, 0]),  # cell outline (optional)
)
```

`docs/examples/pentagonal_prisms.py` is the same pipeline end to end, reading the 13
824-prism GSD frame `268.gsd` (type 0 `#71618D` opaque, type 1 `#FF9B7D` at opacity 0.05
— a 95%-transparent ghost pile seen through the opaque one, ortho camera framed by
`zoomToBox`'s rule) and writing a PNG.

`docs/examples/gsd_read.py` is that same frame through the GUI's GSD reader (`gui.gsd`,
see *Interactive view*): `--pick` chooses the trajectory with the NATIVE OS file dialog,
`--frame` the frame, `--alpha 1=0.05` ghosts a type, and the colors come from the type
palette — or `--view`/`--view --pick` to open it live.

`docs/examples/fcc.py` is the analytic-sphere counterpart: a 7x7x7 conventional-cell FCC
supercell (1 688 spheres on the even-sum lattice, nearest neighbors exactly a/sqrt(2)
apart, so the spheres of radius a/(2 sqrt 2) TOUCH — the tight packing that makes every
contact exact), two colors on the corner and face-center sublattices aliasing ONE
`ittyon.sphere` template, shaded per pixel and written to a PNG, or opened live with
`--view`.

`docs/examples/cubes_and_spheres.py` MIXES the two kinds: a B2 (CsCl) block — cubes on
the corner sublattice, analytic spheres on the body centers, ONE template per type
(`ittyon.extract_facets` and `ittyon.sphere`, picked per body by `tindex`) — sized so
every sphere meets its 8 cubes exactly on the body diagonals (cube side s = a/2, sphere
radius (a − s)·√3/2, so d = a√3/2 = R_cube + r is a point contact) and nothing else
touches. The buffers split by kind: `build_soup` emits the cubes' triangles and
`compute` shades their facets at the centroids (12 slots per cube, none from the
spheres), `build_sprites` + `PixelScene` shade the spheres per pixel (never meshed), and
the pair kernels meet both ways — polygon fans and clipped caps occlude each cube facet,
exact quadratics against the cubes' planes and cap pairs shade each sphere fragment.
`--sphere-frac` loosens the contact, `--alpha-s` ghosts the spheres, `--edges` inks the
cubes' facets, `--view` opens it live.

Every example also draws its simulation-box outline as black capsules (0.15% of the
box's space diagonal, `gui.gsd.scene_from(box=False)` to omit): `gsd_read`/
`pentagonal_prisms` take the cell from the frame's `configuration/box` (`gui.gsd` draws
it by default too) and `fcc`/`cubes_and_spheres` draw their crystal block's own bounding
box. `docs/examples/fcc_bonds.py` draws capsule BONDS between the nearest-neighbour
sites of a shrunk-sphere FCC lattice -- and its `--view` window's Bonds checkbox
exercises the live add/remove path (`Viewer.set_buffers(capsules=...)` ->
`Raster.set_capsules`: one buffer rewrite, a fresh buffer only when the count grew).

## Capsules (bonds, cell outlines)

`ittyon.build_capsules(p0, p1, radius, colors)` is a flat array of opaque
spherocylinders (bonds, the cell's edges) the raster draws analytically — the exact
orthographic ray-spherocylinder hit and normal, never a mesh (fresnel's
[`IntersectCylinder.h`](https://raw.githubusercontent.com/glotzerlab/fresnel/0f04c9fc312059665c4f3075be8589b2f952fe08/fresnel/common/IntersectCylinder.h))
— at `a(p) = S(p) = 1`: no AO, no shadows, no dispatch, occlusion through the depth test
only, both ways. `ittyon.box_capsules(box, radius)` fills it with a cell's 12 edges from
the GSD `configuration/box` 6-vector `[Lx, Ly, Lz, xy, xz, yz]`
([the GSD spec](https://gsd.readthedocs.io/en/v5.0.1/python-module-gsd.hoomd.html)):
lattice vectors `a1 = (Lx,0,0)`, `a2 = (xy·Ly, Ly, 0)`, `a3 = (xz·Lz, yz·Lz, Lz)`,
corners `center + (±a1 ±a2 ±a3)/2`, edges the corner pairs differing in one sign. The
silhouette is antialiased by a distance ramp (no closed form exists for pixel-rect ∩
stadium): exact interior/exterior shortcuts, the straight-edge box filter on the sides,
tangent-plane at the cap arcs (< ⅛ MSAA sample past ≈1.3 px projected radius; 2D-MC
validated, worst ≈0.04 sample). `Raster.set_capsules` swaps them at any count — the live
add/remove bonds path (`Viewer.set_buffers(capsules=...)`), one buffer rewrite.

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

- **Occlusion** (`ao.wgsl`, driven by `ao_gpu.py`). Per shaded point, per occluder; the
  occluder's KIND picks the exact closed form.
  - *Polyhedron*: only the *front-facing* triangles can be hit (convexity), and AO
    integrates over the upper hemisphere only, so each front triangle is clipped to the
    horizon half-space `{(x−p)·n ≥ 0}` and summed with the Lambert (1760)
    projected-solid-angle edge formula [6]: one `atan2` per edge, exact for any planar
    polygon. The clip is folded into the edge sum: a triangle crossed by a plane keeps
    one entry and one exit crossing, so the clipped sum is the surviving edges plus a
    single horizon chord. The template is carried as its hull facets' fan triangles —
    the triangles of one facet sum to the polygon exactly, which is what the float64
    polygon reference checks the kernel against.
  - *Sphere* (`SPHERES.md`): the exact horizon-clipped cap — the apparent disk
    (`sinθ = r/d`) intersect the shaded hemisphere, bounded by the clipped cap's small
    circle and the horizon great circle, each arc's extent a closed form (E13, with
    E18's cancellation-free assembly near the horizon). The branches are exact too:
    unclipped `(r²/d²)(n·u)` (E4), enclosure `1`, fully below `0` (E14). The popular
    `(r²/d²)max(0, n·u)` shortcut is *not* the hemisphere-clipped integral (unbounded
    relative error in the straddling band) and is not used.
  - Per-occluder terms combine multiplicatively, `occ = 1 − Πⱼ (1 − occⱼ)` (never fully
    blackens a buried facet); the product rule and its `[max term, clamped sum]` bracket
    are Kontkanen & Laine 2005, sec. 4.3 [7]. Occluders beyond `d_cut = 3 · 2·r_j` — the
    OCCLUDER's own bound — are culled (each contributes < (r_j/d)²; SPHERES.md E20).
- **Shadows**. A directional light makes `S` constant across a triangle: `S = 0` iff
  some body crosses `p + tL` for `t > 0`, decided by the exact slab test against a
  polyhedron's triangle planes (each hull facet's plane, once per fan triangle — repeats
  leave the interval overlap unchanged) or the exact quadratic against a sphere (E25,
  the same HIT_EPS touching-contact semantics). Self-shadowing never applies to convex
  bodies: a sphere never occludes its own surface.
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
  physics-free and template-agnostic. Mixed radii change nothing here: the grids are
  built from the scene MAXIMA (`r_b`, `d_cut`) -- a superset -- and each pair's own cull
  (the occluder's `6·r_j`) does the exact work. Cell-list history, measured on the 13
  824-body frame with the pre-triangle polygon engine (Apple M1 Pro, wgpu 0.33; the
  current engine's absolute numbers are in Discretization below): the plain `O(N²)` scan
  the grid replaced took `compute` 289 / `shadows` 53 ms; with cell lists 222 / 9.2 ms,
  so about half of `compute` is the per-occluder Lambert/slab math of the ~229 occluders
  inside `d_cut` — work no neighbor structure can remove, making 2× its hard ceiling.
  CPU-built freud CSR lists (273–909 ms, 20–97 MB at the same N) were benchmarked and
  rejected: the list build alone exceeds the entire GPU baseline. Reproduce with
  `bench/ao_neighbors.py`.
  - *Per-body AO candidates* (`ao_gpu._ao_candidates`, bindings 10–11, `ao_body_scan`).
    The facet dispatch has one thread per facet, so walking the 3D AO block per sample
    point is cheap; a sphere fragment is one thread per PIXEL -- millions -- and the
    same walk re-derives the same ~1 000-body block for every one of them, while only
    the ~150 bodies inside the pair cull (`6·r_j`) can contribute at all. So
    `PixelScene` resolves the walk ONCE PER BODY into a compact CSR list: a k-d tree
    radius query (`d_cut + r_i`, so every surface point of the body is covered -- a
    superset, the per-pair culls still decide), one lexsort into the block walk's own
    order (cell-major, ascending id in a cell), and the ids the walk would have visited
    minus the ones that are provably a factor of exactly 1.0. Dropping a `1.0` multiply
    is exact and the order is the walk's, so the list changes no bit of the result —
    only the ~4× enumeration overhead and the 342-cell walk disappear. It is
    light-INDEPENDENT (built once, lazily on the first sphere draw: `compute`'s
    polyhedron dispatch never asks for it) and costs ~48 ms + 1.1 MB at the FCC's 1 688
    bodies (`scipy.spatial.cKDTree` + one `lexsort` over 282 k entries, 167 candidates
    per body). The shadow half keeps its per-fragment 2D block query: that block is 7×7
    cells holding a handful of bodies, so a per-body column list (`r_i + r_b` in
    projection) would be a ~4× wider superset of something already cheap.
- **Discretization**. Two contracts, one per body kind.
  - *Polyhedra* flat-shade: one shade per FACET, one slot per TRIANGLE. Each coplanar
    facet is sampled once, at its centroid, and the kernel replicates that (occ, S) to
    every triangle of the facet's fan -- the soup's slots (`slot = body · T + triangle`)
    stay uniform within a planar face, so a subdivided facet never shows a seam. The
    occluder/blocker geometry, the template buffer and the soup are triangles throughout
    (triangle-major, the representation the pair kernels specialize on); the original
    polygons survive in exactly one place, the facet-boundary ink, keyed by the hull's
    coplanar facets so a fan subdivision draws no edge of its own.
  - *Spheres* have no facets and no slots (`T = 0`): every surface point has its own
    shade, so the sphere fragments shade themselves -- in TWO passes, so the pair
    physics (the expensive part) runs only for the surfaces that won each MSAA sample.
    Pass 1 (cover) solves each fragment's exact orthographic hit (E27/E28) ONCE and
    writes its per-sample depth, the E30 coverage (the alpha-to-coverage mask source),
    the coverage revealage (trans scenes), its BODY ID into a multisampled u32 target
    and a 1 into the color target's alpha channel -- no shaded color, no physics; the id
    write rides the same depth test and mask the color write would, so the target holds,
    per sample, the sphere that WON it, and the alpha write ORs the sphere's coverage
    into the triangles' (both plain 0/1 per sample), so the resolved alpha is the opaque
    layer's exact per-sample union -- never a composition of two independently averaged
    coverages, which errs by up to 64/255 wherever a sphere rim covers the MSAA samples
    a triangle edge misses. Pass 2 (shade) redraws the sprites in REVERSE instance
    order, depth-tested less-equal without write (the test value relaxed a few ulps: the
    two entry points compile the depth expression independently, and a 1-ulp difference
    would make a winner fail against the depth it stored itself), and a fragment runs
    the pair scan -- the physics shared verbatim from `pairs.wgsl` at its own hit point
    -- ONLY when its body owns a sample of the pixel; hidden fragments (7 of 8 where the
    quads overlap in a close packing) exit after four texture loads. The resolved bytes
    are IDENTICAL to the former single pass: the depth/coverage/revealage are written by
    the same expressions under the same strict-less test in pass 1, and the reversal
    restores the first-drawn tie-break. The sphere is never meshed, for any pass, and
    its silhouettes AA exactly like the engine's triangles (k/4 per-sample coverage).
  - Measured cost of the triangle switch (prisms, K = 7 -> T = 16, this machine, medians
    of 5): the synthetic 13 824-body prism lattice runs `compute` 66 -> 109 ms (~1.7x: T
    front tests and edge sums per occluder where K polygons sufficed) with `shadows` 8.3
    ms; the denser 13 824-body `268.gsd` frame runs 206 -> 347 ms with `shadows` 13 ms.
    The dispatch + readback floor is ~2 ms (`shadows` sits on it to ~4 k bodies;
    `compute` at N = 1 000 is ~13 ms). The FCC example's 1 688 spheres render in under a
    second (per-pixel AO at 1280x960 dominates).
  - *Sphere fragment cost*, measured by ablating the fragment body (FCC blocks at
    640x480; the machine was loaded, so the ratios matter, not the absolute ms): the
    per-body AO list took the 1 688-sphere frame 162 -> 77 ms (the AO scan alone was 121
    ms of it and is now ~36), the shadow scan's exact early-out (`S` reaches exactly 0
    on an opaque blocker and no later pair can recover it) 77 -> 63 ms, and the merged
    hit plus the E30 interior/outside shortcut 63 -> 60 ms; caching render pipelines
    across one-shot `render_rgba` calls (`render._PIPES`) removed the ~3-5 ms rebuild
    per call. Interleaved old/new (medians of 9, one process, the same scenes): **172
    spheres 54 -> 23 ms and 1 688 spheres 158 -> 60 ms at 640x480** (2.3x / 2.6x), 1 688
    spheres at 1600x1200 652 -> 239 ms (2.7x), and the offscreen interactive frame of
    the same 1 688 spheres **146 -> 54 ms** fixed-camera, **142 -> ~60 ms** mid-drag
    (the drag also refreshes the light tables: `set_light` is ~0.3 ms, no list rebuild).
  - *Winner-first shading* (the two sphere passes above; this machine, interleaved
    old/new, medians of 7): the FCC 1 688-sphere block renders 320x240 **26 -> 13 ms
    (2.0x)**, 640x480 **59 -> 22 ms (2.7x)**, 1280x960 **152 -> 57 ms (2.7x)**,
    2560x1920 **504 -> 189 ms (2.7x)**, and the fixed-camera interactive frame **52 ->
    17 ms (3.1x)**; the sparser 666-sphere block gains 1.4-1.9x (its quads overlap less,
    so less hidden physics to skip). Output bytes are identical on every checked scene.
    Frame anatomy afterwards (1 688 spheres, 640x480): ~13 ms raster floor + ~3 ms
    candidate enumeration + ~4 ms AO closed forms + ~4 ms shadow scan -- the physics is
    no longer the dominant term, and pruning the candidate list further (the per-pair
    support lens `cos psi >= max((R - r_j)/D,
    (D^2 + R^2 - d_cut^2)/(2 R D))`, exact
    but capped by the ~40 % of candidates with a nonzero term at a typical direction) is
    worth single-digit ms. The earlier REJECTED depth-prepass experiment (60 -> 28 ms)
    moved 11 of 76 800 pixels at exact contacts because its second pass tested the
    QUAD's interpolated depth; the shipped scheme stores and compares the same per-pixel
    hit depth (with a few-ulp relaxation) and moves none.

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
    # capsules=ittyon.box_capsules(box)  <- cell outline / bonds (optional,
    #                                       no physics: a = S = 1, depth only)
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
soup carries per vertex (one shade per facet, replicated across its fan; sphere bodies
contribute no slots). Requires numpy, scipy, rowan (quaternions), coxeter (the template
hull's coplanar facets), and wgpu. The GPU kernels live in standalone, lintable files
composed verbatim at import: `src/ittyon/ao.wgsl` (the facet dispatch),
`src/ittyon/neighbors.wgsl` (its neighbor queries — the 3D AO block walk and the 2D
shadow block walk the facet dispatch runs, plus the per-body AO candidate list the
sphere fragments iterate — pulled in by a `// #include` line that `ittyon.load_wgsl`
expands) `src/ittyon/pairs.wgsl` (the pair physics BOTH modules share verbatim) and
`src/ittyon/raster.wgsl` (the raster shader: triangles, sphere sprites and capsules).

## Interactive view (`uv sync --group view`)

The gui lives in [`gui/`](gui) — a separate package with no role in the `ittyon`
distribution, consuming only the public renderer API: **buffers in** (`soup`, `occ`,
`S`), **camera controls back out** (view matrix, fov, light, into `ittyon.Raster.draw`
and the shadow refresh). The one-liner:

```python
from gui import view

view(pos, quat, typeid, fac, colors, title="ittyon")  # blocks until closed
```

opens a rendercanvas window (the **wx** backend): left-drag orbits the scene, the wheel
zooms — sphere scenes included (`docs/examples/fcc.py --view`; the `PixelScene`'s
light-dependent tables follow the camera-locked key light exactly like the shadows do) —
and on a 4D scene SHIFT-drag turns the system through the fourth dimension (below) —
with OVITO's own navigation math — the constrained `OrbitMode::modifyView` turntable
(5/height rad per pixel, poles clamped) and `ZoomMode::zoom`'s ortho rule
`fov *= exp(−1e-3 · angleDelta.y)` [8] (wheel rate calibrated per platform to wx's
rotation units; note macOS "natural scrolling" may flip the zoom direction vs OVITO —
see `gui/camera.py`). The camera orbits the SCENE's bounding-box center (the initial
frame projects it dead center, however far it sits from the origin), so there is no
panning: zooming changes the orthographic `Viewport.fov` in world units. AO is computed
once (it does not depend on the light); shadows follow OVITO's camera-locked key light
and are refreshed by a shadows-only dispatch (`ittyon.shadows`) once a navigation
gesture settles — ~9 ms on the full 13 824-body frame (grid cell lists; was ~53 ms with
the plain O(N²) scan), while raster frames take ~4 ms. Sphere scenes shade per pixel,
but only the samples each sphere WON (the two sphere passes): an offscreen 640x480 frame
of the FCC's 1 688 spheres is ~17 ms fixed-camera (was ~52 ms when every overlapping
fragment ran the physics) and ~18 ms mid-drag (the drag also rewrites the light tables:
`PixelScene.set_light`, ~0.3 ms, no candidate-list rebuild — the AO list is
light-independent). How the moving-frame shadows behave is the `MODE` constant at the
top of `gui/window.py` (a code choice, not a UI control): **"live"** re-runs the
shadows-only dispatch in every moving frame — each frame is then byte-identical to
`render_rgba` and nothing pops at all — while **"freeze"** rasterizes the settled
shadows during motion (196 fps at 13 824 bodies) and pops the refresh in at settle. For
embedding, `gui.Viewer` takes the buffers directly (`soup`, `occ`, `S`, plus a
`shadows(light) -> S` callback bound to your scene) and drives any RenderCanvas (the
tests drive one offscreen); `gui.OrbitCamera` is the pure camera math.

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
from gui import MainWindow, RenderTile, Scene, TextTile, Tile, view
import wx

view(pos, quat, typeid, fac, colors, tiles=False)  # plain view-only window
view(pos, quat, typeid, fac, colors)  # canvas + standard sidebar

scene = Scene(pos, quat, typeid, fac, colors, alphas)  # the window's scene binding
win = MainWindow(scene, tiles=[TextTile("drag orbits; the wheel zooms")])
win.sidebar.add(
    RenderTile(
        lambda w, h: scene.render(win.viewer.cam.view(), win.viewer.cam.vfov, w, h)
    )
)
win.run()


class HelloTile(Tile):  # the extension point
    def build(self, parent):  # create widgets, return one
        self.window = wx.StaticText(parent, label="hello")
        return self.window


win.sidebar.replace(win.sidebar.tiles[0], HelloTile())  # swap in place
```

The standard set (mounted by default, wired to the window's `scene` and `viewer`):

- **`GSDTile`** (from `gui.gsd`) — the **file-picker tile**, two text rows high: a
  read-only field with the loaded file's name (full path and frame in its tooltip)
  beside an *Open…* button that opens the **native OS file dialog**, and one status line
  with the body counts or the read error. The chosen frame swaps into the **live
  window** (`MainWindow.load` → a new `Raster` at any vertex count, the camera keeping
  its vantage and re-framing on the new extent — nothing closes; the per-body edits and
  the selection reset, the cell text stays); a read error stays on the status line. The
  reader opens every trajectory **read-only** (`mode="r"`, pinned by a test) and keeps
  the frame's own `gsd.hoomd.Frame` object (`GSDFrame.gsd_frame`, every `particles.*`
  property and the `log` dict materialized at read time) — the expression cell's `frame`
  binding, never a re-read.
- **`RenderTile`** — two text boxes for the resolution and a *Render PNG…* button that
  renders through `scene.render` at the **current camera** (`render_rgba`'s exact path,
  fresh shadows for the view's key light) and saves it where an OS save dialog says
  (`ittyon.write_png`, stdlib; a cancelled dialog cancels the render; the outcome is
  reported inside the tile). `fov` stays the vertical half-extent, so a render whose
  aspect differs from the window shows more or less sideways, as OVITO renders.
- **`ExpressionSelectionTile`** (from `gui.edit`) — a multi-line **cell of Python**
  whose *last expression* is the selection: one boolean per particle, evaluated by
  `gui.expr.evaluate` with `frame` (the whole loaded `gsd.hoomd.Frame` —
  `frame.particles.typeid`, `frame.particles.mass`, `frame.log['grain/polar_deg']`,
  whatever the file holds), `np` and `N` bound. The cell runs **live**: once at mount,
  again 0.35 s after every burst of typing (Ctrl+Enter runs it at once; plain Enter
  makes a newline — no run button, the settle *is* the run), the status line saying
  `n / N selected` or the error — and while a half-typed cell errors, the **last good
  selection stays in force**. A *highlight* checkbox (on by default) tints the selection
  65 % toward `#F9F871` — display only, one color-column upload, no physics. The cell is
  **real Python in process**: statements may precede the selecting expression, and the
  trust model is the same as running any script on your own data.
- **`ModifyPropertyTile`** (from `gui.edit`) — one **fixed value** for one property,
  made **live** on the current selection by an explicit Apply: *scale* (a factor of the
  body size) or *opacity* (0…1). From then on the edit **follows the selection** — the
  OVITO pipeline behavior: every new mask the cell selects re-derives the live value
  onto it (`gui.edit.SceneEdits`), the selection that lost it gives it back, values
  never compound, and Reset clears the live state. Values are typed and validated on
  Apply — no sliders. **Scale keeps the physics exact**: each (type, scale) group
  becomes its own congruent template (`ittyon.scale_template` — the scaled copy of a
  template is a template), so the AO/shadow pair kernels meet true geometry at true
  sizes; the edit rebuilds the scene once through the same live-swap path a file load
  takes, holding the framing (`Viewer.set_scene(reframe=False)`). **Opacity is a fixed
  per-particle value**: the per-type alphas stay at 1, the edit writes the per-body
  array (`Scene.set_body_alphas`), and one re-dispatch makes the one-alpha physics —
  translucent occluders weighting the occlusion product, translucent blockers
  transmitting `1 − alpha` of the shadow light — match the display again.

The pair rides in **every window with a sidebar** — custom `tiles=[...]` lists and
subclass overrides of `default_tiles` included (`MainWindow._install` appends it when
the list omits it, never duplicating; `sidebar.remove` opts a window out), and a file
load re-runs the whole standing pipeline on the new frame: the cell re-selects, the live
edits re-derive onto that selection, one scene build carries both.

### GSD trajectories (`gui.gsd`, `uv sync --group view`)

`read_frame` maps one `gsd.hoomd` frame onto the arrays `gui.view` takes — `pos`, `quat`
(w, x, y, z), `tindex` — plus **one template per type** from the frame's
`particles.type_shapes` (the
[GSD shape spec](https://gsd.readthedocs.io/en/stable/shapes.html)): `ConvexPolyhedron`
at rounding radius 0 → `ittyon.extract_facets`, `Sphere` → `ittyon.sphere(diameter/2)`,
and the spec's undefined shape `{}` → a unit-diameter sphere (the fallback the spec
leaves to the viewer — a file with **no `type_shapes` chunk at all** takes exactly this
path for *every* type: gsd materializes a single `{}` as its default, whatever the type
count). Identical shape dicts share one template object (`268.gsd`'s two types are one
prism), so the GPU uploads the geometry once; a shape ittyon cannot draw (rounded, 2D,
ellipsoid, mesh, union) raises naming the type — a wrong template would silently render
a wrong scene. The whole reader is headless and renderer-agnostic; `gsd` itself is
imported lazily with a message that names the fix.

```python
from gui import pick_gsd, read_frame, scene_from, view_gsd, GSDFrame

g = read_frame("268.gsd")  # the last frame: pos/quat/tindex/templates
g.summary()  # "268.gsd: frame 1/1, 13824 bodies (A 7116, B 6708)"
view_gsd()  # OS file dialog -> read -> interactive window
view_gsd("traj.gsd", frame=3, alphas=[1.0, 0.05])
path = pick_gsd()  # the dialog alone: a Path, or None on cancel
scene_from(g, alphas=[1.0, 0.05])  # a gui.Scene, for MainWindow embedding
```

Colors default to a golden-angle palette (`type_colors`: type *i*'s color depends only
on *i*, so types keep their colors across frames and reloads); `MainWindow.load` is the
live swap behind the tile and works for any `Scene`, not only GSD ones. The frame's cell
draws as a capsule outline by default (`scene_from(box=False)` omits it).
`docs/examples/gsd_read.py` is the reader's tour: `--pick` chooses the file with the OS
dialog, `--view` opens the interactive window, and the default renders a PNG offscreen
through `scene_from` + `Scene.render` (`--alpha 1=0.05` ghosts a type, `--frame 3` picks
a frame, `--edges` inks facets).

### Four-dimensional trajectories (4D mode: `charge` = w)

A frame whose `particles.charge` chunk **carries data** is 4D: charge IS the w
coordinate (the property is unused in 3D frames — and gsd writes the schema's zero
default into every file it writes, so a present-but-all-zero chunk is not data: this
repo's own 3D reference files store exactly that, and a charged frame of *polyhedra* is
an ordinary charged 3D trajectory, read 3D; `read_frame(four_d=True/False)` forces the
dimension for the two files the inference cannot know — a zero-w 4D frame, a charged 3D
sphere trajectory). `angmom` is the body's second 4D orientation quaternion — the pair
(`orientation`, `angmom`) is each body's own double versor — carried and unused (spheres
are orientation-free; it is the hook for oriented 4D bodies). The cell is hypercubic
with **L_w = L_x** and draws as the projected 32-edge tesseract outline, which opens
from a plain cube into the classic nested cubes as you turn. 4D mode draws **spheres
only**, by the format's contract: a rotated 4D polyhedron projects to a per-body hull,
not one congruent template (the reader names the type and refuses).

**The math**
([Wikipedia](https://en.wikipedia.org/wiki/Rotations_in_4-dimensional_Euclidean_space),
ported to `gui/versor.py` from hoomd-vector's `DoubleVersor`): every rotation in SO(4)
is **two ordinary quaternions** — `p ↦ q_l ⊗ p ⊗ q_r` on 4-vectors read as quaternions
(w, x, y, z) — with `combine` (the right factor composes in reverse), `inverted`,
`normalized`, `rotate` and the 4×4 matrix, plus `simple(axis, angle)`, the rotation in
the (w, axis) plane (`q_l = q_r = exp(axis·θ/2)`) — the turntable's increment. A 4D
sphere projects to the **equal-radius** 3D sphere (the 4-ball's orthographic silhouette
is the 3-ball), so the projection is an ordinary analytic-sphere scene and the
AO/shadows are the projected 3D view's exact ones — nothing is rendered in 4D, and
nothing needed to change in the renderer.

**The secondary turntable** (`gui.Turntable4D`, SHIFT-drag): its state is the rotation
*pair itself*, composed incrementally from **screen-anchored** increments — drag right
rotates the (w, screen-right) plane, drag down the (w, screen-down) plane, so +w content
flows in the drag's direction. Incremental on purpose: a stateless (w,x)/(w,z) angle
pair composes to a family whose dropped w direction is pinned to the xzw hyperplane
(both planes fix y — whole families of views unreachable), while composed pair
increments leave it for every camera except the one looking exactly along y (where the
two screen axes ARE the pinned family; any orbit step moves them). The turn happens
about the 4D bounding center, so the projected center never moves, and the window frames
once on the **4D bounding ball** (`Scene4D.frame_corners`): every rotation's projection
lies inside it, so no turn ever needs a re-frame.

**Responsiveness at 10k–500k bodies**: a drag event reprojects positions, sprites and
the outline only — 0.4 / 3.9 / 17 ms at 10 000 / 100 000 / 500 000 bodies (the
projection goes through the 4×4 matrix; `Raster.set_sprites` reuses its opaque-first
order when the opacity pattern has not changed, and the sphere winner-id target packs
the body id into its two u16 channels, so a 10^5-body projection's ids shade their own
physics) — while the per-pixel AO candidate lists stay from the previous projection: at
a 4D packing's projected *density* they cost **2.5 s at 10 000 bodies and ~70 s at 100
000** (~600 candidates per body), far too heavy for any per-frame policy. The drag
frames are a deliberate **stale preview** (positions move, shading lags); when the drag
settles (0.15 s) one exact refresh (`rotate(θ, exact=True)` + a rebuilt `PixelScene`)
replaces the physics — `Raster.set_pixel` drops its cached sphere-pass bind groups, so
the new scene's buffers are the ones shaded. A plain orbit or zoom of a 4D scene marks
nothing 4D stale and pays none of it, and `Scene4D.render` is always exact, so the
render tile's PNGs never composite a stale preview. The 4D vantage survives file loads
and edit rebuilds like the camera's az/el does (`scene_from(rotation=...)`), and the
window's turntable resyncs to whatever the new scene was built at.

```python
from gui import DoubleVersor, Scene4D, Turntable4D, read_frame, scene_from, view_gsd

g = read_frame("four-dimensional-hypercubes.gsd")  # charge -> w, is4d
scene = scene_from(g)  # Scene4D at the identity view
scene.rotate(
    DoubleVersor.simple((1, 0, 0), math.pi / 4), exact=True
)  # 45 deg in (x, w)
scene.render(view, vfov, w, h)  # exact projected AO + shadows
view_gsd(
    "four-dimensional-hypercubes.gsd",  # SHIFT-drag turns w live
    rotation=DoubleVersor.simple((1, 0, 0), math.pi / 4),
)
```

`docs/examples/four_dimensional.py` is the format's tour: `--xw/--yw/--zw` pick a
starting hyperplane (`--xw 45` opens the tesseract into the nested cubes),
`--alpha
0=0.05` ghosts the (dense) projection, `--no-box` drops the outline,
`--three-d` forces the 3D read, and `--view` opens the live window with the SHIFT
turntable. The window's status line says "4D" when the loaded frame was read 4D, and the
`GSDTile(four_d=...)` override is read_frame's own.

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
- **4D mode** (`tests/test_4d.py`): the double versor against rowan's own product and
  the 4×4 matrix (combine's reversed right factor pinned), the turntable's
  screen-anchored signs/rate/composition and its reach off the pinned two-angle family
  (with the degenerate along-y camera and the orbit that escapes it), `Scene4D`'s
  projection through the matrix against the pair product, the framing ball bound against
  a sprite-derived reference at any rotation, the tesseract outline against a hand-built
  sign-product/Hamming-edge reference, the charge-detection contract (charged 3D
  trajectories stay 3D, `four_d` overrides, zero-charge forcing), the drag/settle cache
  split with render parity against the hand-projected 3D scene, the all-sphere dispatch
  skipping the engine's throwaway scene build, and the window wiring: SHIFT-drag turns w
  with the camera frozen, the settled frame matches `render_rgba` at the turned
  projection, plain navigation pays no 4D rebuild, the turntable resyncs to pre-turned
  scenes, and the drag never reorders sprites it did not have to.
- **Against an independent NumPy reference**: the float64 port of the same math in
  `tests/conftest.py` (including the MIXED reference: polygon occluders for the
  polyhedra, the exact closed forms for the spheres, per-template slot layout); the GPU
  agrees on accessibility to < 1e-4 (8-bit output resolves ~4e-3) and on every opaque
  shadow decision.
- **Analytic spheres** (`tests/test_spheres.py`, `SPHERES.md`): the clipped-cap
  occlusion vs cosine-weighted Monte-Carlo with the exact ray-sphere predicate (4σ), its
  analytic limits and the `occ <= (r/d)^2` bound; mixed-template scenes vs the float64
  reference (GPU accessibility 1e-4, opaque shadows exact); the raster's interior pixels
  byte-equal to the float64 hand computation under several lights (the hit point, the
  pair AO/shadow, Tachyon's formula); silhouettes with the engine's k/4 per-sample
  coverage (the E30 area as the alpha-to-coverage mask source); ghosts as the exact over
  operator; the FCC example's lattice exactly touching (every nearest-neighbor pair
  a/sqrt(2) = 2r) and its render deterministic; the mixed example's B2 lattice exactly
  touching (every pair closer than a is a cube-sphere contact at a·sqrt(3)/2 = R_cube +
  r), its buffers split by kind (soup vertices and AO slots from the cubes alone,
  sprites from the spheres alone) and its render deterministic.
- **Analytic capsules** (`tests/test_capsules.py`): the flat array and the cell outlines
  (orthorhombic and triclinic, against the GSD lattice-vector corner formula); the
  coverage ramp vs 2D Monte Carlo (shortcuts exact, ramp within an eighth of a sample);
  the exact hit against the spherocylinder SDF (on the surface, no earlier entry, L = 0
  exactly the sphere's t, the end-on axis); and on the GPU the degenerate capsule vs an
  equal sphere sprite (byte-equal interiors), depth compositing, the outline reading
  through a ghost prism, determinism, and `scene_from(box=True)` drawing the frame's
  cell.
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
  invariants, and the on-screen vs offscreen composite parity.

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

Included: the exact AO + shadow kernel for MIXED scenes of convex polyhedra and analytic
spheres in 3D (one template per TYPE, several types may alias one), and 4D mode — charge
= w trajectories of spheres read, turned through SO(4) as a double versor, projected
(equal-radius spheres: the projected 3D view's exact AO/shadows, no 4D physics) with the
SHIFT turntable, the tesseract outline and the rotation-invariant framing ball, spheres
(one template per TYPE, selected by `tindex`; several types may alias one template), the
Tachyon raster semantics under one orthographic camera, per-type colors and opacities,
the multiplicative occluder rule, opaque or translucent bodies, transparent or white
background, optional facet-edge ink on the polyhedra, and analytic capsules (bonds, cell
outlines) as decoration with no physics.

The pair kernels are specialized by occluder kind (triangle-triangle, sphere-triangle,
triangle-sphere, sphere-sphere) and the memory layout is triangle-major plus one
per-template table row per body. Spheres are analytic end to end: torn down to nothing
-- no tessellation at any resolution, no sample-direction tables, no shading cache. The
one per-body precomputation is a candidate LIST (which bodies a fragment of that body
must test at all, in the order the cell walk would have visited them); it decides
nothing -- the pair kernels' own culls and closed forms do, exactly as before.
`SPHERES.md` carries every closed form (the horizon-clipped cap E13/E14, the shadow
quadratic E25, the raster E27-E30) with its Monte-Carlo validation, and
`tests/test_spheres.py` pins the engine to them (byte-exact pixels vs the float64 hand
computation, under several lights).

Sphere silhouettes obey the same MSAA contract as the triangles: the k/4 per-sample
coverage quantizes the rim (a fine sub-pixel detail against any non-sample-aligned
reference, exactly as the engine's triangle edges do). Everything else -- opacity, AO,
shadows, sphere-sphere and sphere-triangle depth ordering, the translucent pass's
occlusion -- agrees with the float64 physics to 8-bit invisibility, per sample.

Deliberately minimal: no perspective projection, no clipping planes, no non-convex
bodies, no anisotropic/quadric surfaces, no text/arrows, and no sample-direction shading
of spheres (the per-pixel path is the exact one).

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
