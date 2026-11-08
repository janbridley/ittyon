# ovmini

A minimal, auditable renderer in the style of OVITO's **Tachyon** backend for scenes of
congruent convex bodies under an **orthographic camera**, with **exact analytic ambient
occlusion and key-light shadows**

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

- **Occlusion** (`ao.wgsl`, driven by `ao_gpu.py`). Per shaded point, per occluder: only the *front-facing*
  facets can be hit (convexity), and AO integrates over the upper hemisphere only, so
  each front facet is clipped to the horizon half-space `{(x−p)·n ≥ 0}` and summed with
  the Lambert (1760) projected-solid-angle edge formula [6]: one `atan2` per edge, exact
  for any planar polygon. The clip is folded into the edge sum: a convex polygon crossed
  by a plane keeps one entry and one exit crossing, so the clipped sum is the surviving
  edges plus a single horizon chord. Per-occluder terms combine multiplicatively,
  `occ = 1 − Πⱼ (1 − occⱼ)` (never fully blackens a buried facet); the product rule and
  its `[max term, clamped sum]` bracket are Kontkanen & Laine 2005, sec. 4.3 [7].
  Occluders beyond `d_cut = 3 · 2r_b` are culled (each contributes < (r_b/d)²).
- **Shadows**. A directional light makes `S` constant across a facet: `S = 0` iff some
  body crosses `p + tL` for `t > 0`, decided by the exact slab test against the body's
  facet planes (touching contacts skipped by ε). Self-shadowing never applies to convex
  bodies.
- **Discretization**. One (occ, S) pair per facet centroid: the template hull's
  triangles are merged into coplanar convex facets (the pentagonal prism's 16 hull
  triangles → 7 facets), and every soup vertex carries its facet slot so the raster
  looks the values up per vertex.

## API

```python
import numpy as np
import ovmini as om

fac = om.extract_facets(template_vertices)  # hull -> coplanar facets
soup = om.build_soup(pos, quat, typeid, fac, colors)  # flat-shaded soup

view = om.look_at(center, center + view_dir, (0, 0, 1))  # ortho camera:
# the eye is the image-window center; only it and the view direction matter
light = om.key_light_dir(view)  # OVITO's default headlight
occ, S = om.compute(pos, quat, fac, light)  # exact AO + shadows (GPU)

img = om.render_rgba(  # -> (H, W, 4) uint8, straight alpha
    soup,
    occ,
    S,
    w,
    h,
    view,
    fov_y,  # vertical half-extent of the view, in world units
    light,
    light_scale=om.AO_LIGHT_SCALE,
    sky=om.AO_SKY,
)
```

The renderer is **orthographic only**, so the projection is not part of the API:
`render_rgba` composes it from `fov_y` (OVITO's ortho `Viewport.fov` — the view spans
`-fov_y..+fov_y` vertically and `±fov_y·w/h` horizontally) and from the soup's
view-space depth span, so there is no aspect or near/far to pick and the scene can never
clip itself. Geometry behind the image plane (through the eye) is not drawn, matching
tachyon's ortho rays, which only register hits at `t > 0`.

`render_rgba` takes any flat `occ`/`S` arrays, so tests (and callers) can inject known
values; `compute`'s arrays are indexed in the same body-major facet-slot order the soup
carries per vertex. Requires numpy, scipy, and wgpu. The GPU kernels live in standalone,
lintable files loaded verbatim at import: `src/ovmini/ao.wgsl` (the AO + shadow compute
pass) and `src/ovmini/raster.wgsl` (the raster shader).

A complete runnable pipeline — reading the 13 824-prism GSD frame `268.gsd`, coloring
type 0 `#71618D` and type 1 `#FF9B7D`, auto-framing the ortho camera by
`zoomToBox`'s rule — is
[`docs/examples/pentagonal_prisms.py`](docs/examples/pentagonal_prisms.py).

## Validation (`.venv/bin/python -m pytest`)

- **Against Monte-Carlo**: polygon projected solid angle, whole-hull occlusion
  (below/above/straddling/oblique placements) and the all-faces signed-PSA identity: all
  within 4σ of cosine-weighted sampling, plus the far-field and whole-horizon limits.
- **Against brute force**: the shadow slab test vs Möller–Trumbore over every hull tri
- **Against an independent NumPy reference**: the float64 port of the same math in
  `tests/conftest.py`; the GPU agrees on accessibility to < 1e-4 (8-bit output resolves
  ~4e-3) and on every shadow decision.
- **Against exact-union MC**: on dense clusters the union stays below the clamped sum
  (Kontkanen–Laine 2005 bound) and the product rule stays within [max term, clamped
  sum]; on sparse scenes the engine matches the union directly.
- **Byte-exact rendering**: hand-computed `medium_shader` and `full_shader` values
  (including the `C·0.3` buried floor, the MINCONTRIB gate, truncating quantization on
  x.5 values, transparent/opaque background, k/4 coverage alphas) and an end-to-end
  facet-slot wiring check.
- **Ortho camera**: framing and linearity checked through rendered pixels, moving the
  eye along the view axis changes no byte, depth ordering of stacked bodies, and
  geometry behind the image plane clips (tachyon's `t > 0` ortho rays).

## Scope (deliberately minimal)

Included: the exact AO + shadow kernel, the Tachyon raster semantics under one
orthographic camera, one convex
template per scene (per-type *colors* still select by typeid), the multiplicative
occluder rule, opaque bodies, transparent or white background.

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
