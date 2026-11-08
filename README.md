# ovmini

A minimal, auditable renderer in the style of OVITO's **Tachyon** backend for scenes of
congruent convex bodies, with **exact analytic ambient occlusion and key-light shadows**

## The shading model

Tachyon's `full_shader` under OVITO's hardcoded defaults, with the occlusion `a(p)` and
shadow transmittance `S(p)` computed analytically:

```
col = C * ( 0.3 + 0.8 * ( 0.2 * 0.9 * max(N.L, 0) * S(p) + 0.8 * a(p) ) )
```

`sky = 0`, `light_scale = 1` degenerates to the plain `medium_shader`
`col = C * (0.3 + 0.8 * 0.9 * max(N.L, 0))`.

| element      | value                                                               | source                                              |
| ------------ | ------------------------------------------------------------------- | --------------------------------------------------- |
| key light    | latitude +10°, longitude −10°, view-space → camera-locked headlight | `KeyLightSettings.h`                                |
| light color  | gray (0.9, 0.9, 0.9)                                                | `TachyonRenderer.direct_light_intensity`            |
| material     | ambient 0.3, diffuse 0.8, specular 0                                | `getTachyonTexture()`                               |
| AO on        | direct light rescaled ×0.2, sky 0.8                                 | `rt_rescale_lights`, `ambient_occlusion_brightness` |
| N·L gate     | contributions below 0.001959 dropped                                | tachyon `MINCONTRIB`                                |
| quantization | clamp + `trunc(255·c)`, no gamma                                    | tachyon `trace.c`                                   |
| shading      | double-sided (normal flipped to the ray)                            | tachyon `shade.c`                                   |
| AA           | 4× MSAA, hardware resolve (2× fails on Metal)                       | flat facets: AA is an edge effect                   |
| camera       | vertical fov (`Viewport.fov`; `zoom = 0.5/tan(fov/2)`)              | `TachyonRenderer::renderFrame`                      |
| background   | transparent; `(1,1,1)` when opaque                                  | `Viewport.render_image`                             |

## Mathematics

- **Occlusion** (`ao_gpu.py`, AO.md §4–5). Per shaded point, per occluder: only the
  *front-facing* facets can be hit (convexity), and AO integrates over the upper
  hemisphere only, so each front facet is clipped to the horizon half-space
  `{(x−p)·n ≥ 0}` and summed with the Lambert (1760) projected-solid-angle edge formula:
  one `atan2` per edge, exact for any planar polygon. The clip is folded into the edge
  sum: a convex polygon crossed by a plane keeps one entry and one exit crossing, so the
  clipped sum is the surviving edges plus a single horizon chord. Per-occluder terms
  combine multiplicatively, `occ = 1 − Πⱼ (1 − occⱼ)` (never fully blackens a buried
  facet); occluders beyond `d_cut = 3 · 2r_b` are culled (each contributes < (r_b/d)²).
- **Shadows** (AO.md §7). A directional light makes `S` constant across a facet: `S = 0`
  iff some body crosses `p + tL` for `t > 0`, decided by the exact slab test against the
  body's facet planes (touching contacts skipped by ε). Self-shadowing never applies to
  convex bodies.
- **Discretization**. One (occ, S) pair per facet centroid: the template hull's
  triangles are merged into coplanar convex facets (the pentagonal prism's 16 hull
  triangles → 7 facets), and every soup vertex carries its facet slot so the raster
  looks the values up per vertex.

## API

```python
import numpy as np
import ovmini as om

fac = om.extract_facets(template_vertices)  # hull -> coplanar facets
occ, S = om.compute(pos, quat, fac, light)  # exact AO + shadows (GPU)

soup = om.build_soup(pos, quat, typeid, fac, colors)  # flat-shaded triangle soup


def look_at(eye, target, up):  # camera (any convention)
    eye = np.asarray(eye, float)
    f = np.asarray(target, float) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = r, u, -f
    M[:3, 3] = -M[:3, :3] @ eye
    return M


light = om.key_light_dir(eye, target)  # OVITO's default headlight
vp = om.perspective_vfov(38.71, w / h, 0.1, 500.0) @ look_at(eye, target, (0, 0, 1))
img = om.render_rgba(
    soup,
    occ,
    S,
    w,
    h,
    vp,
    light,  # (H, W, 4) uint8
    light_scale=om.AO_LIGHT_SCALE,
    sky=om.AO_SKY,
)
```

`render_rgba` takes any flat `occ`/`S` arrays, so tests (and callers) can inject known
values; `compute`'s arrays are indexed in the same body-major facet-slot order the soup
carries per vertex. Requires numpy, scipy, and wgpu.

## Validation (`../.venv/bin/python -m pytest`)

- **Against Monte-Carlo**: polygon projected solid angle, whole-hull occlusion
  (below/above/straddling/oblique placements) and the all-faces signed-PSA identity: all
  within 4σ of cosine-weighted sampling, plus the far-field and whole-horizon limits.
- **Against brute force**: the shadow slab test vs Möller–Trumbore over every hull tri
- **Against an independent NumPy reference**: the float64 port of the same math in
  `tests/conftest.py`; the GPU agrees on accessibility to < 1e-4 (8-bit output resolves
  ~4e-3) and on every shadow decision.
- **Against exact-union MC**: on dense clusters the union stays below the clamped sum
  (Kontkanen–Laine bound) and the product rule stays within [max term, clamped sum]; on
  sparse scenes the engine matches the union directly.
- **Byte-exact rendering**: hand-computed `medium_shader` and `full_shader` values
  (including the `C·0.3` buried floor, the MINCONTRIB gate, truncating quantization on
  x.5 values, transparent/opaque background, k/4 coverage alphas) and an end-to-end
  facet-slot wiring check.

## Scope (deliberately minimal)

Included: the exact AO + shadow kernel, the Tachyon raster semantics, one convex
template per scene (per-type *colors* still select by typeid), the multiplicative
occluder rule, opaque bodies, transparent or white background.
