"""The gui's scene binding: one scene, every ittyon call the window makes.

`Scene` binds a scene's arrays -- positions, orientations, type indices,
the template, per-type colors and opacities -- to the calls the
interactive window and its sidebar tiles make: soup builds (cheap when
only the per-type opacities change), the AO + shadow dispatches (with the
one-alpha physics), and offscreen renders.  Tiles never touch raw arrays;
they call Scene methods and hand the results to the Viewer, which keeps
them swappable: a tile that only knows callables has no scene baked in.

The opaque geometry soup is built once and cached; `soup()` rewrites only
the per-vertex alpha column, which is exactly `ittyon.build_soup`'s own
last step, so the arrays are byte-for-byte the same either way.
"""

import numpy as np

from ittyon import (
    AO_CUTOFF_DIAM,
    AO_LIGHT_SCALE,
    AO_SKY,
    CAPSULE_DTYPE,
    Facets,
    PixelScene,
    build_soup,
    build_sprites,
    compute,
    key_light_dir,
    render_rgba,
    scene_templates,
    shadows,
)


class Scene:
    """One ittyon scene bound for the interactive window: buffers out
    (`soup`, `compute`, `shadows`), renders out (`render`), per-type
    opacity state in (`alphas`, `set_alphas`)."""

    def __init__(
        self,
        pos,
        quat,
        tindex,
        facets,
        colors,
        alphas=None,
        *,
        d_cut_diam=AO_CUTOFF_DIAM,
        edges=False,
        edge_width=0.05,
        capsules=None,
        device=None,
    ):
        """Same scene arguments as `ittyon.build_soup` (`facets` one
        template or one per type; `alphas` per type like `colors`;
        None = all opaque), plus the AO cutoff in template diameters, the
        facet-ink toggle/width, the scene's CAPSULES (build_capsules' array
        -- bonds or the cell outline, drawn analytically with no physics;
        None = none) and a wgpu device to reuse (None = the process-wide
        one, on first use).  Sphere templates render and shade analytically:
        the Scene carries their sprites and the per-pixel PixelScene
        alongside the triangle soup."""
        self.pos = np.asarray(pos, np.float64)
        self.quat = np.asarray(quat, np.float64)
        self.tindex = np.asarray(tindex, np.int64)
        self.facets = facets
        self.colors = list(colors)
        self.device = device
        self._d_cut, self._ink = float(d_cut_diam), bool(edges)
        self.edge_width = float(edge_width)
        # the analytic capsules: pure overlay geometry (bonds, the cell
        # outline), never a physics buffer -- nothing to refresh per light
        self.capsules = np.zeros(0, CAPSULE_DTYPE) if capsules is None else capsules
        # the scene's template tables: the unique templates and each
        # type's.  A mixed scene's bodies contribute DIFFERENT corner
        # counts to the soup (a sphere none, a polyhedron 3 per its own
        # template's triangles), so the alpha column repeats per body
        # with that body's count -- build_soup's own layout
        uniq, type_tmpl = scene_templates(facets, self.tindex, len(self.colors))
        t_slots = np.array(
            [t.T if isinstance(t, Facets) else 0 for t in uniq], np.int64
        )
        self._v_per_body = 3 * t_slots[type_tmpl[self.tindex]]
        # the ink's template: the scene's ONE Facets (a mixed scene's
        # spheres carry no facets, so they leave it the only one; the
        # soup's global facet ids then match its edge table exactly)
        self._edge_tmpl = None
        if self._ink:
            poly = [t for t in uniq if isinstance(t, Facets)]
            if len(poly) != 1:
                raise ValueError(
                    f"facet ink needs exactly one polyhedron template, "
                    f"the scene has {len(poly)}"
                )
            self._edge_tmpl = poly[0]
        self._opaque_soup = build_soup(
            self.pos, self.quat, self.tindex, facets, self.colors
        )  # cached geometry: only the alpha column ever changes
        self._opaque_sprites = build_sprites(
            self.pos, self.tindex, facets, self.colors
        )
        self._pixel = None  # the cached PixelScene (refreshed per light)
        self.occ = None  # cached occlusion for the current alphas
        self.set_alphas([1.0] * len(self.colors) if alphas is None else alphas)

    # ------------------------------------------------------------- state out
    @property
    def n_types(self) -> int:
        """Number of particle types (one color, one opacity, each)."""
        return len(self.colors)

    @property
    def alphas(self) -> np.ndarray:
        """Per-type opacities in [0, 1] (indexed like `colors`)."""
        return self._alphas.copy()

    @property
    def edge_template(self):
        """The ink's template argument for `ittyon.Raster`/`render_rgba`:
        the scene's Facets when the ink is on (a mixed scene's single
        polyhedron template), None when off."""
        return self._edge_tmpl if self._ink else None

    def set_alphas(self, alphas) -> None:
        """Set the per-type opacities (one entry per type, each in
        [0, 1]); invalidates the cached occlusion, whose occluder
        weighting the alphas change (the one-alpha principle)."""
        alphas = np.asarray(alphas, np.float64)
        if len(alphas) != self.n_types:
            raise ValueError(
                f"alphas needs one entry per type ({self.n_types}), "
                f"got {len(alphas)}"
            )
        if ((alphas < 0.0) | (alphas > 1.0)).any():
            raise ValueError("alphas must lie in [0, 1]")
        self._alphas = alphas.astype(np.float64)
        self.occ = None  # stale until the next compute()

    def _alpha_bodies(self):
        """Per-body opacities for the dispatches (compute's `alpha`)."""
        return self._alphas[self.tindex]

    # ------------------------------------------------------- buffers and AO
    def soup(self) -> np.ndarray:
        """The flat-shaded TRIANGLE soup at the CURRENT per-type alphas:
        the cached opaque geometry with the alpha column rewritten
        (build_soup's own last step, value for value -- each body's
        corners take ITS type's alpha, whatever count it contributes)."""
        soup = self._opaque_soup.copy()
        if len(soup):
            soup["a"] = np.repeat(self._alphas[self.tindex], self._v_per_body)
        return soup

    def sprites(self) -> np.ndarray:
        """The scene's analytic sphere sprites at the CURRENT per-type
        alphas (empty when the scene has none): the raster's sphere path."""
        sprites = self._opaque_sprites.copy()
        if len(sprites):
            sprites["a"] = self._alphas[self.tindex][sprites["id"]]
        return sprites

    def pixel(self, light):
        """The scene's PixelScene at `light` (cached: only the
        light-dependent tables are rewritten when the camera-locked key
        light turns) -- the per-pixel AO/shadow dispatch that shades the
        spheres, at the CURRENT per-body alphas (the one-alpha physics)."""
        if self._pixel is None:
            self._pixel = PixelScene(
                self.pos,
                self.quat,
                self.facets,
                self.tindex,
                self._alpha_bodies(),
                light,
                self._d_cut,
                self.device,
            )
        else:
            self._pixel.set_light(light)
        return self._pixel

    def compute(self, light):
        """(occ, S) for every POLYHEDRON shading slot at the current
        alphas -- one shade per facet, sampled at its centroid and
        replicated across its fan (ittyon.compute: exact AO + shadows,
        one-alpha physics; spheres have no slots) -- caching the
        light-independent occ for `render`."""
        self.occ, S = compute(
            self.pos,
            self.quat,
            self.facets,
            light,
            self._d_cut,
            self._alpha_bodies(),
            self.tindex,
            self.device,
        )
        return self.occ, S

    def shadows(self, light):
        """Shadow transmittance only, at the current alphas
        (ittyon.shadows -- the Viewer's shadow-refresh callback; spheres
        shadow per pixel, through `pixel`)."""
        return shadows(
            self.pos,
            self.quat,
            self.facets,
            light,
            self._d_cut,
            self._alpha_bodies(),
            self.tindex,
            self.device,
        )

    # -------------------------------------------------------------- renders
    def render(self, view, vfov, width, height, opaque_bg=True) -> np.ndarray:
        """Offscreen (H, W, 4) uint8 at the CURRENT alphas, straight alpha
        -- `ittyon.render_rgba`'s exact path, at the camera (view, vfov)
        given (the render tile passes the Viewer's).  `vfov` stays the
        vertical half-extent, so a size with a different aspect shows
        more or less of the scene sideways, exactly as OVITO renders.

        Shadows are dispatched fresh for `view`'s camera-locked key light
        (the exact values the settled window shows), and occ comes from
        the cache (computed with the buffers, or on demand here).  A fresh
        Raster runs the draw: no pipeline sharing with the live window.
        The scene's capsules ride along as the analytic overlay they are
        (no physics, no dispatch)."""
        light = key_light_dir(view)
        occ = self.occ if self.occ is not None else self.compute(light)[0]
        sprites = self.sprites()
        return render_rgba(
            self.soup(),
            occ,
            self.shadows(light),
            int(width),
            int(height),
            view,
            vfov,
            light,
            light_scale=AO_LIGHT_SCALE,
            sky=AO_SKY,
            opaque_bg=opaque_bg,
            edges=self.edge_template,
            edge_width=self.edge_width,
            device=self.device,
            sprites=sprites if len(sprites) else None,
            capsules=self.capsules if len(self.capsules) else None,
            pixel=self.pixel(light) if len(sprites) else None,
        )
