"""The gui's scene binding: one scene, every ittyon call the window makes.

`Scene` binds a scene's arrays -- positions, orientations, type indices,
the template, per-type colors and opacities, and the per-body edits the
selection workflow makes (SCALE and OPACITY, `gui.edit`) -- to the calls
the interactive window and its sidebar tiles make: soup builds (cheap
when only the opacities or the highlight tint change), the AO + shadow
dispatches (with the one-alpha physics), and offscreen renders.  Tiles
never touch raw arrays; they call Scene methods and hand the results to
the Viewer, which keeps them swappable: a tile that only knows callables
has no scene baked in.

The opaque geometry soup is built once and cached; `soup()` rewrites only
the per-vertex alpha and color columns, which is exactly what
`ittyon.build_soup`'s own last steps write, so the arrays are
byte-for-byte the same either way.

Per-body SCALE keeps the scene congruent-body exact: each (type, scale)
group becomes its own template -- `ittyon.scale_template` copies -- so
the pair kernels meet true templates at true sizes, and a scale edit is a
rebuild, not an approximation.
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
    scale_template,
    scene_templates,
    shadows,
)

# the selection highlight: #F9F871 blended over a body's own color
TINT_COLOR = (0xF9 / 255.0, 0xF8 / 255.0, 0x71 / 255.0)
TINT_FRAC = 0.65


class Scene:
    """One ittyon scene bound for the interactive window: buffers out
    (`soup`, `compute`, `shadows`), renders out (`render`), per-type
    opacity state in (`alphas`, `set_alphas`), per-body edits in
    (`set_body_alphas`, the `scales` constructor argument, `set_tint`)."""

    def __init__(
        self,
        pos,
        quat,
        tindex,
        facets,
        colors,
        alphas=None,
        *,
        scales=None,
        body_alphas=None,
        d_cut_diam=AO_CUTOFF_DIAM,
        edges=False,
        edge_width=0.05,
        capsules=None,
        device=None,
    ):
        """Same scene arguments as `ittyon.build_soup` (`facets` one
        template or one per type; `alphas` per type like `colors`;
        None = all opaque), plus the per-BODY edits: `scales` one factor
        per particle (None/1 = unscaled; each (type, scale) group becomes
        its own scaled template copy, so the exact physics holds at every
        size) and `body_alphas` one opacity per particle in [0, 1] (None/
        1 = the type's own).  Then the AO cutoff in template diameters,
        the facet-ink toggle/width, the scene's CAPSULES (build_capsules'
        array -- bonds or the cell outline, drawn analytically with no
        physics; None = none) and a wgpu device to reuse (None = the
        process-wide one, on first use).  Sphere templates render and
        shade analytically: the Scene carries their sprites and the
        per-pixel PixelScene alongside the triangle soup."""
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
        self._body_alphas = self._check_body_alphas(body_alphas)
        self._tint, self._tint_cols = None, None  # the highlight (display)
        # the EFFECTIVE templates: one per (type, scale) group -- the scene's
        # own fast path when no body is scaled, else `scale_template` copies
        # (a per-body scale keeps every group congruent, so the pair
        # kernels stay exact; `self.facets`/`self.tindex` stay the ORIGINAL
        # per-type arguments, `colors`/`alphas` stay per original type)
        scales = self._check_scales(scales)
        if scales is None or bool((scales == 1.0).all()):
            self._tmpl_eff, self._tindex_eff = self.facets, self.tindex
            colors_eff = self.colors
        else:
            self._tmpl_eff, self._tindex_eff, colors_eff = self._expand(scales)
        # the scene's template tables over the EFFECTIVE types: the unique
        # templates and each type's.  A mixed scene's bodies contribute
        # DIFFERENT corner counts to the soup (a sphere none, a polyhedron
        # 3 per its own template's triangles), so the alpha column repeats
        # per body with that body's count -- build_soup's own layout
        uniq, type_tmpl = scene_templates(
            self._tmpl_eff, self._tindex_eff, len(colors_eff)
        )
        t_slots = np.array(
            [t.T if isinstance(t, Facets) else 0 for t in uniq], np.int64
        )
        self._v_per_body = 3 * t_slots[type_tmpl[self._tindex_eff]]
        # the ink's templates: the scene's Facets in uniq order (the soup's
        # global facet ids run over them in exactly that order, so one
        # concatenated edge table keys every facet -- a scaled copy brings
        # its own; spheres bring none)
        self._edge_tmpl = None
        if self._ink:
            poly = tuple(t for t in uniq if isinstance(t, Facets))
            if not poly:
                raise ValueError(
                    "facet ink needs a polyhedron template, the scene has "
                    "none (spheres carry no facets)"
                )
            self._edge_tmpl = poly
        self._opaque_soup = build_soup(
            self.pos, self.quat, self._tindex_eff, self._tmpl_eff, colors_eff
        )  # cached geometry: only the alpha and tint columns ever change
        self._opaque_sprites = build_sprites(
            self.pos, self._tindex_eff, self._tmpl_eff, colors_eff
        )
        self._pixel = None  # the cached PixelScene (refreshed per light)
        self.occ = None  # cached occlusion for the current alphas
        self.set_alphas([1.0] * len(self.colors) if alphas is None else alphas)

    # ---------------------------------------------------------- per-body in
    def _check_per_body(self, value, name):
        """`value` as a float (N,) array, one entry per body (range checks
        stay with the caller: scales are > 0, alphas in [0, 1])."""
        value = np.asarray(value, np.float64).ravel()
        if len(value) != len(self.pos):
            raise ValueError(
                f"{name} needs one entry per body ({len(self.pos)}), "
                f"got {len(value)}"
            )
        return value

    def _check_scales(self, scales):
        """`scales` as a float (N,) array, or None when not given.  One
        entry per particle, each finite and > 0."""
        if scales is None:
            return None
        scales = self._check_per_body(scales, "scales")
        if not np.isfinite(scales).all() or not (scales > 0.0).all():
            raise ValueError("every scale factor must be a finite > 0 number")
        return scales

    def _check_body_alphas(self, body_alphas):
        """`body_alphas` as a float (N,) array in [0, 1] (ones when None)."""
        if body_alphas is None:
            return np.ones(len(self.pos))
        body_alphas = self._check_per_body(body_alphas, "body_alphas")
        if ((body_alphas < 0.0) | (body_alphas > 1.0)).any():
            raise ValueError("body_alphas must lie in [0, 1]")
        return body_alphas

    def _expand(self, scales):
        """(templates, tindex, colors) over the (type, scale) groups: each
        group of same-type same-scale bodies becomes its own type whose
        template is the base one scaled by `scale_template` (cached, so
        equal groups share one object exactly as equal shapes share a
        template at read time).  `colors` repeats each type's, so the soup
        builds unchanged while `self.colors`/`alphas` stay per ORIGINAL
        type -- the counts and slots stay per body, in body order."""
        uniq, type_tmpl = scene_templates(self.facets, self.tindex, self.n_types)
        # canonical scale keys: float equality across the group arithmetic
        canon = np.array([float(f"{s:.12g}") for s in scales], np.float64)
        tmpl, colors, tindex = [], [], np.empty(len(self.tindex), np.int64)
        cache = {}  # (id(base), scale) -> the scaled template
        for t in range(self.n_types):
            members = np.flatnonzero(self.tindex == t)
            base = uniq[type_tmpl[t]]
            for s in np.unique(canon[members]):  # ascending: deterministic
                key = (id(base), float(s))
                if s == 1.0:
                    copy = base  # the unscaled group keeps the template
                elif key not in cache:
                    copy = cache[key] = scale_template(base, float(s))
                else:
                    copy = cache[key]
                tindex[members[canon[members] == s]] = len(tmpl)
                tmpl.append(copy)
                colors.append(self.colors[t])
        return tmpl, tindex, colors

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
    def body_alphas(self) -> np.ndarray:
        """Per-body opacities in [0, 1] (the selection workflow's fixed
        values; ones where no edit applies)."""
        return self._body_alphas.copy()

    @property
    def edge_template(self):
        """The ink's template argument for `ittyon.Raster`/`render_rgba`:
        the scene's Facets as a TUPLE in uniq order when the ink is on
        (several when per-body scale split the template -- one table
        concatenates), None when off."""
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
        self._pixel = None  # the PixelScene baked the old alphas too

    def set_body_alphas(self, body_alphas) -> None:
        """Set the per-body opacities (one entry per body, each in
        [0, 1]; the effective opacity is this TIMES the body's type
        alpha, so a fixed value reads exactly where the types stay at
        1).  Invalidates the cached occlusion like `set_alphas`."""
        self._body_alphas = self._check_body_alphas(body_alphas)
        self.occ = None  # stale until the next compute()
        self._pixel = None  # the PixelScene baked the old alphas too

    def set_tint(self, mask=None, color=TINT_COLOR, frac=TINT_FRAC) -> None:
        """The selection highlight, display only: `mask` (N,) boolean
        blends each selected body's color `frac` of the way toward
        `color` (#F9F871 by default); `mask` None clears the tint.
        No physics moves -- the next `soup()`/`sprites()` simply writes
        the blended colors, one buffer upload in the viewer."""
        if mask is None:
            self._tint, self._tint_cols = None, None
            return
        mask = np.asarray(mask).ravel()
        if len(mask) != len(self.pos):
            raise ValueError(
                f"the tint mask needs one entry per body ({len(self.pos)}), "
                f"got {len(mask)}"
            )
        mask = mask.astype(bool)
        base = np.asarray(self.colors, np.float64)[self.tindex]
        rgb = np.asarray(color, np.float64).reshape(3)
        self._tint = mask
        self._tint_cols = np.where(
            mask[:, None], (1.0 - frac) * base + frac * rgb, base
        )

    def _alpha_bodies(self):
        """Per-body opacities for the dispatches (compute's `alpha`): the
        type alpha TIMES the per-body edit, both 1 by default."""
        return self._alphas[self.tindex] * self._body_alphas

    # ------------------------------------------------------- buffers and AO
    def soup(self) -> np.ndarray:
        """The flat-shaded TRIANGLE soup at the CURRENT opacities and
        tint: the cached opaque geometry with the alpha column rewritten
        per body (build_soup's own last step, value for value -- each
        body's corners take ITS effective alpha, whatever count it
        contributes) and the color column when a tint is set."""
        soup = self._opaque_soup.copy()
        if len(soup):
            soup["a"] = np.repeat(self._alpha_bodies(), self._v_per_body)
            if self._tint_cols is not None:
                soup["c"] = np.repeat(self._tint_cols, self._v_per_body, axis=0)
        return soup

    def sprites(self) -> np.ndarray:
        """The scene's analytic sphere sprites at the CURRENT opacities
        and tint (empty when the scene has none): the raster's sphere
        path."""
        sprites = self._opaque_sprites.copy()
        if len(sprites):
            sprites["a"] = self._alpha_bodies()[sprites["id"]]
            if self._tint_cols is not None:
                sprites["c"] = self._tint_cols[sprites["id"]]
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
                self._tmpl_eff,
                self._tindex_eff,
                self._alpha_bodies(),
                light,
                self._d_cut,
                self.device,
            )
        else:
            self._pixel.set_light(light)
        return self._pixel

    def _dispatch(self, light, ao):
        """compute/shadows' common engine call: the exact pair physics at
        the current per-body alphas (the one-alpha principle).  compute
        returns the (occ, S) pair, shadows S alone -- their own shapes."""
        args = (
            self.pos,
            self.quat,
            self._tmpl_eff,
            light,
            self._d_cut,
            self._alpha_bodies(),
            self._tindex_eff,
            self.device,
        )
        return compute(*args) if ao else shadows(*args)

    def compute(self, light):
        """(occ, S) for every POLYHEDRON shading slot at the current
        per-body alphas -- one shade per facet, sampled at its centroid and
        replicated across its fan (ittyon.compute: exact AO + shadows,
        one-alpha physics, the scaled templates' own sizes; spheres have
        no slots) -- caching the light-independent occ for `render`."""
        self.occ, S = self._dispatch(light, True)
        return self.occ, S

    def shadows(self, light):
        """Shadow transmittance only, at the current per-body alphas
        (ittyon.shadows -- the Viewer's shadow-refresh callback; spheres
        shadow per pixel, through `pixel`)."""
        return self._dispatch(light, False)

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
