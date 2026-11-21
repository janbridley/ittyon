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

`Scene4D` is the 4D mode's binding (gui.versor.DoubleVersor rotations,
charge = w positions): it owns the fourth dimension and hands its parent
ordinary projected 3D buffers, because a 4D sphere projects to the
equal-radius 3D sphere -- the projected view's AO and shadows are the
parent's exact ones.
"""

import itertools

import numpy as np

from ittyon import (
    AO_CUTOFF_DIAM,
    AO_LIGHT_SCALE,
    AO_SKY,
    BOX_RADIUS_FRAC,
    CAPSULE_DTYPE,
    Facets,
    PixelScene,
    Sphere,
    build_capsules,
    build_soup,
    build_sprites,
    compute,
    key_light_dir,
    render_rgba,
    scale_template,
    scene_templates,
    shadows,
)

from .versor import DoubleVersor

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
        if self._d_cut < 0:  # the engine's own guard, once instead of per call
            raise ValueError(f"d_cut_diam must be >= 0, got {self._d_cut!r}")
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
        self._has_polyhedra = any(isinstance(t, Facets) for t in uniq)
        self._uniq, self._type_tmpl = uniq, type_tmpl  # the EFFECTIVE tables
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
        # the cached geometry: only the alpha and tint columns change after
        # (Scene4D refreshes its sprite POSITIONS by a gather instead --
        # an all-sphere scene has no soup and no other per-body input)
        self._opaque_soup = build_soup(
            self.pos, self.quat, self._tindex_eff, self._tmpl_eff, colors_eff
        )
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
        returns the (occ, S) pair, shadows S alone -- their own shapes.
        An all-sphere scene has no slots at all: `compute`/`shadows`
        would return empty arrays anyway, but only after building the
        scene's grids, so they are not called (the spheres' own physics
        is per pixel, through `pixel`)."""
        if not self._has_polyhedra:
            return (np.zeros(0), np.zeros(0)) if ao else np.zeros(0)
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
    def render(self, view, vfov, width, height, opaque_bg=True,
               overlays=None, capsules=None) -> np.ndarray:
        """Offscreen (H, W, 4) uint8 at the CURRENT alphas, straight alpha
        -- `ittyon.render_rgba`'s exact path, at the camera (view, vfov)
        given (the render tile passes the Viewer's).  `vfov` stays the
        vertical half-extent, so a size with a different aspect shows
        more or less of the scene sideways, exactly as OVITO renders.
        `overlays` (ittyon.Overlay records -- gui.overlay.overlay_records
        builds them at this size) composites 2D panels over the finished
        image through the same pass the window draws: a PNG and the
        window agree panel for panel. An empty `capsules` array omits the
        scene's outline.

        Shadows are dispatched fresh for `view`'s camera-locked key light
        (the exact values the settled window shows), and occ comes from
        the cache (computed with the buffers, or on demand here).  A fresh
        Raster runs the draw: no pipeline sharing with the live window.
        The scene's capsules ride along as the analytic overlay they are
        (no physics, no dispatch)."""
        light = key_light_dir(view)
        occ = self.occ if self.occ is not None else self.compute(light)[0]
        sprites = self.sprites()
        use_capsules = self.capsules if capsules is None else capsules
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
            capsules=use_capsules if len(use_capsules) else None,
            pixel=self.pixel(light) if len(sprites) else None,
            overlays=overlays,
        )


class Scene4D(Scene):
    """A 4D scene bound for the interactive window: analytic spheres in a
    hypercubic cell, viewed through the current SO(4) rotation.

    The engine renders 3D, so this scene OWNS the fourth dimension and
    hands its parent ordinary 3D buffers: the bodies live as 4D points
    (`pos4`, columns (x, y, z, w)), `rotation` (a
    gui.versor.DoubleVersor) turns them about the 4D bounding center, and
    the PROJECTION drops the rotated w column.  A 4D sphere projects to
    the equal-radius 3D sphere exactly (the 4-ball's orthographic
    silhouette is the 3-ball), so the projected scene is an ordinary
    analytic-sphere scene: the per-pixel AO and shadows `Scene` computes
    ARE the current projected 3D view's exact AO and shadows -- there is
    no 4D physics, and none is wanted.

    Spheres only, like the reader: a rotated 4D polyhedron projects to a
    per-body hull, not one congruent template (`pos4` with a Facets raises
    naming the type).  The `box` (the frame's GSD 6-vector, 4D cell
    L_w = L_x) draws the tesseract outline -- 32 capsule edges through
    the same projection, at BOX_RADIUS_FRAC of the 4D space diagonal, so
    the outline's thickness is rotation-stable.

    `rotate` reprojects in place.  The drag path (`exact=False`) refreshes
    the display buffers -- positions, sprites, the cell outline -- but
    keeps the parent's per-pixel tables, so a moving turntable never pays
    the per-body candidate rebuild: that is the one cost that scales with
    the projection's DENSITY (a 4D packing collapses into a dense 3D one
    -- measured ~600 candidates per body, 2.5 s at 10 000 bodies and ~70 s
    at 100 000), and the drag must stay responsive at 500 000.  The price
    is a STALE PREVIEW, stronger than freeze-mode shadows: the bodies move
    while the AO/shadow tables do not, so a long drag shows its shading
    crawl until the settle refresh replaces it.  The settle path
    (`exact=True`) drops those caches too, and the next
    `pixel(light)`/`compute(light)` rebuilds them exactly at the new
    projection; `render` is always exact.  `frame_corners` is the
    projection-invariant framing box -- the 4D bounding BALL, which every
    rotation's projection lies inside -- so turning through w never needs
    a re-frame (at the price of the ball's bounding cube: up to sqrt(3)
    looser than a snug fit at diagonal cameras)."""

    def __init__(
        self,
        pos4,
        tindex,
        templates,
        colors,
        alphas=None,
        *,
        box=None,
        scales=None,
        body_alphas=None,
        d_cut_diam=AO_CUTOFF_DIAM,
        rotation=None,
        device=None,
    ):
        """`pos4` (N, 4) columns (x, y, z, w) -- the reader's `pos` with
        `charge` as w; `tindex`/`templates`/`colors`/`alphas` exactly as
        `Scene` takes them (every template a Sphere); `box` the GSD
        6-vector [Lx, Ly, Lz, xy, xz, yz] whose 4D cell is L_w = L_x
        (None or a flat box draws no outline); `rotation` a DoubleVersor
        (None = identity, the plain xyz-hyperplane view); the rest as
        `Scene` (per-body scales/opacities, the AO cutoff, the device)."""
        pos4 = np.asarray(pos4, np.float64)
        if pos4.ndim != 2 or pos4.shape[1] != 4:
            raise ValueError(
                f"pos4 needs an (N, 4) array with columns (x, y, z, w), "
                f"got {pos4.shape}"
            )
        if len(pos4) == 0:
            raise ValueError("the scene needs at least one body")
        tindex = np.asarray(tindex, np.int64)
        colors = list(colors)
        uniq, type_tmpl = scene_templates(templates, tindex, len(colors))
        for t in np.unique(tindex):  # the types bodies actually use
            tmpl = uniq[type_tmpl[t]]
            if not isinstance(tmpl, Sphere):
                raise ValueError(
                    f"4D mode draws spheres only: type {t} carries a "
                    f"{type(tmpl).__name__} template, and a rotated 4D "
                    f"polyhedron projects to a per-body hull, not one "
                    f"congruent template"
                )
        self.center4 = 0.5 * (pos4.min(0) + pos4.max(0))  # the turn's center
        # the centered points in rowan order (w, x, y, z): the rotate input
        self._p4q = np.empty_like(pos4)
        self._p4q[:, 0] = pos4[:, 3]
        self._p4q[:, 1:] = pos4[:, :3]
        self._p4q -= np.r_[self.center4[3], self.center4[:3]]
        self._rotation = self._as_rotation(rotation)
        self._box = None
        if box is not None:
            box = np.asarray(box, np.float64).reshape(6)
            if not (box[:3] > 0.0).all():
                raise ValueError(
                    f"the 4D cell needs the GSD box's three positive "
                    f"lengths [Lx, Ly, Lz, xy, xz, yz] (L_w = L_x), got {box}"
                )
            self._box = box
        self._exact = True
        super().__init__(
            self._project(),
            np.tile((1.0, 0.0, 0.0, 0.0), (len(pos4), 1)),  # spheres: unused
            tindex,
            templates,
            colors,
            alphas,
            scales=scales,
            body_alphas=body_alphas,
            d_cut_diam=d_cut_diam,
            capsules=self._box_capsules(),
            device=device,
        )
        self._rho = self._bound_radius()  # after the scales resolved

    # ------------------------------------------------------------- the math
    @staticmethod
    def _as_rotation(rotation):
        """`rotation` as a DoubleVersor: None -> identity, a DoubleVersor
        -> itself (already unit, and keeping the OBJECT is what lets
        `rotate`'s same-rotation test fire on every settle)."""
        if rotation is None:
            return DoubleVersor.identity()
        if not isinstance(rotation, DoubleVersor):
            raise TypeError(f"rotation needs a DoubleVersor, got {rotation!r}")
        return rotation

    def _project(self):
        """The current 3D projection: rotate the centered 4D points about
        the bounding center and drop the rotated w (the scalar) column.
        Through the 4x4 matrix -- the bulk path, 4x the pair product at
        500 000 points and hoomd-vector's own recommendation -- and
        exact for all that (tests check both against each other).  A
        projection of a 4D ball is the 3D ball of the same radius, so the
        dropped coordinate is exactly the invisible one."""
        rot = self._p4q @ self._rotation.to_matrix().T
        return np.ascontiguousarray(rot[:, 1:]) + self.center4[:3]

    def _lattice(self):
        """The cell's four lattice vectors in (x, y, z, w) columns, GSD
        order plus the fourth: a1 = (Lx, 0, 0, 0), a2 = (xy Ly, Ly, 0, 0),
        a3 = (xz Lz, yz Lz, Lz, 0), a4 = (0, 0, 0, L_w) with L_w = L_x
        (the hypercubic box: only x/y/z carry tilt)."""
        b = self._box
        return np.array(
            [
                [b[0], 0.0, 0.0, 0.0],
                [b[3] * b[1], b[1], 0.0, 0.0],
                [b[4] * b[2], b[5] * b[2], b[2], 0.0],
                [0.0, 0.0, 0.0, b[0]],
            ]
        )

    def _box_corners_q(self):
        """The 16 tesseract corners as rowan quaternions (w, x, y, z)
        RELATIVE to the 4D bounding center -- the point every rotation
        turns about, so the outline and the bodies move as one system."""
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=4)))[:, ::-1]
        # the product orders its LAST factor fastest; the flip makes corner
        # bit k the sign of axis k, box_capsules' own convention (any fixed
        # bijection gives the same edge set)
        corners = signs @ self._lattice() / 2.0  # (16, 4) x, y, z, w, origin
        rel = corners - self.center4[None, :]
        q = np.empty_like(rel)
        q[:, 0] = rel[:, 3]
        q[:, 1:] = rel[:, :3]
        return q

    def _box_capsules(self):
        """The cell outline at the current rotation: the tesseract's 32
        edges (16 corners, the pairs differing in exactly one sign) as
        capsules between the projected corners, at BOX_RADIUS_FRAC of the
        4D space diagonal -- box_capsules' own rule, one dimension up.
        The cell follows the same rotation about the same center as the
        bodies; at the identity the two w-cells project coincident and
        the 8 w-edges are degenerate point capsules at the corners."""
        if self._box is None:
            return np.zeros(0, CAPSULE_DTYPE)
        rot = self._rotation.rotate(self._box_corners_q())
        p3 = rot[:, 1:] + self.center4[:3]  # the projection: drop w
        edges = [
            (i, i | (1 << j))
            for i in range(16)
            for j in range(4)
            if not i & (1 << j)  # the pairs differing in exactly one sign
        ]
        idx0 = np.array([i for i, _ in edges])
        idx1 = np.array([j for _, j in edges])
        diag = float(np.linalg.norm(self._lattice().sum(axis=0)))
        return build_capsules(
            p3[idx0], p3[idx1], BOX_RADIUS_FRAC * diag, (0.0, 0.0, 0.0)
        )

    def _bound_radius(self):
        """The 4D bounding-ball radius: every body's center distance from
        the 4D center plus its own (EFFECTIVE -- per-body scales included)
        radius, and the cell's corner reach plus the outline's -- all
        rotation-invariant, so `frame_corners` frames every rotation at
        once."""
        rho = 0.0
        if len(self._p4q):
            rad = np.array([t.r for t in self._uniq], np.float64)[
                self._type_tmpl[self._tindex_eff]
            ]
            rho = float((np.linalg.norm(self._p4q, axis=1) + rad).max())
        if self._box is not None:
            reach = float(np.linalg.norm(self._box_corners_q(), axis=1).max())
            diag = float(np.linalg.norm(self._lattice().sum(axis=0)))
            rho = max(rho, reach + BOX_RADIUS_FRAC * diag)
        return rho

    # --------------------------------------------------------------- state
    @property
    def rotation(self) -> DoubleVersor:
        """The current 4D rotation (a gui.versor.DoubleVersor); the window
        keeps it across loads, so a reborn Scene4D gets the same vantage."""
        return self._rotation

    def frame_corners(self) -> np.ndarray:
        """The 8 corners of the projection-invariant framing cube: the 4D
        bounding ball (radius `rho` about the projected 4D center, the
        bodies' own radii and the cell outline included) as a box that
        the Viewer's zoomToBox rule frames once.  Every rotation's
        projection lies inside it, so turning through w never needs a
        re-frame."""
        c, r = self.center4[:3], self._rho
        return np.array(
            [
                [x, y, z]
                for x in (c[0] - r, c[0] + r)
                for y in (c[1] - r, c[1] + r)
                for z in (c[2] - r, c[2] + r)
            ]
        )

    @property
    def stale(self) -> bool:
        """True when the display sits at a rotation the per-pixel tables
        were not built for (a drag path's preview): a settle-path `rotate`
        clears it, and the next `pixel`/`compute` is exact."""
        return not self._exact

    # ------------------------------------------------------------- turning
    def rotate(self, rotation, exact: bool = False):
        """Turn to `rotation` (a DoubleVersor; None KEEPS the current
        rotation -- the settle idiom, never a rewind to identity) and
        return the refreshed display buffers
        `(soup, occ, S, sprites, capsules)`, positional for
        `Viewer.set_buffers` -- soup and the flat occ/S arrays are None
        (sphere scenes carry none), so the Viewer keeps its current ones.

        `exact=False` is the drag path: positions, sprites and the cell
        outline follow the new projection while the parent's cached
        PixelScene and occ stay STALE (their candidate lists cost seconds
        at 10^4 bodies once a 4D packing is projected -- a moving
        turntable must not pay them); `exact=True` is the settle path:
        the caches drop too, and the next `pixel(light)`/`compute(light)`
        rebuilds them exactly at the new projection.  `render` is always
        exact."""
        rotation = (
            self._rotation if rotation is None else self._as_rotation(rotation)
        )
        if self._exact and (
            rotation is self._rotation
            or (
                np.array_equal(rotation.q_l, self._rotation.q_l)
                and np.array_equal(rotation.q_r, self._rotation.q_r)
            )
        ):
            # the SAME rotation at an EXACT scene: nothing to reproject and
            # nothing to drop -- the settle path's defensive refresh and
            # any redundant exact call land here, so a fresh scene swapped
            # into a window never rebuilds the per-pixel tables twice
            return None, None, None, self.sprites(), self.capsules
        self._rotation = rotation
        self.pos = self._project()
        # spheres only (the constructor's contract), so the sprites' one
        # per-body input is the position: re-GATHER into the cached sprite
        # rows instead of rebuilding (the id column maps rows to bodies;
        # exact -- r/c/a/id are template/type constants -- and ~2x faster
        # than build_sprites at 500 000 bodies, the drag path's budget)
        self._opaque_sprites["p"] = self.pos[self._opaque_sprites["id"]]
        if self._box is not None:
            self.capsules = self._box_capsules()
        if exact:
            self._ensure_exact()
        else:
            self._exact = False  # the drag path: a stale preview until settle
        return None, None, None, self.sprites(), self.capsules

    def _ensure_exact(self) -> None:
        """Drop a drag path's stale caches now: the next `pixel(light)`
        and `compute(light)` rebuild at the current projection."""
        if not self._exact:
            self._exact = True
            self.occ = None
            self._pixel = None

    # -------------------------------------------------------------- renders
    def render(self, view, vfov, width, height, opaque_bg=True,
               overlays=None, capsules=None) -> np.ndarray:
        """`Scene.render`, but exact: a render never composites the drag
        path's stale per-pixel tables, so the PNG is the settled image
        the window shows once the turn settles."""
        self._ensure_exact()
        return super().render(view, vfov, width, height, opaque_bg,
                              overlays=overlays, capsules=capsules)
