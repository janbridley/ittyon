"""ittyon: a minimal Tachyon-style renderer with exact analytic ambient
occlusion for scenes of congruent convex bodies and analytic spheres (see
README.md and SPHERES.md)."""

from .ao_gpu import PixelScene, compute, shadows
from .geometry import (
    BOX_RADIUS_FRAC,
    CAPSULE_DTYPE,
    Facets,
    Sphere,
    box_capsules,
    build_capsules,
    build_soup,
    build_sprites,
    extract_facets,
    scale_template,
    scene_bounds,
    scene_templates,
    sphere,
)
from .png import write_png
from .render import (
    AO_CUTOFF_DIAM,
    AO_LIGHT_SCALE,
    AO_SKY,
    BG,
    DIRECT_LIGHT_I,
    MAT_AMBIENT,
    MAT_DIFFUSE,
    MINCONTRIB,
    MSAA,
    Overlay,
    Raster,
    fit_vfov,
    get_device,
    key_light_dir,
    load_wgsl,
    look_at,
    render_rgba,
)

__version__ = "0.1.0"
