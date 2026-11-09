"""ittyon: a minimal Tachyon-style renderer with exact analytic ambient
occlusion for scenes of congruent convex bodies (see README.md)."""

from .ao_gpu import compute, shadows
from .geometry import (
    Facets,
    build_soup,
    extract_facets,
    facet_corner_uv,
    facet_edge_table,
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
    Raster,
    fit_vfov,
    get_device,
    key_light_dir,
    load_wgsl,
    look_at,
    render_rgba,
)

__version__ = "0.1.0"
