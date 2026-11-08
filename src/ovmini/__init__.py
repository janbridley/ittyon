"""ovmini: a minimal Tachyon-style renderer with exact analytic ambient
occlusion for scenes of congruent convex bodies (see README.md)."""

from .ao_gpu import compute
from .geometry import Facets, build_soup, extract_facets, quat_to_matrix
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
    get_device,
    key_light_dir,
    ortho_vfov,
    perspective_vfov,
    render_rgba,
)

__version__ = "0.1.0"
