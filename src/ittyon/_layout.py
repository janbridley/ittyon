"""Packed uniform layouts: the one dtype builder every WGSL struct mirrors.

Each packed dtype here is byte-for-byte a WGSL struct declaration, and
tests/test_shaders.py pins the two against each other through the offset
comments in the .wgsl files -- a field reorder that keeps the size fails
the test instead of silently feeding the kernel garbage."""

import numpy as np

_V4 = (np.float32, (4,))


def _packed(fields, itemsize):
    """A packed little-endian dtype: `fields` is [(name, format, byte
    offset)], `itemsize` the full struct size (alignment holes in)."""
    return np.dtype({
        "names": [f[0] for f in fields],
        "formats": [f[1] for f in fields],
        "offsets": [f[2] for f in fields],
        "itemsize": itemsize,
    })


# the raster's Uniforms (raster.wgsl): the ortho projection and camera
# basis the analytic passes need, the light/sky shading constants, the
# WBOIT depth map, the background and the ink's edge-table stride
UNIFORMS = _packed([
    #                      offset  field
    ("view_proj", (np.float32, (4, 4)), 0),   # 0   ortho view-projection
    ("light", _V4, 64),    # 64   xyz: to the light; w: light_scale
    ("ao", _V4, 80),       # 80   x: sky brightness (0 = AO off)
    ("view", _V4, 96),     # 96   z: HALF outline width (scene units)
    ("geom", _V4, 112),    # 112  x: edge stride E; y: MSAA count; zw: depth map
    ("bg", _V4, 128),      # 128  xyz: background; w: 1 = opaque background
    ("cam0", _V4, 144),    # 144  eye.xyz, vfov (vertical half-extent)
    ("cam1", _V4, 160),    # 160  right.xyz, aspect (w/h)
    ("cam2", _V4, 176),    # 176  up.xyz, width in pixels
    ("cam3", _V4, 192),    # 192  fwd.xyz (INTO the scene), height in pixels
], 208)
assert UNIFORMS.itemsize == 208, UNIFORMS.itemsize
