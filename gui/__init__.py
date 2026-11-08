"""The gui layer: rendercanvas windows over ovmini's buffers.

This package sits OUTSIDE the `ovmini` distribution on purpose: the
renderer never imports the gui, and the gui consumes only the public
renderer API -- buffers in (soup, occ, S), camera controls back out (view
matrix, fov, light) into om.Raster.draw / om.shadows / om.key_light_dir.
"""

from .camera import AZ0, EL0, WHEEL_RATE, OrbitCamera
from .window import MODE, SETTLE, Viewer, view

__all__ = [
    "AZ0",
    "EL0",
    "MODE",
    "SETTLE",
    "WHEEL_RATE",
    "OrbitCamera",
    "Viewer",
    "view",
]
