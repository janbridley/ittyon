"""The gui's camera: OVITO's constrained orbit as a turntable.

OrbitCamera is the OVITO navigation math, transcribed from
NavigationModes.cpp (math and sources in the README): OrbitMode's
constrained branch -- azimuth about the world up axis through the orbit
center at 5/height radians per pixel, elevation clamped at the poles -- and
ZoomMode's orthographic rule, fov *= exp(-1e-3 * angleDelta.y()).  The
scene is assumed centered at the orbit center, so there is no panning.
"""

import math
import sys

import numpy as np

from ovmini import look_at

DRAG_RATE = 5.0  # OrbitMode: radians per drag of one full window height,
# counted in DEVICE pixels like Viewport::windowSize() (the drag deltas
# themselves are logical, so the Viewer scales the height by pixel_ratio)
# ZoomMode::zoom for ortho viewports is fov *= exp(-1e-3 * angleDelta.y()),
# Qt reporting 120 per wheel notch -> exp(-0.12) per notch.  rendercanvas'
# wx backend reports dy = -gain * GetWheelRotation() with gain 2 on darwin
# and 1 elsewhere, and wx's rotation is 10 units per notch on darwin
# (Cocoa: scrollingDeltaY * 10) but 120 on Windows/Linux -- so dy is
# -20/notch on a Mac and -120/notch elsewhere, and these rates give
# OVITO's exp(-0.12) on both.  wx passes raw scrollingDeltaY through, so
# macOS "natural scrolling" may flip the zoom direction vs OVITO; negate
# WHEEL_RATE if a hardware check shows your setup inverted.
WHEEL_RATE = 6e-3 if sys.platform == "darwin" else 1e-3
POLE = math.pi / 2 - 1e-6  # OrbitMode keeps phi away from the poles; this
# margin also keeps look_at's up hint from degenerating
AZ0 = math.radians(90.0 + 35.0)  # the default vantage: 35 deg past +y, ...
EL0 = math.radians(25.0)  # ... 25 deg above the horizon


class OrbitCamera:
    """OVITO's constrained orbit as a turntable around `center`: azimuth
    about the world up (+z) axis, elevation clamped at the poles, and the
    orthographic Viewport.fov as the zoom (vertical half-extent, world
    units).  Drag deltas are in window pixels, y pointing down."""

    def __init__(self, vfov, dist, az, el, center=(0.0, 0.0, 0.0)):
        self.center = np.asarray(center, np.float64)
        self.vfov, self.dist = float(vfov), float(dist)
        self.az, self.el = float(az), float(el)

    def drag(self, dx, dy, height):
        """deltaTheta = 5/h * dx, deltaPhi = -5/h * dy (OrbitMode), i.e.
        drag right to spin and drag down to look from above."""
        speed = DRAG_RATE / height
        self.az = (self.az + speed * dx) % (2.0 * math.pi)
        self.el = min(max(self.el + speed * dy, -POLE), POLE)

    def wheel(self, dy):
        """ZoomMode::zoom for ortho viewports: fov *= exp(-1e-3*delta)."""
        self.vfov *= math.exp(WHEEL_RATE * dy)

    @property
    def direction(self):
        """Unit vector from the orbit center to the camera (z-up)."""
        return np.array(
            [
                math.cos(self.el) * math.sin(self.az),
                math.cos(self.el) * math.cos(self.az),
                math.sin(self.el),
            ]
        )

    def view(self):
        """The look_at view matrix (the eye fixes the image-plane center)."""
        eye = self.center + self.dist * self.direction
        return look_at(eye, self.center, (0.0, 0.0, 1.0))
