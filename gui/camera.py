"""The gui's cameras: OVITO's constrained orbit, and the 4D turntable.

OrbitCamera is the OVITO navigation math, transcribed from
NavigationModes.cpp (math and sources in the README): OrbitMode's
constrained branch -- azimuth about the world up axis through the orbit
center at 5/height radians per pixel, elevation clamped at the poles -- and
ZoomMode's orthographic rule, fov *= exp(-1e-3 * angleDelta.y()).  The
scene is assumed centered at the orbit center, so there is no panning.

Turntable4D is the secondary turntable of 4D mode (SHIFT-drag): SO(4) as
a gui.versor.DoubleVersor, composed INCREMENTALLY from screen-anchored
w-plane drags -- the state, not a pair of angles, for the reason its
docstring proves (a two-angle w-family pins the dropped direction to one
hyperplane).  It produces rotations; gui.scene.Scene4D consumes them.
"""

import math
import sys

import numpy as np

from ittyon import look_at

from .versor import DoubleVersor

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


class Turntable4D:
    """The secondary turntable: SHIFT-drag turns a 4D scene through the
    fourth dimension.

    The state is the current rotation as a `gui.versor.DoubleVersor`
    (SO(4) as a pair of unit quaternions -- the 4D analogue of the versor
    OrbitCamera's angles stand for).  Drag deltas compose SCREEN-ANCHORED
    w-plane increments onto it: a horizontal drag rotates the (w,
    screen-right) plane, a vertical drag the (w, screen-down) plane, each
    a simple rotation (`DoubleVersor.simple`) whose +w side flows in the
    drag's direction -- the classic tesseract turn, but "grabbing" the
    projection: content hidden along w swings into view where you drag.
    The increment axes are the view matrix's rows (image space, after the
    scene rotation and before the w-drop), so the feel survives the 3D
    camera orbit: screen-relative, not world-anchored.

    The state is INCREMENTAL on purpose, not a function of two angles
    like OrbitCamera.  A stateless (w, x)/(w, z) angle pair is a fixed
    2-parameter family whose dropped w direction stays exactly in the xzw
    hyperplane (both plane rotations fix y) -- no camera can ever make it
    look "past y into w" -- and it could not be screen-anchored at all.
    Composed pair increments are confined to that family only while BOTH
    screen axes lie in the xz-plane (a camera looking exactly along y,
    where the drags degenerate into the stateless pair; any orbit step
    leaves that one view, and off it the same drags push the dropped
    direction off the pinned hyperplane), and every simple w-plane
    rotation is one drag away once the camera shows its axis.  There are
    no poles to clamp: SO(4) has none.

    `drag` takes the deltas in window pixels (y down), the drag HEIGHT in
    device pixels (the 3D turntable's own DRAG_RATE rule, so a full-height
    drag turns 5 radians), and the current view matrix (its first two
    rows are the image-space screen axes)."""

    def __init__(self, rate=DRAG_RATE):
        self.rate = float(rate)
        self.reset()

    def reset(self) -> None:
        """Back to the identity rotation (the plain xyz-hyperplane view:
        w dropped, nothing turned)."""
        self.rotation = DoubleVersor.identity()

    def drag(self, dx, dy, height, view) -> None:
        """Compose one drag step: horizontal then vertical, in image
        space (`view`'s rows are the screen axes)."""
        speed = self.rate / float(height)
        right, up = np.asarray(view, np.float64)[:2, :3]
        # +w flows toward the drag: right for dx > 0, screen-down (-up)
        # for dy > 0; increments apply current-first, then horizontal,
        # then vertical (a fixed order -- SO(4) increments do not commute)
        self.rotation = (
            DoubleVersor.simple(-up, speed * dy)
            .combine(DoubleVersor.simple(right, speed * dx))
            .combine(self.rotation)
            .normalized()
        )
