"""SO(4) rotations as double versors: a pair of ordinary quaternions.

A *double versor* is a pair of unit quaternions ``(q_l, q_r)`` acting on
4-vectors (viewed as quaternions) with the double-sided product

    p' = q_l p q_r

-- the 4D analogue of the 3D versor's ``p' = q p q*``: two quaternion
multiplications instead of a 4x4 matrix, and no angle pair that can
gimbal or degenerate.  Every rotation in SO(4) factors into a
left-isoclinic part and a right-isoclinic part this way, and the pair
double-covers SO(4) exactly as one versor double-covers SO(3) (see
Wikipedia, "Rotations in 4-dimensional Euclidean space").

This module is the operations the gui's 4D mode needs, ported to
numpy/rowan from hoomd-vector's ``DoubleVersor`` (``doubleversor.rs``,
Regents of the University of Michigan, BSD 3-Clause): identity, combine
(composition -- the right factor composes in reverse, the one ordering
that is easy to get wrong), inverted, normalized, the double-sided
action, the 4x4 matrix, and the simple plane rotation the turntable
composes.

Vectors are rowan quaternions, scalar first: a 4D point ``(w, x, y, z)``
*is* the quaternion ``(w, x, y, z)``.  A GSD frame stores ``(x, y, z,
charge)``, so its 4D points reach `rotate` as the columns reordered --
w first (``gui.scene.Scene4D`` does exactly that once, at construction).
"""

import numpy as np
import rowan

__all__ = ["DoubleVersor"]


def _mul(a, b):
    """The quaternion product, vectorized over leading axes: `a` and `b`
    are (4,) or (N, 4) (rowan order), the result broadcasts likewise.

    Written out instead of ``rowan.multiply`` because it is ~3x faster at
    500 000 points (the same product: tests check it against rowan to
    1e-15).  For BULK rotation prefer ``to_matrix()``: one matrix-vector
    product is another 4x faster still, doubleversor.rs's own
    recommendation -- this product is for the pair algebra and single
    points."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


class DoubleVersor:
    """A rotation of 4D space as two unit quaternions ``(q_l, q_r)``:
    ``p -> q_l p q_r`` on 4-vectors read as quaternions (rowan order,
    scalar first, i.e. (w, x, y, z))."""

    __slots__ = ("q_l", "q_r")

    def __init__(self, q_l=(1.0, 0.0, 0.0, 0.0), q_r=(1.0, 0.0, 0.0, 0.0)):
        """The versor pair, each component normalized to unit length (a
        zero or non-finite quaternion raises -- a non-unit pair is not a
        rotation)."""
        self.q_l = self._unit(q_l, "q_l")
        self.q_r = self._unit(q_r, "q_r")

    @staticmethod
    def _unit(q, name):
        q = np.asarray(q, np.float64).reshape(4)
        n = float(np.linalg.norm(q))
        if not np.isfinite(n) or not n > 0.0:
            raise ValueError(f"{name} must be a finite nonzero quaternion, got {q}")
        return q / n

    @classmethod
    def identity(cls) -> "DoubleVersor":
        """The identity rotation: both components (1, 0, 0, 0)."""
        return cls()

    @classmethod
    def simple(cls, axis, angle: float) -> "DoubleVersor":
        """The SIMPLE rotation by `angle` in the plane spanned by the
        scalar (w) axis and `axis` (any nonzero 3-vector; normalized
        here), identity on the orthogonal 2-plane:
        ``q_l = q_r = exp(axis * angle / 2)``, so the +w side turns
        toward +axis by `angle`.  The secondary turntable's increment
        (equal isoclinic components compose to a simple rotation)."""
        u = np.asarray(axis, np.float64).reshape(3)
        n = float(np.linalg.norm(u))
        if not np.isfinite(n) or not n > 0.0:
            raise ValueError(f"the plane axis must be a finite nonzero 3-vector, got {u}")
        u /= n
        angle = float(angle)
        q = np.concatenate(([np.cos(angle / 2.0)], np.sin(angle / 2.0) * u))
        return cls(q, q)

    def normalized(self) -> "DoubleVersor":
        """The pair renormalized onto the manifold (unit components -- the
        constructor's own projection; repeated `combine`s drift off it
        only in the last ulps)."""
        return DoubleVersor(self.q_l, self.q_r)

    def combine(self, other: "DoubleVersor") -> "DoubleVersor":
        """The composition: ``self.combine(other)`` first applies `other`,
        then `self`.  The left components multiply in application order,
        the right components in REVERSE -- ``(q_l self.q_l o.q_l,
        o.q_r self.q_r)`` -- which is what makes the pair a group
        (doubleversor.rs's combine, verbatim)."""
        return DoubleVersor(_mul(self.q_l, other.q_l), _mul(other.q_r, self.q_r))

    def inverted(self) -> "DoubleVersor":
        """The inverse rotation: both components conjugated."""
        return DoubleVersor(rowan.conjugate(self.q_l), rowan.conjugate(self.q_r))

    def rotate(self, v):
        """Rotate 4-vectors: `v` one (4,) point or an (N, 4) array, in
        rowan order (w, x, y, z); returns the same leading shape."""
        v = np.asarray(v, np.float64)
        if v.ndim not in (1, 2) or v.shape[-1] != 4:
            raise ValueError(f"4-vectors are (4,) or (N, 4), got {v.shape}")
        return _mul(_mul(self.q_l, v), self.q_r)

    def to_matrix(self) -> np.ndarray:
        """The 4x4 matrix M with ``M @ (w, x, y, z)`` equal to
        ``rotate((w, x, y, z))``: the left-multiplication matrix of
        ``q_l`` times the right-multiplication matrix of ``q_r`` (the
        port of doubleversor.rs's ``From<DoubleVersor> for
        RotationMatrix<4>``; used as the independent reference the
        projection tests check the double-sided product against)."""
        a, b, c, d = self.q_l
        p, q, r, s = self.q_r
        l_mat = np.array(
            [[a, -b, -c, -d], [b, a, -d, c], [c, d, a, -b], [d, -c, b, a]]
        )
        r_mat = np.array(
            [[p, -q, -r, -s], [q, p, s, -r], [r, -s, p, q], [s, r, -q, p]]
        )
        return l_mat @ r_mat

    def __repr__(self) -> str:
        ql = np.array2string(self.q_l, precision=6, separator=", ")
        qr = np.array2string(self.q_r, precision=6, separator=", ")
        return f"DoubleVersor(q_l={ql}, q_r={qr})"
