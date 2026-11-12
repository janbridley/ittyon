"""Shared test scaffolding: one camera, one light, image/physics tolerances.

Physics correctness is what these tests check; rendered images are compared
within a small quantum tolerance (MSAA and float rounding are not semantics),
never byte for byte.  Structural assertions (shapes, dtypes, indices, exact
hand cases) stay exact where they pin an interface rather than a bit pattern.
"""

import importlib.util
from pathlib import Path

import numpy as np

import ittyon
from ittyon.geometry import SOUP_DTYPE

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "268.gsd"  # the reference trajectory several tests read

EYE = np.array([0.0, 0.0, 10.0])
VIEW = ittyon.look_at(EYE, [0, 0, 0], (0, 1, 0))
LIGHT = np.array([0.3, -0.2, 0.927])  # a unit oblique light
LZ = np.array([0.0, 0.0, 1.0])
W = H = 64
VFOV = 8.0


def std_camera():
    """The standard camera and light used by the raster tests."""
    return VIEW, LZ


def pixel_of(view, vfov, p, w, h):
    """(x, y) pixel of world point p under the ortho camera."""
    c = view[:3, :3] @ np.asarray(p, float) + view[:3, 3]
    ndc = (c[0] / (vfov * w / h), c[1] / vfov)
    return (
        int(round((ndc[0] * 0.5 + 0.5) * (w - 1))),
        int(round(h - 1 - (ndc[1] * 0.5 + 0.5) * (h - 1))),
    )


def shade(color, lam=1.0, a=1.0, s=1.0, ls=1.0, sky=0.0):
    """The Tachyon medium/full shader formula on a fully covered sample."""
    lam = lam if lam > ittyon.MINCONTRIB else 0.0
    m = ittyon.MAT_AMBIENT + ittyon.MAT_DIFFUSE * (
        ls * ittyon.DIRECT_LIGHT_I * lam * s + sky * a
    )
    return np.clip(np.asarray(color, float) * m, 0.0, 1.0)


def rbyte(x):
    """The composite path's quantization: floor(255 x + 1/2), as ints."""
    return np.clip(np.floor(np.asarray(x, float) * 255.0 + 0.5), 0, 255).astype(int)


def assert_image_close(got, want, tol=1, msg=None):
    """Every channel of every pixel within `tol` quanta (never byte-exact)."""
    got, want = np.asarray(got), np.asarray(want)
    assert got.shape == want.shape, (msg, got.shape, want.shape)
    diff = np.abs(got.astype(np.int64) - want.astype(np.int64))
    assert diff.max() <= tol, (msg, int(diff.max()), tol)


def assert_physics_close(occ, S, occ_ref, S_ref, acc=1e-4, s=1e-6):
    """Accessibility far below 8-bit resolution and shadow transmittance."""
    occ, S = np.asarray(occ), np.asarray(S)
    acc_err = np.abs(
        (1 - np.clip(occ, 0, 1)) - (1 - np.clip(np.asarray(occ_ref), 0, 1))
    ).max()
    assert acc_err < acc, acc_err
    assert np.abs(S - np.asarray(S_ref)).max() < s


def load_example(name):
    """One docs/examples module, loaded by path."""
    path = ROOT / "docs" / "examples" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_example", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sphere_scene(colors=((0.85, 0.45, 0.10), (0.15, 0.45, 0.85)),
                 alphas=(1.0, 1.0)):
    """Two unit spheres side by side, their sprites and PixelScene."""
    sph = ittyon.sphere(1.0)
    pos = np.array([[0.0, 0, 0.0], [2.0, 0, 0.0]])
    tid = np.array([0, 1])
    quat = np.tile([1.0, 0, 0, 0], (2, 1))
    view = ittyon.look_at(EYE, [0, 0, 0], (0, 1, 0))
    light = ittyon.key_light_dir(view)
    px = ittyon.PixelScene(pos, quat, [sph, sph], tid, np.asarray(alphas)[tid], light)
    sprites = ittyon.build_sprites(pos, tid, [sph, sph], list(colors), list(alphas))
    return pos, sprites, px, view, light


def render_spheres(sprites, px, view, light, w=64, h=64, vfov=4.0):
    return ittyon.render_rgba(
        np.zeros(0, SOUP_DTYPE), np.zeros(0), np.zeros(0), w, h, view,
        vfov, light, light_scale=ittyon.AO_LIGHT_SCALE, sky=ittyon.AO_SKY,
        sprites=sprites, pixel=px,
    )
