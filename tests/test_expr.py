"""The expression cell: last-expression semantics, the frame binding, the
coercion rules.  Pure Python -- a fake frame stands in for gsd's (the
real frames are exercised in test_gsd.py), so this runs everywhere."""

import numpy as np
import pytest

from gui.expr import evaluate  # noqa: E402


class FakeParticles:
    def __init__(self, n):
        self.N = n
        rng = np.random.default_rng(n)
        self.typeid = rng.integers(0, 3, n)
        self.position = rng.normal(size=(n, 3))
        self.mass = 1.0 + rng.random(n)
        self.diameter = np.ones(n)


class FakeFrame:
    """The gsd.hoomd.Frame surface a cell touches (particles.* and log)."""

    def __init__(self, n):
        self.particles = FakeParticles(n)
        self.log = {"grain/polar_deg": np.linspace(0, 90, n)}


@pytest.fixture
def frame():
    return FakeFrame(16)


def test_the_last_expression_selects(frame):
    mask = evaluate("frame.particles.typeid == 0", frame)
    assert mask.dtype == bool and mask.shape == (16,)
    assert mask.tolist() == (frame.particles.typeid == 0).tolist()


def test_statements_run_before_the_selection(frame):
    code = ("t = frame.particles.typeid\n"
            "m = (t == 1) | (t == 2)\n"
            "m & (frame.particles.mass > 1.5)")
    got = evaluate(code, frame)
    t, mass = frame.particles.typeid, frame.particles.mass
    assert got.tolist() == (((t == 1) | (t == 2)) & (mass > 1.5)).tolist()


def test_the_bound_names(frame):
    assert evaluate("np.arange(N) < 8", frame).tolist() == [True] * 8 + [False] * 8
    assert evaluate("len(frame.particles.typeid) == N", frame).tolist() == [True] * 16


def test_a_scalar_broadcasts_and_nonzero_is_true(frame):
    assert evaluate("1", frame).all()
    assert not evaluate("0", frame).any()
    assert evaluate("np.nan", frame).all()  # nonzero, like any float


def test_the_log_dictionary_reads_by_its_own_keys(frame):
    got = evaluate("frame.log['grain/polar_deg'] > 45", frame)
    assert got.tolist() == (frame.log["grain/polar_deg"] > 45).tolist()


@pytest.mark.parametrize("code, error", [
    ("", ValueError),                       # nothing to select
    ("pass", ValueError),                   # no final expression
    ("x = 1", ValueError),                  # ends in a statement
    ("m = frame.particles.typeid == 0\npass", ValueError),
    ("frame.particles.typeid ==", SyntaxError),
    ("typeid == 0", NameError),             # it is frame.particles.typeid
    ("np.ones(3, bool)", ValueError),       # wrong length
    ("frame.particles.position", ValueError),  # (N, 3): not one per particle
    ("frame.particles.position[:, 0]", None),  # ...but a column is
])
def test_bad_cells_raise_with_their_own_errors(frame, code, error):
    if error is None:
        assert evaluate(code, frame).shape == (16,)
        return
    with pytest.raises(error):
        evaluate(code, frame)


def test_the_error_names_the_shape_it_got(frame):
    with pytest.raises(ValueError, match="one value per particle"):
        evaluate("np.ones((4, 4), bool)", frame)
