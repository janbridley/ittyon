"""docs/examples' shared scaffolding: the show() tail hands gui.view the
ink kwargs only when the ink is on (gui.view defaults the width itself,
and a None edge_width is no width at all), and every example module
still imports through the shared bootstrap."""

import pytest

from helpers import load_example

EXAMPLES = ("fcc", "cubes_and_spheres", "pentagonal_prisms", "gsd_read",
            "fcc_bonds", "four_dimensional")


class _Args:
    no_sidebar = False


def test_show_omits_the_ink_kwargs_when_off(monkeypatch):
    """fcc --view carries no ink: show() must NOT hand gui.view an
    edge_width (None is not a width -- Scene rejects float(None))."""
    import gui

    seen = []
    monkeypatch.setattr(gui, "view", lambda *a, **kw: seen.append(kw))
    _common = load_example("_common")
    _common.show(_Args(), None, None, None, None, None, None,
                 capsules="c", title="t")
    assert "edges" not in seen[0] and "edge_width" not in seen[0]
    _common.show(_Args(), None, None, None, None, None, None,
                 edges=True, edge_width=0.2)
    assert seen[1] == dict(alphas=None, capsules=None, title=None,
                           tiles=None, edges=True, edge_width=0.2)


@pytest.mark.parametrize("name", EXAMPLES)
def test_every_example_imports(name):
    """The shared bootstrap (_common's path wiring, the fcc re-exports
    fcc_bonds consumes) stays intact."""
    if name in ("gsd_read", "four_dimensional"):  # they import the gui (wx)
        pytest.importorskip("wx")
    load_example(name)  # must not raise


def test_the_4d_stage_orientation_readout():
    pytest.importorskip("wx")
    pytest.importorskip("matplotlib")
    import numpy as np

    from gui import DoubleVersor

    readout = load_example("four_dimensional").stage_orientation(DoubleVersor.identity())
    assert readout.follow_view
    original = readout.record(640, 480).image
    readout.rotation = DoubleVersor.simple((1, 0, 0), 0.7)
    readout.mark_stale()
    assert not np.array_equal(readout.record(640, 480).image, original)
