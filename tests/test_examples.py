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


def test_the_4d_annotation_card(tmp_path):
    """four_dimensional's matplotlib card: a follow_frames overlay whose
    record carries the panel's own pixel size (transparent off the ink,
    ink present, upright at two very different sizes), and whose content
    re-rasterizes when the loaded frame changes."""
    pytest.importorskip("wx")  # the gui import chain
    pytest.importorskip("matplotlib")
    gh = pytest.importorskip("gsd.hoomd")
    import numpy as np

    from gui import DoubleVersor, overlay_records, read_frame

    def frame(shift):
        f = gh.Frame()
        f.particles.N = 3
        f.particles.position = np.arange(9.0).reshape(3, 3) * 0.25 + shift
        f.particles.charge = np.array([0.5, -1.5, 2.25])  # 4D: charge = w
        f.particles.types = ["A"]
        f.particles.typeid = np.zeros(3, np.int64)
        f.particles.type_shapes = [{}]
        f.configuration.box = [8.0, 8.0, 8.0, 0.0, 0.0, 0.0]
        return f

    path = tmp_path / "two.gsd"
    with gh.open(name=str(path), mode="w") as t:
        t.append(frame(0.0))
        t.append(frame(1.0))

    m = load_example("four_dimensional")
    g = read_frame(path, 0)
    card = m.card(g, DoubleVersor.identity())
    r = overlay_records([card], 640, 480)[0]
    assert r.image.shape == (r.h, r.w, 4) and r.image.dtype == np.uint8
    wash = r.image[..., 3]  # the card's own 0.82 white wash everywhere
    assert 200 <= wash.min() < 255 and wash.max() == 255
    dark = (r.image[..., :3].max(-1) < 120) & (wash > 0)
    assert dark.sum() > 200  # the annotation text itself is there
    big = overlay_records([card], 1280, 960)[0]
    assert big.w > r.w and big.image.shape[:2] != r.image.shape[:2]
    first = r.image
    card.frame_changed(read_frame(path, 1))  # the counter moved
    assert not np.array_equal(overlay_records([card], 640, 480)[0].image,
                              first)
