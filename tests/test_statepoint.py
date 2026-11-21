"""Signac metadata discovery and display."""

from types import SimpleNamespace

import pytest

pytest.importorskip("wx")

from gui import MainWindow, read_statepoint, statepoint_overlay


def test_statepoint_loads_again_in_the_same_directory(tmp_path):
    pytest.importorskip("matplotlib")
    sidecar = tmp_path / "signac_statepoint.json"
    path = tmp_path / "trajectory.gsd"
    win = MainWindow.__new__(MainWindow)
    win._statepoint = card = statepoint_overlay()
    win.sidebar = SimpleNamespace(tiles=())
    win.canvas = SimpleNamespace(request_draw=lambda: None)

    sidecar.write_text('{"n": 10, "shape": "Cell"}')
    win._load_statepoint(path)
    assert card.visible and card.state.selected == ["n", "shape"]
    card.state.selected = ["shape"]

    sidecar.write_text('{"n": 20, "shape": "Cube", "seed": 7}')
    win._load_statepoint(path)
    assert card.state.statepoint["n"] == 20
    assert card.state.selected == ["shape", "seed"]

    sidecar.write_bytes(b"\xff")
    assert read_statepoint(path) is None
    win._load_statepoint(path)
    assert not card.visible


def test_statepoint_card_draws_selected_values_as_text():
    pytest.importorskip("matplotlib")
    card = statepoint_overlay()
    card.state.load({"literal": r"$\oops$"})
    assert card.record(640, 480).image[..., 3].any()
    card.state.selected = []
    card.mark_stale()
    assert not card.record(640, 480).image[..., 3].any()
