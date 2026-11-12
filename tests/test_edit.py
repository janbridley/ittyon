"""The selection/modification workflow's pieces: the pure edit state, the
two tiles' callback protocols (driven through the handlers, no display),
and -- when a window server exists -- the built widgets themselves."""

from types import SimpleNamespace

import numpy as np
import pytest

wx = pytest.importorskip("wx")  # gui imports wx at package load

from gui import (  # noqa: E402
    ExpressionSelectionTile,
    ModifyPropertyTile,
    SceneEdits,
    Sidebar,
)


# --------------------------------------------------------------- SceneEdits
def test_edits_start_empty_and_reset_clean():
    edits = SceneEdits(6)
    assert edits.scene_kwargs() == {} and edits.summary() == "no edits"
    assert edits.selection is None and edits.count == 0
    edits.select(np.array([1, 0, 1, 0, 1, 0], bool))
    edits.apply("scale", 0.5)
    edits.apply("opacity", 0.25)
    assert edits.count == 3 and edits.live == {"scale": 0.5, "opacity": 0.25}
    assert set(edits.scene_kwargs()) == {"scales", "body_alphas"}
    edits.reset()
    assert edits.scene_kwargs() == {} and edits.selection is None
    assert edits.live == {}


def test_edits_follow_the_selection():
    """The pipeline contract: a live edit re-derives onto every new
    selection, and the selection that lost the edit gives it back."""
    edits = SceneEdits(4)
    edits.select(np.array([True, True, False, False]))
    edits.apply("scale", 0.5)
    assert edits.scales.tolist() == [0.5, 0.5, 1.0, 1.0]
    edits.select(np.array([False, False, True, True]))  # the edit MOVES
    assert edits.scales.tolist() == [1.0, 1.0, 0.5, 0.5]
    edits.clear_selection()  # a failed cell: live on nothing
    assert edits.scales.tolist() == [1.0] * 4
    assert edits.live == {"scale": 0.5}  # still live: the next selection
    edits.select(np.array([True, False, False, False]))
    assert edits.scales.tolist() == [0.5, 1.0, 1.0, 1.0]


def test_edits_are_absolute_not_compounding():
    edits = SceneEdits(4)
    edits.select(np.array([True, True, False, False]))
    edits.apply("scale", 0.5)
    edits.apply("scale", 2.0)  # replaces, never multiplies
    assert edits.scales.tolist() == [2.0, 2.0, 1.0, 1.0]
    edits.apply("opacity", 0.2)
    edits.apply("opacity", 0.9)
    assert edits.alphas.tolist() == [0.9, 0.9, 1.0, 1.0]
    # several live ops ride TOGETHER, all following the selection
    edits.select(np.array([False, True, True, False]))
    assert edits.scales.tolist() == [1.0, 2.0, 2.0, 1.0]
    assert edits.alphas.tolist() == [1.0, 0.9, 0.9, 1.0]


def test_edits_summary_names_the_live_values():
    edits = SceneEdits(4)
    assert edits.summary() == "no edits"
    edits.select(np.array([True, False, False, False]))
    edits.apply("scale", 2.0)
    assert edits.summary() == "scale x2 on 1"


def test_edits_validate_their_inputs():
    edits = SceneEdits(4)
    with pytest.raises(ValueError):
        edits.select(np.ones(5, bool))
    edits.reset()
    with pytest.raises(ValueError):  # no selection has run
        edits.apply("scale", 1.0)
    edits.select(np.ones(4, bool))
    for op, value in (("scale", 0.0), ("scale", float("inf")),
                      ("opacity", -0.1), ("opacity", 1.5), ("hue", 1.0)):
        with pytest.raises(ValueError):
            edits.apply(op, value)


def test_scene_kwargs_copy_the_arrays():
    edits = SceneEdits(3)
    edits.select(np.array([True, False, False]))
    edits.apply("scale", 3.0)
    kwargs = edits.scene_kwargs()
    kwargs["scales"][0] = 1.0  # mutating the report changes no state
    assert edits.scales[0] == 3.0


# ------------------------------------------------- the tiles' parse helpers
def test_parse_value_accepts_dirty_floats():
    assert ModifyPropertyTile.parse_value("scale", " 1.5 ") == 1.5
    assert ModifyPropertyTile.parse_value("opacity", 0) == 0.0
    for op, text in (("scale", "abc"), ("scale", "0"), ("scale", "1e9"),
                     ("opacity", "-0.1"), ("opacity", "1.5"), ("hue", "1")):
        with pytest.raises(ValueError):
            ModifyPropertyTile.parse_value(op, text)


# --------------------------------------------- the tiles, without a display
def silent(**kw):
    return SimpleNamespace(**{"SetLabel": lambda _l: None, **kw})


def test_expression_tile_protocol():
    """The live cell: run() announces successes only; a failing cell sets
    no mask (the WINDOW keeps the last good selection in force -- it hears
    nothing), evaluate_current() runs without announcing (file loads)."""
    heard = []
    good = np.array([1, 0, 1, 1], bool)

    def run(code):
        if code.startswith("bad"):
            raise ValueError("unknown name 'bad'")
        return good

    tile = ExpressionSelectionTile(run, lambda m, h: heard.append((m, h)))
    tile._editor = silent(GetValue=lambda: "frame.particles.typeid < 2")
    assert tile.evaluate_current() is good  # silent: no announce yet
    assert heard == [] and tile.mask is good
    tile.run()
    assert heard == [(good, True)]  # highlight defaults on
    assert "3 / 4 selected" in tile._status
    # a failing cell announces NOTHING: the last good selection stands
    tile._editor = silent(GetValue=lambda: "bad name")
    tile.run()
    assert tile.mask is None and len(heard) == 1
    assert tile._status == "unknown name 'bad'"
    # the code attr follows the editor, so a remount keeps the last text
    assert tile.code == "bad name"


def test_expression_tile_highlight_is_display_only():
    """The checkbox toggles through on_highlight; it never re-runs the
    cell or announces a selection."""
    heard, lit = [], []
    tile = ExpressionSelectionTile(lambda c: np.ones(2, bool),
                                   lambda m, h: heard.append(1),
                                   on_highlight=lit.append)
    tile._editor = silent(GetValue=lambda: "1")
    tile.run()
    tile._check = silent(GetValue=lambda: False)
    tile._on_check(None)
    assert heard == [1] and lit == [False] and tile.highlight is False


def test_expression_tile_debounces_typing():
    """EVT_TEXT arms a one-shot settle timer; its fire runs the cell --
    typing becomes selections at the quiet spells, not per letter."""
    heard = []
    tile = ExpressionSelectionTile(lambda c: np.array([1, 0], bool),
                                   lambda m, h: heard.append(1))
    tile.window = object()  # mounted: the arm path would build the timer
    starts = []

    class FakeTimer:  # injected: the arm path only (re)starts it
        def Start(self, ms, style=None):
            starts.append((ms, style))

        def Stop(self):
            pass

    import wx

    tile._timer = FakeTimer()
    tile._on_text(None)
    tile._on_text(None)  # every letter restarts the one-shot wait
    assert starts == [(int(tile.SETTLE * 1000), wx.TIMER_ONE_SHOT)] * 2
    tile._debounced(None)  # the typing went quiet: the cell runs
    assert heard == [1]


# --------------------------------------------------- the window's pair rule
def test_every_window_carries_the_pair():
    """_install appends the pair to ANY tile list that omits it -- custom
    lists, subclass overrides, the empty list -- and never duplicates it.
    (MainWindow.__new__: the helper touches no wx state.)"""
    from gui import TextTile
    from gui.window import MainWindow

    win = MainWindow.__new__(MainWindow)
    assert [type(t) for t in win._missing_pair([])] == [
        ExpressionSelectionTile, ModifyPropertyTile,
    ]
    assert [type(t) for t in win._missing_pair([TextTile("x")])] == [
        ExpressionSelectionTile, ModifyPropertyTile,
    ]
    brought = [ExpressionSelectionTile(lambda c: None, lambda m, h: None),
               ModifyPropertyTile(lambda op, v: "", lambda: "")]
    assert win._missing_pair(brought) == []
    # half brought: only the missing half appends
    assert [type(t) for t in win._missing_pair(brought[:1])] == [
        ModifyPropertyTile,
    ]


# ---------------------------------------------------------- widget-level wx# ---------------------------------------------------------- widget-level wx
@pytest.fixture(scope="module")
def app():
    try:
        a = wx.App(False)
    except (SystemExit, RuntimeError) as e:  # no display / no gui session
        pytest.skip(f"no display for wx widgets: {e}")
    yield a


@pytest.fixture
def sidebar(app):
    frame = wx.Frame(None, title="t")
    bar = Sidebar(frame)
    frame.Show()
    yield bar
    frame.Destroy()


def test_both_tiles_build_in_the_sidebar(sidebar):
    selection = ExpressionSelectionTile(
        lambda code: np.array([1, 0, 1], bool), lambda m, h: None
    )
    modify = ModifyPropertyTile(lambda op, v: "", lambda: "")
    sidebar.add(selection)
    sidebar.add(modify)
    assert selection.alive and modify.alive
    assert selection._editor.GetValue() == "frame.particles.typeid == 0"
    assert modify._choice.GetCount() == 2 and modify._field.GetValue() == "1.5"
    # nothing overhangs the pinned column
    assert sidebar.GetVirtualSize().width <= sidebar.GetClientSize().width + 1
