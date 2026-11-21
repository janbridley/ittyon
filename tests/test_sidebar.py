"""The sidebar and its tiles: the swappable-tile API on a real wx window
(add/insert/remove/replace/move/clear, the shipped widgets), plus the
pure helpers, which run without a display.

wx widgets need a window server; on headless machines wx.App raises
SystemExit at creation, and every widget test skips.  The pure-logic
tests below it (resolution and value parsing, callback protocols)
run everywhere and drive the same code paths."""

import numpy as np
import pytest

wx = pytest.importorskip("wx")

from gui import (  # noqa: E402
    RenderTile,
    TextTile,
    Tile,
    TileFrame,
)


# ------------------------------------------------------------ pure helpers
def test_parse_resolution_accepts_dirty_ints():
    assert RenderTile.parse_resolution("1280", " 960 ") == (1280, 960)
    assert RenderTile.parse_resolution(320, "240") == (320, 240)
    for bad in (("", ""), ("12.5", "10"), ("0", "10"), ("-3", "10"),
                ("10", "99999999"), ("ten", "10")):
        with pytest.raises(ValueError):
            RenderTile.parse_resolution(*bad)


# ---------------------------------------------------------- widget-level wx
def test_sidebar_measures_and_never_scrolls_sideways(sidebar):
    """The typographic ruler is real (char and row in device pixels) and
    the column reports a ZERO horizontal scroll rate: tiles are laid out
    to the width they get, so no horizontal scrollbar can appear."""
    u = sidebar.units
    assert 3 < u.char < 40 and 8 < u.row < 60 and u.rh(4) == 4 * u.rh(1)
    assert 20 * u.char < sidebar.GetMinSize().width < 45 * u.char
    px, _ = sidebar.GetScrollPixelsPerUnit()
    assert px == 0


def test_nothing_overhangs_the_right_edge(sidebar):
    """The regression the drawn frames exposed: a sizer never lays out
    below its items' minimum widths, so with min-width text boxes and
    sliders the stack came out wider than the column and clipped at the
    right edge.  The virtual width is pinned to the client width and the
    flexible widgets carry min width 1 -- after a relayout with a wall
    of tiles, nothing is wider than the client area."""
    sidebar.add(TextTile("x" * 120))
    sidebar.add(RenderTile(lambda w, h: None))
    sidebar.add(TextTile("y" * 90, rows=3))
    sidebar._relayout()
    assert sidebar.GetVirtualSize().width <= sidebar.GetClientSize().width + 1
    for tile in sidebar.tiles:
        assert tile.holder.GetSize().width <= sidebar.GetClientSize().width + 1


def test_tiles_span_the_sidebar_exactly(sidebar):
    """A mounted tile's frame is exactly the sidebar's content width, and
    its content sits inside the drawn (rounded) frame."""
    sidebar.add(TextTile("hello", rows=4))
    sidebar.add(TextTile("world"))
    sidebar._relayout()
    gap = sidebar._gap
    for tile in sidebar.tiles:
        frame_w = tile.holder.GetSize().width
        want = sidebar.GetClientSize().width - 2 * gap
        assert abs(frame_w - want) <= 1, (frame_w, want)


def test_tile_rides_in_a_rounded_frame(sidebar):
    """The tile rides in a drawn TileFrame under a bold heading: the
    heading the Sidebar builds is the frame's FIRST child, the content
    window it returned the second (TextTile(text, title): content first,
    title second -- RenderTile takes its the same way)."""
    tile = TextTile("hi", "Notes")
    sidebar.add(tile)
    assert isinstance(tile.holder, TileFrame)
    head, content = tile.holder.GetChildren()
    assert head.GetLabel() == "Notes"  # the mounted heading
    assert content.GetId() == tile.window.GetId()  # the same widget
    assert content.GetLabel() == "hi"


def test_rows_fix_a_tiles_height_in_text_lines(sidebar):
    """TextTile(rows=4) is four text rows tall (the Units' row), not the
    text's natural height; rows=None keeps the natural height."""
    tall = TextTile("short", rows=4)
    auto = TextTile("short")
    sidebar.add(tall)
    sidebar.add(auto)
    sidebar._relayout()
    assert tall.window.GetMinSize().y == sidebar.units.rh(4)
    assert auto.rows is None and auto.window.GetMinSize().y != sidebar.units.rh(4)


def test_sidebar_stacks_swaps_and_clears(sidebar):
    a, b, c = TextTile("aaa", "A"), TextTile("bbb", "B"), TextTile("ccc", "C")
    sidebar.add(a)
    sidebar.add(c)
    sidebar.insert(1, b)
    assert sidebar.tiles == (a, b, c)
    assert [t.text for t in sidebar] == ["aaa", "bbb", "ccc"]  # content
    assert [t.title for t in sidebar] == ["A", "B", "C"]  # headings
    assert sidebar.index(c) == 2 and b in sidebar and a.alive

    d = TextTile("ddd", "D")
    sidebar.replace(b, d)  # the swappable-tiles primitive: same slot
    assert sidebar.tiles == (a, d, c) and not b.alive
    assert b.sidebar is None and b.window is None  # free to mount elsewhere

    sidebar.move(d, 2)  # keep widgets, change position
    assert sidebar.tiles == (a, c, d) and d.alive

    sidebar.remove(a)
    assert sidebar.tiles == (c, d) and len(sidebar) == 2
    sidebar.clear()
    assert sidebar.tiles == () and not c.alive and not d.alive
    with pytest.raises(ValueError):  # removing an unmounted tile
        sidebar.remove(c)


def test_sidebar_rejects_foreign_and_double_mounts(sidebar):
    class NotATile:
        pass

    with pytest.raises(TypeError):
        sidebar.add(NotATile())
    tile = TextTile("t", "x")
    sidebar.add(tile)
    with pytest.raises(ValueError, match="already mounted"):
        sidebar.add(tile)
    other = TextTile("u", "y")
    sidebar.remove(tile)
    sidebar.add(other)  # the first tile's slot is reusable after removal


def test_a_tile_can_remount_elsewhere(sidebar):
    tile = TextTile("hello", "t")
    sidebar.add(tile)
    sidebar.remove(tile)
    sidebar.add(tile)  # widgets rebuilt, state kept on the tile object
    assert tile.alive and tile.window is not None
    assert tile.window.GetLabel() == "hello"


def test_render_tile_builds_controls_and_reports(sidebar):
    img = np.full((4, 5, 4), 127, np.uint8)
    tile = RenderTile(lambda w, h: img, size=(320, 240))
    sidebar.add(tile)
    assert tile._w.GetValue() == "320" and tile._h.GetValue() == "240"
    tile._w.SetValue("not a number")  # invalid input: no dialog, no file
    tile._on_button(None)
    assert "pixel" in tile._note.GetLabel()
    tile._w.SetValue("5")  # valid again: run the whole render-to-file path
    tile._h.SetValue("4")
    tile._ask_path = lambda w, h: "/tmp/ittyon-test-tile.png"  # no dialog
    tile._on_button(None)
    assert tile._note.GetLabel().startswith("wrote /tmp/ittyon-test-tile.png")
    with open("/tmp/ittyon-test-tile.png", "rb") as fh:  # a real PNG
        assert fh.read(8) == b"\x89PNG\r\n\x1a\n"


def test_custom_tile_subclass(sidebar):
    """The OO extension point: any wx content rides in a tile."""

    class CountTile(Tile):
        def build(self, parent):
            self.window = wx.Button(parent, label="0")
            self.count = 0
            self.window.Bind(wx.EVT_BUTTON, self._click)
            return self.window

        def _click(self, _e):
            self.count += 1
            self.window.SetLabel(str(self.count))

    tile = CountTile("counter")
    sidebar.add(tile)
    tile._click(None)
    tile._click(None)
    assert tile.count == 2 and tile.window.GetLabel() == "2"


def test_4d_png_name_and_outline():
    from types import SimpleNamespace

    from gui import DoubleVersor, MainWindow, RenderTile

    win = MainWindow.__new__(MainWindow)
    win.scene = SimpleNamespace(rotation=DoubleVersor.simple((1, 0, 0), 0.5),
                                render=lambda *args, **kwargs: kwargs["capsules"])
    win.viewer = SimpleNamespace(cam=SimpleNamespace(view=lambda: None, vfov=1),
                                 overlays=(), outline=False)
    tile = RenderTile(win._render_png, filename=win._render_stem)
    assert tile.default_name(640, 480) == "ittyon_0.878_-0.479_0.000_0.000_640x480.png"
    assert len(win._render_png(640, 480)) == 0
    win.viewer.outline = True
    assert win._render_png(640, 480) is None
    win.scene.rotation = None
    assert tile.default_name(640, 480) == "ittyon_640x480.png"
