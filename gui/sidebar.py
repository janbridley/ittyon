"""The sidebar: a scrolling stack of swappable tiles beside the canvas.

The Sidebar (a wx.ScrolledWindow) is the only thing that creates and
destroys tile widgets.  Its methods rearrange the stack at runtime --
`add`, `insert`, `remove`, `replace`, `move`, `clear` -- and it re-flows
after every change; the tiles are pure content (gui.tiles.Tile).

Sizing is typographic (Units): every tile spans the sidebar's width
exactly -- the column never scrolls sideways, its content wraps or
shrinks instead -- and each tile rides in a TileFrame, a thin rounded
rectangle drawn around it.  Widths, paddings, gaps, the corner radius and
tile heights are measured in the system monospace font's advance (CHAR)
and line height (ROW), so a 4-row tile is four text lines tall and every
measure scales with the font and DPI.
"""

import wx

from .tiles import Tile

# the sidebar's proportions, in text rows / chars (Units below)
WIDTH_CHARS = 30  # the sidebar's default width, in characters
GAP_ROWS = 0.6  # between tile frames
PAD_ROWS = 0.5  # inside a frame, around the content
RADIUS_ROWS = 0.35  # the rounded corner: a few px at a ~20 px row


class Units:
    """The sidebar's typographic ruler, taken from the system monospace
    font (wx's teletype family, at the GUI font's point size): CHAR is
    one advance width, ROW one line height (ascender + descender).  `cw`/
    `rh` turn counts into pixels, so sizes are stated as "a 6-char box"
    or "a 4-row tile" and stay proportional to the font -- and, since wx
    reports logical pixels, to the display's scale."""

    def __init__(self, window):
        point = wx.SystemSettings.GetFont(wx.SYS_DEFAULT_GUI_FONT).GetPointSize()
        self.font = wx.Font(wx.FontInfo(point).Family(wx.FONTFAMILY_TELETYPE))
        self.bold = self.font.Bold()
        window.SetFont(self.font)  # tiles inherit it through their frames
        advance, _ = window.GetTextExtent("MM")  # two glyphs: monospace
        _, self.row = window.GetTextExtent("Mg")
        self.char = advance / 2.0

    def cw(self, chars) -> int:
        """`chars` character widths, in pixels."""
        return int(round(chars * self.char))

    def rh(self, rows) -> int:
        """`rows` line heights, in pixels."""
        return int(round(rows * self.row))


class TileFrame(wx.Panel):
    """A tile's chrome: a thin rounded rectangle drawn around the tile's
    content -- a 1 px antialiased stroke, a RADIUS_ROWS corner, the
    theme's gray -- so each tile reads as one bordered card in the stack.
    The border is drawn, not a native style, which is what keeps the
    radius a few pixels and the pen thin at any font size."""

    def __init__(self, parent, units):
        super().__init__(parent, style=wx.BORDER_NONE)
        self.SetFont(units.font)
        self._radius = units.rh(RADIUS_ROWS)
        self.Bind(wx.EVT_PAINT, self._on_paint)

    def _on_paint(self, _event):
        w, h = self.GetClientSize()
        if w < 2 or h < 2:
            return
        dc = wx.PaintDC(self)
        gc = wx.GraphicsContext.Create(dc)
        gc.SetPen(
            gc.CreatePen(
                wx.Pen(wx.SystemSettings.GetColour(wx.SYS_COLOUR_GRAYTEXT), 1)
            )
        )
        path = gc.CreatePath()
        path.AddRoundedRectangle(
            0.5, 0.5, w - 1.0, h - 1.0, min(self._radius, w / 2.0, h / 2.0)
        )
        gc.StrokePath(path)


class Sidebar(wx.ScrolledWindow):
    """The tile host: one scrolling column of framed tiles at a fixed
    width, laid out by a vertical sizer with a stretch spacer holding the
    tiles to the top.  The column NEVER scrolls sideways: it reports a
    zero horizontal scroll rate and tiles are laid out to the width they
    are given (wrapping text, shrinking sliders), so a tile is always
    exactly as wide as the sidebar."""

    def __init__(self, parent, width=None):
        super().__init__(parent, style=wx.BORDER_SIMPLE)
        self.units = units = Units(self)
        self._gap, self._pad = units.rh(GAP_ROWS), units.rh(PAD_ROWS)
        if width is None:  # font-derived default: 30 characters wide
            width = units.cw(WIDTH_CHARS) + 2 * (self._gap + self._pad)
        self._tiles = []
        self._box = wx.BoxSizer(wx.VERTICAL)
        self._box.AddStretchSpacer(1)  # tiles stay top-aligned
        self.SetSizer(self._box)
        self.SetScrollRate(0, units.rh(0.5))  # 0: no horizontal scrolling
        self.SetMinSize((width, -1))
        self.Bind(wx.EVT_SIZE, self._on_size)

    # ----------------------------------------------------------------- read
    @property
    def tiles(self) -> tuple:
        """The mounted tiles, top to bottom."""
        return tuple(self._tiles)

    @property
    def content_width(self) -> int:
        """Pixels of content width a tile may use (for wrapping): the
        column's width minus the frames' margins and inner padding."""
        return max(
            self.GetClientSize().width - 2 * self._gap - 2 * self._pad,
            self.units.cw(8),
        )

    def __len__(self):
        return len(self._tiles)

    def __iter__(self):
        return iter(self.tiles)

    def __contains__(self, tile):
        return tile in self._tiles

    def index(self, tile) -> int:
        """The tile's position in the stack (ValueError when absent)."""
        return self._tiles.index(tile)

    # --------------------------------------------------------------- mutate
    def add(self, tile) -> Tile:
        """Append `tile` at the bottom of the stack."""
        return self.insert(len(self._tiles), tile)

    def insert(self, index, tile) -> Tile:
        """Insert `tile` at `index` (clipped like list.insert), building
        its widgets; the tile must not be mounted anywhere."""
        self._check_new(tile)
        index = max(0, min(int(index), len(self._tiles)))
        frame = self._mount(tile)
        # sizer slot 0 is the top stretch spacer: tiles live at index + 1
        self._box.Insert(
            index + 1, frame, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, self._gap
        )
        self._tiles.insert(index, tile)
        self._relayout()
        return tile

    def remove(self, tile) -> Tile:
        """Take `tile` out of the stack (its frame is destroyed and its
        `close()` hook runs); the tile object survives and can be mounted
        again elsewhere."""
        index = self._tiles.index(tile)  # ValueError when absent: as intended
        self._box.Detach(tile.holder)
        tile.holder.Destroy()
        del self._tiles[index]
        tile.close()
        tile.sidebar = tile.holder = tile.window = None
        self._relayout()
        return tile

    def replace(self, old, new) -> Tile:
        """Swap `new` into `old`'s slot -- the swappable-tiles primitive:
        one panel out, the next in, position and neighbors unchanged."""
        index = self._tiles.index(old)
        self.remove(old)
        return self.insert(index, new)

    def move(self, tile, index) -> Tile:
        """Reorder: `tile` keeps its widgets and frame and moves to
        `index` in the stack that remains without it (list.insert
        semantics)."""
        current = self._tiles.index(tile)
        self._box.Detach(tile.holder)
        del self._tiles[current]
        index = max(0, min(int(index), len(self._tiles)))
        self._box.Insert(
            index + 1, tile.holder, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP,
            self._gap,
        )
        self._tiles.insert(index, tile)
        self._relayout()
        return tile

    def clear(self):
        """Remove every tile."""
        for tile in list(self._tiles):
            self.remove(tile)

    # ------------------------------------------------------------ internals
    def _check_new(self, tile):
        if not isinstance(tile, Tile):
            raise TypeError(f"sidebar tiles must be Tile instances, got {tile!r}")
        if tile.sidebar is not None:
            raise ValueError(
                f"{tile!r} is already mounted in a sidebar; remove it there first"
            )

    def _mount(self, tile):
        """Build the tile's chrome -- the rounded frame with its bold
        heading -- then its content: `build` may read `self.sidebar.units`
        (set first), and `Tile.rows`, when not None, fixes the content's
        height in text rows."""
        frame = TileFrame(self, self.units)
        head = wx.StaticText(frame, label=tile.title)
        head.SetFont(self.units.bold)
        head.SetMinSize((1, -1))  # a long title clips, never widens, the column
        box = wx.BoxSizer(wx.VERTICAL)
        box.Add(head, 0, wx.EXPAND | wx.BOTTOM, self.units.rh(0.2))
        tile.sidebar = self  # first: build() sizes itself with the units
        tile.window = tile.build(frame)
        if tile.rows is not None:  # "a 4-row tile": four text lines tall
            tile.window.SetMinSize((-1, self.units.rh(tile.rows)))
        box.Add(tile.window, 0, wx.EXPAND)
        inner = wx.BoxSizer(wx.VERTICAL)  # the frame's inner padding
        inner.Add(box, 0, wx.EXPAND | wx.ALL, self._pad)
        frame.SetSizer(inner)
        tile.holder = frame
        return frame

    def _relayout(self):
        """Lay the column out at EXACTLY the client width and let the
        scrollable extent grow only downward.  Wrapping runs first (it
        changes heights, and the height is what the virtual size must
        hold); the virtual WIDTH is pinned to the client width -- a
        sizer never lays out below its items' minimum widths, so letting
        FitInside derive the virtual size from that minimum is exactly
        how tiles end up wider than the column and clipped at the right
        edge.  Widgets that can shrink (their min width is 1) then do,
        and nothing overhangs."""
        width = max(self.GetClientSize().width, 1)
        for tile in self._tiles:  # wrap first: it changes the heights
            tile.resized(self.content_width)
        need = self._box.CalcMin().y  # ... so measure the height after
        self.SetVirtualSize((width, max(need, self.GetClientSize().height)))
        self.Layout()
        self.Refresh()

    def _on_size(self, event):
        event.Skip()
        self._relayout()  # re-wrap and re-pin: the width is never ours to keep
