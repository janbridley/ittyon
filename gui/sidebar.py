"""The sidebar: a scrolling stack of swappable tiles beside the canvas.

The Sidebar (a wx.ScrolledWindow) is the only thing that creates and
destroys tile widgets.  Its methods rearrange the stack at runtime --
`add`, `insert`, `remove`, `replace`, `move`, `clear` -- and it re-flows
after every change; the tiles are pure content (gui.tiles.Tile).  Each
tile rides in its own titled box (a wx.StaticBox) with a fixed width, so
the column reads as a stack of independent panels while remaining one
window: no shared state to corrupt, any tile replaceable in place.
"""

import wx

from .tiles import Tile

PAD = 8  # px around each tile box


class Sidebar(wx.ScrolledWindow):
    """The tile host: one scrolling column of titled panels, fixed width,
    laid out by a vertical sizer with a stretch spacer holding the tiles
    to the top."""

    def __init__(self, parent, width=280):
        super().__init__(parent, style=wx.BORDER_SIMPLE)
        self._width = int(width)
        self._tiles = []
        self._box = wx.BoxSizer(wx.VERTICAL)
        self._box.AddStretchSpacer(1)  # tiles stay top-aligned
        self.SetSizer(self._box)
        self.SetScrollRate(PAD, PAD)
        self.SetMinSize((self._width, -1))
        self.Bind(wx.EVT_SIZE, self._on_size)

    # ----------------------------------------------------------------- read
    @property
    def tiles(self) -> tuple:
        """The mounted tiles, top to bottom."""
        return tuple(self._tiles)

    @property
    def content_width(self) -> int:
        """Logical pixels of content width a tile may use (for wrapping)."""
        return max(self.GetClientSize().width - 2 * PAD - 16, 64)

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
        holder = self._mount(tile)
        # sizer slot 0 is the top stretch spacer: tiles live at index + 1
        self._box.Insert(
            index + 1, holder, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, PAD
        )
        self._tiles.insert(index, tile)
        self._relayout()
        return tile

    def remove(self, tile) -> Tile:
        """Take `tile` out of the stack (its widgets are destroyed and its
        `close()` hook runs); the tile object survives and can be mounted
        again elsewhere."""
        index = self._tiles.index(tile)  # ValueError when absent: as intended
        self._box.Detach(tile.sizer)
        tile.holder.Destroy()
        del self._tiles[index]
        tile.close()
        tile.sidebar = tile.holder = tile.sizer = tile.window = None
        self._relayout()
        return tile

    def replace(self, old, new) -> Tile:
        """Swap `new` into `old`'s slot -- the swappable-tiles primitive:
        one panel out, the next in, position and neighbors unchanged."""
        index = self._tiles.index(old)
        self.remove(old)
        return self.insert(index, new)

    def move(self, tile, index) -> Tile:
        """Reorder: `tile` keeps its widgets and moves to `index` in the
        stack that remains without it (list.insert semantics)."""
        current = self._tiles.index(tile)
        self._box.Detach(tile.sizer)
        del self._tiles[current]
        index = max(0, min(int(index), len(self._tiles)))
        self._box.Insert(
            index + 1, tile.sizer, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, PAD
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
        """Build the tile's chrome -- a titled box -- and its content."""
        box = wx.StaticBox(self, label=tile.title)
        sizer = wx.StaticBoxSizer(box, wx.VERTICAL)
        tile.window = tile.build(box)
        sizer.Add(tile.window, 1, wx.EXPAND)
        tile.sidebar, tile.holder, tile.sizer = self, box, sizer
        return sizer

    def _relayout(self):
        self._box.Layout()
        self.FitInside()  # the sizer's size becomes the scrollable extent
        for tile in self._tiles:
            tile.resized(self.content_width)
        self.Refresh()

    def _on_size(self, event):
        event.Skip()
        for tile in self._tiles:
            tile.resized(self.content_width)
