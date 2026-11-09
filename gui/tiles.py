"""The sidebar's tiles: one object per swappable panel.

A `Tile` is the object-oriented unit the Sidebar (gui.sidebar) hosts:
`build(parent)` creates its wx widgets inside the parent window the
Sidebar hands it, `close()` is the removal hook, and `resized(width)` is
the reflow hook for content that wraps.  A tile may carry anything wx can
show -- controls, text, later plots or thumbnails -- and stays swappable
at runtime: the Sidebar adds, inserts, removes, replaces and reorders
whole tiles without touching the others.

Tiles know nothing about scenes or viewers: they take plain callables and
values at construction (a render function, an on-change callback, an
alpha list).  That is what makes them swappable -- the wiring to a live
window happens in whoever constructs them (gui.window.MainWindow wires
the standard set; build your own for custom tiles).
"""

from pathlib import Path

import wx

import ittyon


class Tile:
    """One swappable sidebar panel (abstract base).

    Subclasses override `build(parent) -> wx.Window`, creating their
    widgets under `parent` (the rounded TileFrame the Sidebar drew) and
    returning the outermost window.  At build time `self.sidebar` is
    already set, so `build` may size its widgets with
    `self.sidebar.units` (gui.sidebar.Units: character widths and text
    rows).  `rows`, when not None, asks the Sidebar to fix the content's
    HEIGHT at that many text rows -- a 4-row tile is four lines tall.
    `holder`/`sidebar`/`window` are the Sidebar's bookkeeping -- treat
    them as read-only.  A tile lives in at most one sidebar at a time;
    removing it there lets it be added elsewhere (its widgets are
    rebuilt, so keep tile state on `self`, not in the widgets)."""

    rows = None  # content height in text rows (None: the widgets' natural)

    def __init__(self, title=None):
        self.title = title or type(self).__name__  # the panel heading
        self.sidebar = None  # the Sidebar hosting this tile (or None)
        self.holder = None  # the rounded TileFrame the Sidebar drew
        self.window = None  # the content window build() returned

    def build(self, parent) -> wx.Window:
        """Create this tile's widgets under `parent` (a plain wx.Window
        the Sidebar owns) and return the outermost one.  Called when the
        tile joins a sidebar; must be callable again after close()."""
        raise NotImplementedError

    def close(self):
        """The hosting Sidebar is removing this tile: release timers,
        detach observers.  The widgets are destroyed by the Sidebar."""

    def resized(self, width):
        """The sidebar's content width changed (or the tile was just
        added): re-wrap content that wraps.  Widths are logical pixels."""

    @property
    def alive(self) -> bool:
        """True while this tile is mounted in a sidebar."""
        return self.window is not None


class TextTile(Tile):
    """A static-text tile: the plainest content a tile can carry.  The
    text wraps to the sidebar's width; `rows` (e.g. 4) fixes its height
    at that many text rows instead of the text's natural length."""

    def __init__(self, text, title="Notes", rows=None):
        super().__init__(title)
        self.text = text
        self.rows = rows

    def build(self, parent):
        self.window = wx.StaticText(parent, label=self.text)
        return self.window

    def resized(self, width):
        if self.window is not None:
            self.window.Wrap(max(int(width), 32))


class RenderTile(Tile):
    """Render-to-PNG controls: two text boxes for the resolution and one
    button that renders through the callable given at construction and
    saves the PNG where an OS save dialog says.

    `render(width, height) -> (H, W, 4) uint8` runs on the GUI thread when
    the button is clicked.  The tile does the rest: parses and validates
    the sizes, asks for a destination (wx.FileDialog, save mode, overwrite
    prompt; cancelling the dialog cancels the render), writes the file
    through `ittyon.write_png` (stdlib) and reports the outcome on a
    one-line status label inside the tile."""

    LO, HI = 1, 16384  # sane pixel-count bounds for both text boxes

    def __init__(self, render, size=(1280, 960), title="Render", filename="ittyon.png"):
        super().__init__(title)
        self._render = render
        self._size = (int(size[0]), int(size[1]))
        self._stem = Path(filename).stem or "ittyon"
        self._last_dir = None

    @staticmethod
    def parse_resolution(width_text, height_text, lo=LO, hi=HI):
        """('1280', ' 960 ') -> (1280, 960).  Raises ValueError with a
        message fit for the status line when either field is not a whole
        pixel count in bounds (also accepts ints, for programmatic use)."""
        try:
            w, h = int(str(width_text).strip()), int(str(height_text).strip())
        except (TypeError, ValueError):
            raise ValueError("width and height must be whole pixel counts") from None
        if not (lo <= w <= hi and lo <= h <= hi):
            raise ValueError(f"width and height must be {lo}..{hi} pixels")
        return w, h

    def build(self, parent):
        u = self.sidebar.units  # sizes in characters/rows (gui.sidebar)
        box = wx.Panel(parent)
        s = wx.BoxSizer(wx.VERTICAL)
        row = wx.BoxSizer(wx.HORIZONTAL)
        row.Add(
            wx.StaticText(box, label="Width"),
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            u.cw(0.5),
        )
        self._w = wx.TextCtrl(box, value=str(self._size[0]), size=(u.cw(6), -1))
        self._w.SetMinSize((1, -1))  # shrink with the column (never push it)
        row.Add(self._w, 1, wx.RIGHT, u.cw(1))
        row.Add(
            wx.StaticText(box, label="Height"),
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            u.cw(0.5),
        )
        self._h = wx.TextCtrl(box, value=str(self._size[1]), size=(u.cw(6), -1))
        self._h.SetMinSize((1, -1))  # shrink with the column (never push it)
        row.Add(self._h, 1)
        s.Add(row, 0, wx.EXPAND | wx.BOTTOM, u.rh(0.35))
        self._button = wx.Button(box, label="Render PNG...")
        self._button.Bind(wx.EVT_BUTTON, self._on_button)
        s.Add(self._button, 0, wx.EXPAND | wx.BOTTOM, u.rh(0.35))
        self._note = wx.StaticText(box, label="")
        s.Add(self._note, 0, wx.EXPAND)
        box.SetSizer(s)
        self.window = box
        return box

    def close(self):
        self._note = self._button = self._w = self._h = None

    def resized(self, width):
        if self._note is not None:
            self._note.Wrap(max(int(width), 32))

    # ------------------------------------------------------------------ act
    def _on_button(self, _event):
        try:
            w, h = self.parse_resolution(self._w.GetValue(), self._h.GetValue())
        except ValueError as e:
            self._note.SetLabel(str(e))
            return
        path = self._ask_path(w, h)
        if path is None:  # the user cancelled the save dialog
            self._note.SetLabel("cancelled")
            return
        self._note.SetLabel(f"rendering {w}x{h} ...")
        self._button.Disable()
        wx.YieldIfNeeded()  # paint the label before the blocking render
        try:
            ittyon.write_png(path, self._render(w, h))
        except Exception as e:  # the render callable's errors are content
            self._note.SetLabel(f"render failed: {e}")
        else:
            self._note.SetLabel(f"wrote {path} ({w}x{h})")
        finally:
            self._button.Enable()

    def _ask_path(self, w, h):
        """The OS save dialog: a full path, or None when cancelled."""
        dlg = wx.FileDialog(
            self.window,
            "Save render as",
            defaultDir=self._last_dir or str(Path.cwd()),
            defaultFile=f"{self._stem}_{w}x{h}.png",
            wildcard="PNG image (*.png)|*.png",
            style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT,
        )
        try:
            if dlg.ShowModal() != wx.ID_OK:
                return None
            path = dlg.GetPath()
        finally:
            dlg.Destroy()
        if not path.lower().endswith(".png"):  # some dialogs drop the suffix
            path += ".png"
        self._last_dir = str(Path(path).parent)
        return path


class OpacityTile(Tile):
    """One opacity slider per particle type: the per-type `alphas` array
    of `ittyon.build_soup`/`compute`, controlled by the user.

    `on_change(alphas, settled)` hears every change: settled=False while a
    slider is being dragged (update the display blend only), settled=True
    once the gesture ends -- the thumb release, or a short quiet period,
    so keyboard steps and platform quirks cannot leave the listener with
    stale physics.  `alphas` is a fresh list of floats, one per type."""

    STEPS = 1000  # slider resolution: alpha granularity 1/STEPS
    SETTLE = 0.25  # s of slider silence that counts as a released gesture

    def __init__(
        self, alphas, on_change=None, colors=None, labels=None, title="Opacity"
    ):
        super().__init__(title)
        self.alphas = [float(a) for a in alphas]
        self._on_change = on_change
        self._colors = list(colors) if colors is not None else None
        self._labels = list(labels) if labels is not None else None
        self._sliders = []
        self._values = []
        self._timer = None
        self._settled = list(self.alphas)  # the last alphas announced settled

    @staticmethod
    def to_slider(alpha) -> int:
        """alpha in [0, 1] -> the integer slider position."""
        return int(round(max(0.0, min(float(alpha), 1.0)) * OpacityTile.STEPS))

    @staticmethod
    def from_slider(value) -> float:
        """The slider position -> alpha in [0, 1] (granularity 1/STEPS)."""
        return max(0, min(int(value), OpacityTile.STEPS)) / OpacityTile.STEPS

    def build(self, parent):
        u = self.sidebar.units
        box = wx.Panel(parent)
        s = wx.BoxSizer(wx.VERTICAL)
        self._sliders, self._values = [], []
        for t, alpha in enumerate(self.alphas):
            s.Add(self._row(box, t, alpha), 0, wx.EXPAND | wx.BOTTOM, u.rh(0.35))
        box.SetSizer(s)
        self.window = box
        self._settled = list(self.alphas)
        return box

    def close(self):
        if self._timer is not None:
            self._timer.Stop()
        self._timer = None
        self._sliders, self._values = [], []

    def _row(self, box, t, alpha):
        """One type's slider row, one text row tall: [color swatch] label,
        the slider (it shrinks with the sidebar), the value."""
        u = self.sidebar.units
        row = wx.BoxSizer(wx.HORIZONTAL)
        if self._colors is not None:
            swatch = wx.Panel(box, size=(u.rh(0.7), u.rh(0.7)))
            r, g, b = (int(round(255 * c)) for c in self._colors[t][:3])
            swatch.SetBackgroundColour(wx.Colour(r, g, b))
            row.Add(swatch, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, u.cw(0.5))
        label = self._labels[t] if self._labels else f"Type {t}"
        row.Add(
            wx.StaticText(box, label=str(label)),
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            u.cw(0.5),
        )
        slider = wx.Slider(
            box,
            value=self.to_slider(alpha),
            minValue=0,
            maxValue=self.STEPS,
            style=wx.SL_HORIZONTAL,
        )
        slider.Bind(wx.EVT_SLIDER, self._on_slider)
        slider.Bind(wx.EVT_SCROLL_THUMBRELEASE, self._release)
        slider.SetMinSize((1, -1))  # the row's flexible member: it shrinks,
        row.Add(slider, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, u.cw(0.5))  # not wide
        value = wx.StaticText(box, label=f"{alpha:.2f}", size=(u.cw(4), -1))
        row.Add(value, 0, wx.ALIGN_CENTER_VERTICAL)
        self._sliders.append(slider)
        self._values.append(value)
        return row

    # ---------------------------------------------------------------- events
    def _on_slider(self, _event):
        """Any slider moved (a drag tick, a keyboard step): read them all,
        refresh the value labels and announce a transient change."""
        self.alphas = [self.from_slider(s.GetValue()) for s in self._sliders]
        for value, alpha in zip(self._values, self.alphas):
            value.SetLabel(f"{alpha:.2f}")
        self._announce(settled=False)
        self._arm_settle()  # a quiet period also counts as a release

    def _release(self, _event):
        """The thumb was released: settle the physics now."""
        if self._timer is not None:
            self._timer.Stop()
        self._announce(settled=True)

    def _arm_settle(self):
        if self.window is None:  # not mounted: no timer (tests drive the
            return  # handlers directly, and a release announces anyway)
        if self._timer is None:
            self._timer = wx.Timer(self.window)
            self.window.Bind(wx.EVT_TIMER, self._release, self._timer)
        self._timer.Start(int(self.SETTLE * 1000), wx.TIMER_ONE_SHOT)

    def _announce(self, settled):
        """Tell the listener, skipping the redundant settled echoes of a
        drag that settled where it started."""
        if self._on_change is None:
            return
        if settled and self.alphas == self._settled:
            return
        if settled:
            self._settled = list(self.alphas)
        self._on_change(list(self.alphas), settled)
