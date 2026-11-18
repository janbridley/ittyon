"""2D overlays: matplotlib cards, legends and captions over the render.

`Overlay` is the gui's panel object: a bounding box as a FRACTION of the
render window, origin bottom-left, y up (x + w and y + h may not pass
1.0), and a callable that rasterizes the panel's content at a pixel size
-- `(w_px, h_px) -> (H, W, 4) uint8 RGBA`, ordinary image order (row 0
the top), straight alpha.  The panel FILLS its box (stretched -- the
caller owns the aspect), composites src-over AFTER every 3D pass, and
rides both draw paths: the live window and `Scene.render`'s PNGs agree
panel for panel.

Renders are lazy and cached: a panel rasterizes when its pixel size
changes or `mark_stale()` ran (a `follow_frames` panel goes stale at
every trajectory frame the window loads -- `frame_changed` also hands it
the loaded `GSDFrame`, so a caption can read it), and the last few sizes
stay cached so a PNG render at one resolution does not evict the
window's own buffer.  `record(w, h)` turns all of that into the
`ittyon.Overlay` record the engine draws.

`matplotlib_overlay` is the content helper: `make_fig(fig)` draws onto a
Figure already sized at the panel's pixel size, and Agg rasterizes it
(matplotlib is an optional dependency).  `OverlayTile` is the sidebar's
manager: a row per overlay -- show/hide, and the box's W/H as
percentages.
"""

import re
import time

import numpy as np

from ittyon import Overlay as OverlayRecord  # the engine's record

from .tiles import Tile

# a modest card in the window's top-right corner (x, y, w, h fractions)
DEFAULT_BOX = (0.72, 0.76, 0.26, 0.22)
# percentage text: 1-3 integer digits, optional decimals, optional sign
# of nothing (no negatives -- a size), an optional % mark
_PERCENT = re.compile(r"^\s*(\d{1,3}(?:\.\d+)?)\s*%?\s*$")


def parse_percent(text) -> float:
    """`'28.5 %'` -> 28.5: percentage numeric text, one to three integer
    digits with optional decimals and an optional % mark, capped at 100
    (a plain number passes through, clamped into [0, 100]).  Raises
    ValueError for anything else (empty, signed, more digits, not a
    number)."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        if not np.isfinite(text):
            raise ValueError(f"a percentage is a finite number, got {text!r}")
        return min(max(float(text), 0.0), 100.0)
    m = _PERCENT.match(str(text))
    if m is None:
        raise ValueError(
            f"a percentage is digits with optional decimals, got {text!r}"
        )
    return min(float(m.group(1)), 100.0)


def format_percent(value) -> str:
    """28.5 -> `'28.5%'`: the text the fields show."""
    return f"{min(max(float(value), 0.0), 100.0):g}%"


def overlay_records(overlays, width, height):
    """The overlays' engine records at one target size (the list `draw`
    takes, or None when no visible panel remains): the one helper the
    window's draw and the render tile's PNG share, so both agree."""
    records = [
        record
        for record in (o.record(width, height) for o in overlays)
        if record is not None
    ]
    return records or None


def _check_box(box):
    """`box` normalized: (x, y, w, h) fractions in [0, 1] with x + w and
    y + h clipped back inside the window (the panel never runs off it)."""
    try:
        x, y, w, h = (float(v) for v in box)
    except (TypeError, ValueError):
        raise TypeError(f"a box is (x, y, w, h) fractions, got {box!r}") from None
    if not all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in (x, y, w, h)):
        raise ValueError(f"box fractions lie in [0, 1], got {box!r}")
    if w <= 0.0 or h <= 0.0:
        raise ValueError(f"a box needs a positive size, got {box!r}")
    return (x, y, min(w, 1.0 - x), min(h, 1.0 - y))


class Overlay:
    """One 2D panel over the 3D render: `render(w_px, h_px)` rasterizes
    its content at the box's pixel size, `box` places and sizes it as a
    fraction of the render window (origin bottom-left, y up, clipped
    inside), `visible` turns it off without losing its buffers,
    `follow_frames` re-rasterizes it at every trajectory frame the window
    loads, and `follow_view` re-rasterizes it whenever the VIEW moves --
    an orbit, a zoom, a 4D turn, one re-render per draw whose view
    changed, rasterized BEFORE the 3D refresh runs so the panel never
    trails the render (a panel that rasterizes slowly caps the drag
    rate: keep follow_view off for heavy panels).  The window hands the
    current state over for `render` to read: the loaded `GSDFrame` as
    `.frame` (follow_frames), the camera as `.view` -- a `(view matrix,
    vfov)` pair -- and, on a 4D window, the current rotation as
    `.rotation` (follow_view; None on a plain 3D window and until a
    window reports, so panels fall back to their own opening state).

    The rasterization is lazy (nothing draws until `record`) and cached
    per pixel size; `mark_stale()` drops the caches.  `resize` takes the
    box's size in PERCENT (the tile's two fields), keeping the box's
    corner.  `name` is the tile's row label."""

    def __init__(self, render, box=DEFAULT_BOX, *, visible=True,
                 follow_frames=False, follow_view=False, name=None):
        self.render = render
        self.box = _check_box(box)
        self.visible = bool(visible)
        self.follow_frames = bool(follow_frames)
        self.follow_view = bool(follow_view)
        self.name = "overlay" if name is None else str(name)
        self.frame = None  # the loaded GSDFrame (follow_frames panels)
        self.view = None  # the (view, vfov) rasterized against (follow_view)
        self.rotation = None  # the 4D rotation, None off a 4D window
        self.version = 0  # the engine's upload key: bumped per rasterization
        self._cache = {}  # (w, h) -> (version, pixels), the last few sizes
        self._rendered_at = 0.0  # perf_counter of the last rasterization

    # ------------------------------------------------------------- the box
    def pixel_box(self, width, height):
        """The box as a pixel rect (x, y, w, h) at one target size: the
        origin stays the bottom-left corner, y up, each edge rounded and
        the size held to at least a pixel."""
        x = round(self.box[0] * width)
        y = round(self.box[1] * height)
        w = max(1, round(self.box[2] * width))
        h = max(1, round(self.box[3] * height))
        return x, y, w, h

    def resize(self, w=None, h=None) -> None:
        """The box's size in PERCENT (0 < pct <= 100), one axis or both:
        the corner stays where it was, the new size clips back inside the
        window, and the panel re-rasterizes at its next draw."""
        x, y, ow, oh = self.box
        nw = ow if w is None else parse_percent(w) / 100.0
        nh = oh if h is None else parse_percent(h) / 100.0
        self.box = _check_box((x, y, nw, nh))

    # ------------------------------------------------------- the rasterizer
    def mark_stale(self) -> None:
        """The content changed: every cached rasterization goes, and the
        next draw rasterizes again (what `follow_frames` panels do at
        every load)."""
        self._cache.clear()

    def frame_changed(self, frame, throttle: float = 0.0) -> None:
        """A trajectory frame loaded (`follow_frames`): the panel reads
        it as `.frame` and re-rasterizes at the next draw -- unless it
        rasterized within `throttle` seconds, the rapid-scrub setting
        (a fast burst of frame previews does not pay for a card per
        event; the load that ends the burst passes no throttle and
        always lands the final state)."""
        self.frame = frame
        now = time.perf_counter()
        if throttle and self._rendered_at and now - self._rendered_at < throttle:
            return
        self.mark_stale()

    def record(self, width, height):
        """The `ittyon.Overlay` the engine draws at one target size: the
        pixel rect plus the rasterized buffer, re-rendered when its size
        changed or the panel went stale.  None while hidden (the panel
        composites nothing then)."""
        if not self.visible:
            return None
        x, y, w, h = self.pixel_box(width, height)
        entry = self._cache.get((w, h))
        if entry is None:  # a size not held (or the panel went stale)
            pixels = np.asarray(self.render(w, h))
            if pixels.ndim != 3 or pixels.shape[:2] != (h, w):
                raise ValueError(
                    f"the {self.name!r} overlay's render({w}, {h}) must be "
                    f"an (H, W, 4) buffer of that size, got {pixels.shape}"
                )
            self.version += 1  # the engine's upload key for these bytes
            self._rendered_at = time.perf_counter()
            entry = (self.version, pixels)
            self._cache[(w, h)] = entry
            if len(self._cache) > 4:  # the oldest size gives way
                self._cache.pop(next(iter(self._cache)))
        version, pixels = entry
        return OverlayRecord(pixels, x, y, w, h, version=version)


def matplotlib_overlay(make_fig, box=DEFAULT_BOX, *, dpi=200, **kwargs) -> Overlay:
    """An Overlay whose content is a MATPLOTLIB figure: `make_fig(fig, ov)`
    draws onto a Figure already sized at the panel's pixel size (its
    `figsize` in inches is the pixel size over `dpi`), and Agg rasterizes
    it into the record's buffer -- text, ticks, legends stay sharp at any
    window size, and a re-render is a fresh rasterization at the new
    size.  `ov` is the overlay itself, so a `follow_frames` panel reads
    `ov.frame` (the loaded trajectory frame).  Set `fig.patch.set_alpha(0)`
    for a transparent card, draw the
    content into `fig.add_axes((0, 0, 1, 1))` to fill the panel edge to
    edge.  matplotlib is an optional dependency of the gui (`uv add
    matplotlib` / `pip install matplotlib`)."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as e:  # fail at construction, not at the first draw
        raise ImportError(
            "the matplotlib overlay needs matplotlib "
            "(uv add matplotlib / pip install matplotlib)"
        ) from e
    holder = []  # the overlay, handed to make_fig as its second argument

    def render(w, h):
        fig = Figure(figsize=(w / dpi, h / dpi), dpi=dpi)
        FigureCanvasAgg(fig)
        make_fig(fig, holder[0])
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())

    kwargs.setdefault("name", "matplotlib")
    ov = Overlay(render, box=box, **kwargs)
    holder.append(ov)
    return ov


class OverlayTile(Tile):
    """The overlay manager: one row per mounted overlay -- a show/hide
    checkbox and the box's WIDTH and HEIGHT as percentage text entries
    (`28`, `28.5%` both parse; decimals optional, capped at 100, an
    unparseable box snaps back) -- over a one-line note when the window
    carries no overlay.  `viewer` is read live (the rows rebuild when its
    overlay list changes); `on_change` runs after every edit, so the
    mounting window can wake its draw loop: an edit only re-sizes the
    panel, which re-rasterizes at the next draw."""

    def __init__(self, viewer, on_change=None, title="Overlays"):
        super().__init__(title)
        self._viewer = viewer
        self._on_change = on_change
        self._built = ()  # the tuple of overlays the rows were built for
        self._rows = ()  # (overlay, row sizer, check, w box, h box) per row
        self._note = self._box = self._sizer = None

    # --------------------------------------------------------------- build
    def build(self, parent):
        import wx

        self._box = wx.Panel(parent)
        self._sizer = wx.BoxSizer(wx.VERTICAL)
        self._box.SetSizer(self._sizer)
        self._note = wx.StaticText(self._box, label="no overlays")
        self._sizer.Add(self._note, 0, wx.EXPAND)
        self.window = self._box
        self._rebuild()
        return self._box

    def close(self):
        self._note = self._box = self._sizer = None
        self._rows = ()

    def resized(self, width):  # the percentage boxes are fixed-width
        pass

    def sync(self):
        """The viewer's overlay list after any change: rebuild the rows
        when it changed, else refresh the widgets from the panels."""
        if self._box is None or self._viewer is None:
            return
        if tuple(self._viewer.overlays) != self._built:
            self._rebuild()
            return
        for ov, _row, check, w, h in self._rows:
            check.SetValue(ov.visible)
            if not w.HasFocus():
                w.ChangeValue(format_percent(ov.box[2] * 100.0))
            if not h.HasFocus():
                h.ChangeValue(format_percent(ov.box[3] * 100.0))

    # ------------------------------------------------------------ internals
    def _rebuild(self):
        """(Re)build one row per overlay under the tile's box."""
        import wx

        for _, sizer, check, w, h in self._rows:
            self._sizer.Detach(sizer)
            for widget in (check, w, h):
                widget.Destroy()
        self._rows = ()
        overlays = () if self._viewer is None else tuple(self._viewer.overlays)
        self._built = overlays
        self._note.Show(not overlays)
        u = self.sidebar.units
        rows = []
        for ov in overlays:
            row = wx.BoxSizer(wx.HORIZONTAL)
            check = wx.CheckBox(self._box, label=ov.name)
            check.SetValue(ov.visible)
            check.SetToolTip("show or hide this overlay")
            check.Bind(wx.EVT_CHECKBOX, lambda _e, o=ov: self._show(o))
            row.Add(check, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, u.cw(0.5))
            row.AddStretchSpacer(1)
            w = self._entry(ov, "width", 0)
            row.Add(w, 0, wx.ALIGN_CENTER_VERTICAL)
            h = self._entry(ov, "height", 1)
            row.Add(h, 0, wx.ALIGN_CENTER_VERTICAL)
            self._sizer.Add(row, 0, wx.EXPAND | wx.TOP, u.rh(0.2))
            rows.append((ov, row, check, w, h))
        self._rows = tuple(rows)
        self._box.Layout()

    def _entry(self, ov, what, index):
        """One percentage box (width or height) for one overlay."""
        import wx

        u = self.sidebar.units
        entry = wx.TextCtrl(
            self._box, value=format_percent(ov.box[2 + index] * 100.0),
            size=(u.cw(6), -1), style=wx.TE_PROCESS_ENTER | wx.TE_RIGHT,
        )
        entry.SetMinSize((1, -1))  # shrink with the column, never push it
        entry.SetToolTip(f"the box's {what} as a percentage of the window")
        entry.Bind(wx.EVT_TEXT_ENTER, lambda _e, o=ov: self._resize(o))
        entry.Bind(wx.EVT_KILL_FOCUS, lambda _e, o=ov: self._resize(o))
        return entry

    # --------------------------------------------------------------- act
    def _show(self, ov):
        """The checkbox: the panel composites or not, from the next draw."""
        ov.visible = not ov.visible
        self.sync()
        self._changed()

    def _resize(self, ov):
        """Both percentage boxes at once: parse, apply (capped, the
        corner held), write back where the seek landed and wake the draw
        loop; an unparseable box snaps back to the panel's own value."""
        _, _, _check, wbox, hbox = self._row_of(ov)
        try:
            w, ok_w = parse_percent(wbox.GetValue()), True
        except ValueError:
            ok_w = False
        try:
            h, ok_h = parse_percent(hbox.GetValue()), True
        except ValueError:
            ok_h = False
        if ok_w or ok_h:  # one good box still applies
            ov.resize(w if ok_w else None, h if ok_h else None)
        self.sync()
        if ok_w or ok_h:
            self._changed()

    def _row_of(self, ov):
        for row in self._rows:
            if row[0] is ov:
                return row
        raise KeyError(f"{ov!r} is no row of this tile")

    def _changed(self):
        if self._on_change is not None:
            self._on_change()
