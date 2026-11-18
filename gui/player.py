"""The trajectory player: a transport bar whose clock is the draw loop.

`Player` is the pure half: the frame counter, the playing flag, a target
fps -- and the GATE.  `due_target` is the only method that moves the
counter, and it is called at the START of a draw (gui.Viewer's `tick`)
and nowhere else.  A canvas never runs two draws at once, so an advance
can never happen while a frame is still loading or rasterizing: a frame
that takes 0.1 s to draw HOLDS the counter for those 0.1 s, the next
draw advances, and playback runs as fast as drawing allows but never
faster than `fps`.  No free-running timer exists, so no frame is ever
read, built or queued that the screen has not yet shown.

`FrameBar` is the wx half: the OS-native transport under the render
canvas (glyph buttons for step back / play-pause / step forward -- drawn
icons, see _GLYPHS -- a scrub slider, the frame-number entry that jumps
on Enter, the fps cap).  It reads and writes the Player and reports
every user command through one callback -- it knows no scene, no window
and no trajectory, so any window can mount it.
"""

import time

import wx

DEFAULT_FPS = 24.0  # the playback cap: one frame per 1/fps seconds or slower

# The transport glyphs, as geometry on the unit square: "play" a filled
# triangle, "pause" two filled bars, "prev"/"next" an open chevron
# ("stroke", not "fill").  DRAWN rather than looked up: stock wx ships no
# media art (no wxART_MEDIA_* on any port, and ArtProvider's stock ids are
# file dialogs and arrows that differ per platform), while a drawn glyph
# follows the theme (SYS_COLOUR_BTNTEXT: light AND dark) and stays sharp at
# any display scale -- it is rasterized at 1x/2x/3x into one BitmapBundle.
# The chevron is inset toward the button's center line, so the pair reads
# as one shape at any size.
_GLYPHS = {
    "play": (("fill", ((0.36, 0.25), (0.36, 0.75), (0.74, 0.50))),),
    "pause": (
        ("fill", ((0.30, 0.25), (0.44, 0.25), (0.44, 0.75), (0.30, 0.75))),
        ("fill", ((0.56, 0.25), (0.70, 0.25), (0.70, 0.75), (0.56, 0.75))),
    ),
    "prev": (("stroke", ((0.63, 0.22), (0.37, 0.50), (0.63, 0.78))),),
    "next": (("stroke", ((0.37, 0.22), (0.63, 0.50), (0.37, 0.78))),),
}


def _blank_image(px):
    """A fully transparent px x px image: the canvas a glyph draws on."""
    img = wx.Image(px, px)
    img.InitAlpha()
    # SetAlpha takes the whole channel as a buffer (the int overload is
    # per-pixel SetAlpha(x, y, value)) -- InitAlpha alone leaves it OPAQUE
    img.SetAlpha(b"\x00" * (px * px))
    return img


def _glyph_path(gc, unit, px, closed):
    """The unit-square geometry `unit` as a graphics path scaled to `px`,
    closed for a fill, open for a stroke (the chevrons)."""
    path = gc.CreatePath()
    path.MoveToPoint(unit[0][0] * px, unit[0][1] * px)
    for x, y in unit[1:]:
        path.AddLineToPoint(x * px, y * px)
    if closed:
        path.CloseSubpath()
    return path


def _glyph_image(kind, px, colour):
    """One glyph as ink on a transparent px x px canvas, drawn at `px`
    resolution (callers rasterize the SAME geometry at every scale)."""
    img = _blank_image(px)
    gc = wx.GraphicsContext.Create(img)
    gc.SetBrush(gc.CreateBrush(wx.Brush(colour)))
    gc.SetPen(
        gc.CreatePen(
            wx.GraphicsPenInfo(colour)
            .Width(max(1.5, 0.13 * px))
            .Cap(wx.CAP_ROUND)
            .Join(wx.JOIN_ROUND)
        )
    )
    for mode, unit in _GLYPHS[kind]:
        path = _glyph_path(gc, unit, px, mode == "fill")
        if mode == "fill":
            gc.FillPath(path)
        else:
            gc.StrokePath(path)  # the chevron stays open
    gc.Flush()
    del gc  # the context renders into the image as it goes away
    return img


def _glyph_bundle(kind, size, colour):
    """One glyph as a BitmapBundle at 1x, 2x and 3x: a logical
    `size`-pixel icon that wx re-rasters at the display's scale, so the
    triangle and the bars are crisp on a Retina panel.  Raises when the
    rasterization leaves the canvas blank (a wx whose renderer cannot
    draw into an image -- the bar then falls back to text buttons)."""
    images = [_glyph_image(kind, size * scale, colour) for scale in (1, 2, 3)]
    if not any(images[0].GetAlpha()):  # no ink: not an icon, a blank square
        raise RuntimeError(f"the {kind!r} glyph rasterized to nothing")
    bitmaps = []
    for scale, img in zip((1, 2, 3), images):
        bmp = wx.Bitmap(img)
        bmp.SetScaleFactor(scale)
        bitmaps.append(bmp)
    return wx.BitmapBundle.FromBitmaps(bitmaps)


class Player:
    """Playback state for one trajectory: `frame` (the loaded index),
    `n_frames`, `playing`, `fps` (the cap in frames per second) and
    `loop` (playing wraps at the last frame instead of stopping).

    The counter moves ONLY inside a draw, through `due_target` -- see the
    module docstring for why that is the whole safety argument.  The
    commands (`toggle`, `step`, `seek`) queue a PENDING target that the
    next draw consumes, so even a button click never swaps a scene
    between draws.  `reset` is the load receipt: whoever loads a frame
    (a file open, a played step, a seek) calls it, which is what keeps
    the counter true to what is on screen.  The clock is the ADVANCE's
    own timestamp (`due_target` stamps it), so the interval is measured
    from the moment a frame became the target: one frame per
    max(1/fps, one draw), never faster than the screen.  `clock` is
    injectable so the tests can step time; `target` is what the
    transport bar should show (the pending command while one waits for
    its draw, else the frame).
    """

    def __init__(self, n_frames=1, *, frame=0, fps=DEFAULT_FPS, loop=True,
                 clock=time.perf_counter):
        self.clock = clock
        self.loop = bool(loop)
        self.playing = False
        self._frame = 0
        self._due = 0.0  # long past: a player that starts plays at once
        self.fps = fps  # the setter validates
        self.reset(n_frames, frame)

    # --------------------------------------------------------------- state
    @property
    def n_frames(self) -> int:
        """Frames in the trajectory (>= 1; a one-frame file cannot play)."""
        return self._n

    @property
    def frame(self) -> int:
        """The index of the frame the counter stands at (0-based)."""
        return self._frame

    @property
    def target(self) -> int:
        """The index the transport bar should show: the pending command
        while one waits for its draw, else the current frame."""
        return self._pending if self._pending is not None else self._frame

    @property
    def interval(self) -> float:
        """Seconds one frame stays on screen at the fps cap (a slower
        draw stretches it; nothing can shorten it below one draw)."""
        return 1.0 / self._fps

    @property
    def fps(self) -> float:
        """The playback cap, frames per second (finite and > 0)."""
        return self._fps

    @fps.setter
    def fps(self, value):
        value = float(value)
        if not value > 0.0 or value == float("inf"):
            raise ValueError(f"fps must be a finite > 0 number, got {value!r}")
        self._fps = value

    def _clip(self, frame) -> int:
        return max(0, min(int(frame), self._n - 1))

    def reset(self, n_frames, frame) -> None:
        """A frame was LOADED: the counter snaps to it, any pending command
        is dropped.  `playing` survives -- but not a one-frame
        trajectory, where there is nothing to play.  The clock is not
        touched: the interval runs from the last ADVANCE, so a load
        (a file open, a scrub) never buys or spends screen time."""
        self._n = max(1, int(n_frames))
        self._frame = self._clip(frame)
        self._pending = None
        self.playing = self.playing and self._n > 1

    # ----------------------------------------------------------- commands
    def toggle(self) -> bool:
        """Flip play/pause; returns the new `playing` (False, unchanged,
        for a one-frame trajectory)."""
        if self._n > 1:
            self.playing = not self.playing
        return self.playing

    def pause(self) -> None:
        """Stop playing (an error path's clean exit; the counter stays)."""
        self.playing = False

    def step(self, delta=1) -> None:
        """Queue a step of `delta` frames (clipped at the ends; a step
        never wraps) for the next draw.  Steps accumulate onto the pending
        target, so rapid clicks before a draw still step once each."""
        self._pending = self._clip(self.target + int(delta))

    def seek(self, frame) -> None:
        """Queue an absolute jump (clipped) for the next draw -- the
        scrub slider."""
        self._pending = self._clip(frame)

    # --------------------------------------------------------------- gate
    def due_target(self, now=None):
        """The frame index the CURRENT draw should load, or None to keep
        the one on screen.  THE GATE: call this once at the start of a
        draw and nowhere else.

        A pending command always wins and is consumed.  Otherwise, while
        playing, the counter advances when `interval` has passed since
        the last advance -- wrapping at the last frame while `loop`, else
        stopping there.  The return is the TARGET: the caller loads it
        and reports back through `reset`, which is what moves `frame`.
        """
        now = self.clock() if now is None else now
        if self._pending is not None:
            target, self._pending = self._pending, None
        elif not self.playing or now < self._due:
            return None
        else:
            target = self._frame + 1
            if target >= self._n:  # the end: wrap, or stop playing
                if not self.loop:
                    self.playing = False
                    return None
                target = 0
        self._due = now + self.interval
        return target


class FrameBar(wx.Panel):
    """The transport bar: icon buttons (drawn glyphs: a chevron per step,
    the play triangle and the pause bars), a scrub slider, the
    frame-number entry (`7` of `240`; Enter or leaving the box jumps) and
    the fps cap -- all OS-native wx widgets in one row, mounted under the
    render canvas.

    `player` is the state the bar reads (every widget is a view of it);
    `on_change` (no arguments) runs after every user command, so the
    mounting window can wake its draw loop: a command only QUEUES a
    frame, and the frame loads at the start of the next draw.  `sync`
    pushes the player back onto the widgets -- call it after every load
    or state change; it fires no events, and it leaves the frame entry
    alone while the user is editing it.  Space and the arrow keys are the
    bar's keyboard face, handled by the mounting window (they must work
    from anywhere in it, not only while the bar has focus).
    """

    ICON_FRAC = 0.9  # the glyph box, as a fraction of one text row
    BUTTON_CHARS = 3  # the glyph buttons' width, in characters (digits)

    # Every event a slider can report, bound to the one scrub handler.
    # EVT_SLIDER alone is not portable: wxOSX's slider NEVER generates it
    # (src/osx/cocoa/slider.mm reports only wxEVT_SCROLL_THUMBTRACK, one
    # per action message -- click, drag, keyboard alike), EVT_SCROLL_CHANGED
    # is MSW-only, and the LINE/PAGE family is GTK's.  Binding them all
    # makes every port report; the duplicates are harmless (a repeated
    # seek of the same position loads nothing -- the draw gate dedupes).
    SLIDER_EVENTS = (
        "EVT_SLIDER",
        "EVT_SCROLL_CHANGED",
        "EVT_SCROLL_THUMBTRACK",
        "EVT_SCROLL_THUMBRELEASE",
        "EVT_SCROLL_PAGEUP",
        "EVT_SCROLL_PAGEDOWN",
        "EVT_SCROLL_LINEUP",
        "EVT_SCROLL_LINEDOWN",
        "EVT_SCROLL_TOP",
        "EVT_SCROLL_BOTTOM",
    )

    def __init__(self, parent, player, on_change=None, *, fps_max=120):
        super().__init__(parent, style=wx.BORDER_NONE)
        self.player = player
        self._on_change = on_change
        # the glyphs at the button-text colour, one bundle per kind: the
        # same geometry rasterized at every scale (see _GLYPHS).  A wx
        # whose renderer cannot draw into an image gets TEXT buttons --
        # a degraded look, not a dead window
        row_h = self.GetTextExtent("Mg")[1]  # one text row, in pixels
        icon = max(10, round(row_h * self.ICON_FRAC))
        colour = wx.SystemSettings.GetColour(wx.SYS_COLOUR_BTNTEXT)
        self._icons = self._rasterize(icon, colour)
        # the glyph boxes' width: BUTTON_CHARS digits of this font -- the
        # same ruler the frame entry's seven digits use
        self._button_px = self.GetTextExtent("0" * self.BUTTON_CHARS)[0]
        self._shown_playing = None  # the icon the play button carries
        gap = 6
        row = wx.BoxSizer(wx.HORIZONTAL)
        self._prev = self._icon_button(
            "prev", "One frame back", "<", "one frame back (Left)",
            lambda _e: self._step(-1))
        row.Add(self._prev, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, gap)
        self._play = self._icon_button(
            "play", "Play", "Play", "play / pause (Space)",
            lambda _e: self._toggle())
        row.Add(self._play, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, gap)
        self._next = self._icon_button(
            "next", "One frame forward", ">", "one frame forward (Right)",
            lambda _e: self._step(1))
        row.Add(self._next, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 2 * gap)
        self._slider = wx.Slider(self, minValue=0, maxValue=1,
                                 style=wx.SL_HORIZONTAL)
        self._slider.SetMinSize((1, -1))  # shrink with the row, never push it
        self._slider.SetToolTip("drag to scrub through the trajectory")
        for name in self.SLIDER_EVENTS:  # every port reports, see above
            self._slider.Bind(getattr(wx, name), self._on_slider)
        row.Add(self._slider, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 2 * gap)
        # the frame number as an ENTRY: 1-based, like the tooltip always
        # read.  FIXED at seven digits: a proportion-0 sizer item gets its
        # effective MINIMUM -- the max of any explicit min and the control's
        # BEST size -- and a single-line wxOSX TextCtrl reports an
        # unconstrained best width, so the sidebar's (1, -1) shrink idiom
        # (safe on stretch items and on EXPAND rows) would leave a 1 px box
        # here.  A real min is the width we want; the slider, the row's one
        # stretch item, yields when space runs short instead
        width = self.GetTextExtent("0" * 7)[0] + 14
        self._entry = wx.TextCtrl(self, value="1", size=(width, -1),
                                  style=wx.TE_PROCESS_ENTER | wx.TE_RIGHT)
        self._entry.SetMinSize((width, -1))  # fixed: the slider yields, not this
        self._entry.SetToolTip(
            "the frame number, 1-based; Enter (or leaving the box) jumps "
            "to it"
        )
        self._entry.Bind(wx.EVT_TEXT_ENTER, lambda _e: self._commit())
        self._entry.Bind(wx.EVT_KILL_FOCUS, lambda _e: self._commit())
        self._entry.Bind(wx.EVT_SET_FOCUS, self._focus)
        row.Add(self._entry, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 0)
        self._of = wx.StaticText(self, label="of 1")
        row.Add(self._of, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 2 * gap)
        self._fps = wx.SpinCtrl(self, min=1, max=int(fps_max),
                                initial=min(int(fps_max),
                                            max(1, round(player.fps))))
        self._fps.SetToolTip(
            "the playback cap, frames per second; a slow draw still gates "
            "every frame"
        )
        self._fps.Bind(wx.EVT_SPINCTRL, self._on_fps)
        row.Add(self._fps, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, gap)
        row.Add(wx.StaticText(self, label="fps"), 0, wx.ALIGN_CENTER_VERTICAL)
        self.SetSizer(row)
        self.sync()

    def close(self):
        """Release the widgets (the window is going away)."""
        self._of = self._entry = self._slider = self._fps = None
        self._prev = self._play = self._next = None

    def _icon_button(self, kind, label, fallback, tip, on_button):
        """One transport button in a BUTTON_CHARS-wide box: EXACTFIT drops
        the native push-button padding that would keep the box wide, the
        zero bitmap margins make it hug the glyph, and the explicit
        minimum then holds it at three characters with the glyph centered
        (a bitmap-only button centers its bitmap).  The label rides along
        hidden (`BU_NOTEXT`) for screen readers and stays in step with
        the icon, since `sync` swaps both.  `fallback` is the text shown
        instead when no glyphs could be rasterized (its own best width
        wins when it is wider, so no text is ever clipped)."""
        if self._icons:
            button = wx.Button(self, label=label,
                               style=wx.BU_NOTEXT | wx.BU_EXACTFIT)
            button.SetBitmap(self._icons[kind])
            button.SetBitmapMargins(0, 0)
        else:
            button = wx.Button(self, label=fallback,
                               style=wx.BU_EXACTFIT)
        button.SetMinSize((self._button_px, -1))  # 3 chars, all three alike
        button.SetToolTip(tip)
        button.Bind(wx.EVT_BUTTON, on_button)
        return button

    @staticmethod
    def _rasterize(size, colour):
        """The four glyph bundles, or {} when this wx cannot rasterize
        into an image (the bar then carries text buttons)."""
        try:
            return {kind: _glyph_bundle(kind, size, colour) for kind in _GLYPHS}
        except Exception:  # a blank glyph set is a look, not a failure
            return {}

    # ------------------------------------------------------------- the view
    def sync(self):
        """Push the player onto the widgets: the slider and the frame
        entry at `target`, the play button's glyph (and its hidden label)
        at `playing`.  Fires no events, never touches the entry while
        the user edits it, and leaves the slider ALONE unless something
        actually changed -- a native slider being dragged fights a
        programmatic SetMax or SetValue (the thumb snaps, tracking
        ends), and a scrub in flight must not hear about the frame it
        already left."""
        if self._slider is None:
            return
        p = self.player
        high = max(1, p.n_frames - 1)
        if self._slider.GetMax() != high:
            self._slider.SetMax(high)
        if self._slider.GetValue() != p.target:
            self._slider.SetValue(p.target)
        if not self._entry.HasFocus():  # a number being typed stays typed
            self._entry.ChangeValue(str(p.target + 1))
        if p.playing != self._shown_playing:  # swap the glyph, same size
            self._shown_playing = p.playing
            icon, label = ("pause", "Pause") if p.playing else ("play", "Play")
            if self._icons:
                self._play.SetBitmap(self._icons[icon])
                self._play.SetLabel(label)  # the hidden, accessible cue
            else:  # the text fallback: the label IS the button
                self._play.SetLabel(label)
                self.Layout()  # "Play" and "Pause" differ in width
        of = f"of {p.n_frames}"
        if of != self._of.GetLabel():
            self._of.SetLabel(of)
            self.Layout()  # the counter text changed its width: re-flow

    def error(self, message):
        """A refused frame change, said WHERE IT HAPPENED: the counter's
        place shows a short reason (clipped -- the full text is on the
        GSD tile) and the frame entry's tooltip carries it whole, until
        the next sync clears the line.  A jump the reader refuses (an
        empty frame -- a delta-encoding artifact some writers leave as
        frame 0) otherwise reads as the bar ignoring you."""
        if self._of is None:
            return
        self._of.SetLabel(str(message).split(": ", 1)[-1][:28] or "refused")
        self._entry.SetToolTip(str(message)[:240])
        self._of.SetToolTip(str(message)[:240])

    # ------------------------------------------------------------ the acts
    def _toggle(self):
        self.player.toggle()
        self.sync()
        self._changed()

    def _step(self, delta):
        self.player.step(delta)
        self.sync()
        self._changed()

    def _on_slider(self, _event):
        """Every slider event the port reports (see SLIDER_EVENTS): the
        position becomes the pending frame -- the draw-gated load
        coalesces a fast drag into the positions the draws keep up with
        (wxOSX reports one THUMBTRACK per action message, so a drag
        scrubs live)."""
        self.player.seek(self._slider.GetValue())
        self.sync()
        self._changed()

    def _commit(self):
        """The number in the frame entry becomes the frame: 1-based,
        clipped to the trajectory, jumped at Enter or when the box loses
        focus; an unparseable box snaps back to the player's number."""
        if self._entry is None or not self._entry:  # dying widgets say nothing
            return
        try:
            n = int(self._entry.GetValue().strip())
        except ValueError:  # empty, half-typed, not a number: no jump
            n = None
        if n is not None:
            self.player.seek(n - 1)
        # always show where the seek LANDED (a clipped jump included)
        self._entry.ChangeValue(str(self.player.target + 1))
        self.sync()
        if n is not None:
            self._changed()

    def _focus(self, event):
        """Select the whole number on entry, so typing replaces it."""
        event.Skip()
        if self._entry is not None:
            self._entry.SetSelection(-1, -1)

    def _on_fps(self, _event):
        self.player.fps = self._fps.GetValue()

    def _changed(self):
        if self._on_change is not None:
            self._on_change()
