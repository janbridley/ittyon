"""Selection and modification: the expression cell, the edits it drives.

Three pieces, one workflow:

* `SceneEdits` -- the pure per-body edit state (one scale and one opacity
  per particle) driven by LIVE ops: `apply` puts a property's value onto
  the current selection, and every later `select` re-derives the live
  values onto the new selection -- the modification follows the
  selection, nothing accumulates (a file load or Reset clears it).
  `scene_kwargs()` turns the state into the `gui.Scene` overrides
  (`scales`, `body_alphas`), empty when nothing was edited.
* `ExpressionSelectionTile` -- one cell of Python (gui.expr) whose last
  expression is the selection, a boolean (N,) mask over
  `frame.particles`.  The cell runs against `frame` (the whole loaded
  GSD frame), `np` and `N`, and it runs LIVE: every settled edit re-runs
  it (plus Ctrl+Enter / the Run-now button / once at mount).  A highlight
  checkbox tints the selection toward #F9F871 (display only, no physics).
* `ModifyPropertyTile` -- a fixed value for a property (scale, opacity)
  applied to the CURRENT selection by an explicit Apply -- and then LIVE:
  every later selection inherits it (`SceneEdits` re-derives the live ops
  onto whatever the cell selects next, the OVITO pipeline behavior -- the
  edit follows the selection; the old one gives it back).  Scale rebuilds
  the scene (each (type, scale) group its own exact template), opacity
  rewrites the per-body alphas (one dispatch, no rebuild).  No sliders:
  the value is typed, validated like RenderTile's resolutions, and
  applied once.

Like every tile, these take callables, never scenes: `MainWindow` wires
them to its Scene/Viewer (`run_code` evaluates a cell, `on_apply` edits
and rebuilds), which is what keeps them swappable.
"""

from typing import ClassVar

import numpy as np

from .tiles import Tile


class SceneEdits:
    """The per-body edit state of one loaded frame: `scales` and `alphas`,
    one entry per particle, plus the current `selection` mask (None until a
    cell runs).  Edits are LIVE, not accumulated: `apply` puts a property
    into the `live` state (one value per op) and writes it onto the CURRENT
    selection, and every later `select` re-derives all live ops onto the
    NEW selection -- the modification follows the selection, exactly like a
    pipeline stage downstream of it (the OVITO model).  A value is absolute
    (an assignment sets it; it never compounds), and `scene_kwargs()` is
    the `gui.Scene`/`scene_from` override dict -- empty when nothing is
    edited, so an unedited rebuild builds the plain scene."""

    def __init__(self, n: int):
        self.n = int(n)
        self.reset()

    def reset(self):
        """Back to the frame as loaded: no edits, no live ops, no
        selection."""
        self.scales = np.ones(self.n)
        self.alphas = np.ones(self.n)
        self.live: dict[str, float] = {}  # op -> the value following the selection
        self.selection = None

    # ---------------------------------------------------------------- edit
    def _derive(self):
        """Rewrite every live op's array for the CURRENT selection: default
        first, then the live value on the selection -- so a new selection
        (or a cleared one) moves the edit with it and nothing else keeps
        an old value."""
        self.scales = np.ones(self.n)
        self.alphas = np.ones(self.n)
        if self.selection is None:
            return
        for op, value in self.live.items():
            array = self.scales if op == "scale" else self.alphas
            array[self.selection] = value

    def select(self, mask) -> int:
        """Make `mask` (a boolean (N,) array) the current selection and
        re-derive every live op onto it; returns how many particles it
        holds."""
        mask = np.asarray(mask).ravel()
        if len(mask) != self.n:
            raise ValueError(
                f"the selection needs one entry per body ({self.n}), "
                f"got {len(mask)}"
            )
        self.selection = mask.astype(bool)
        self._derive()
        return int(self.selection.sum())

    def clear_selection(self) -> None:
        """Drop the selection (a failed re-run after a file change): live
        ops stay live, on nothing."""
        self.selection = None
        self._derive()

    @property
    def count(self) -> int:
        """Particles in the current selection (0 before a cell runs)."""
        return 0 if self.selection is None else int(self.selection.sum())

    def apply(self, op: str, value: float) -> int:
        """Make `op` ('scale', 'opacity') LIVE at `value`: written onto the
        current selection now and re-derived onto every later selection.
        Absolute, not compounding: a second assignment replaces the first.
        Returns how many particles the selection holds."""
        if op not in ("scale", "opacity"):
            raise ValueError(f"op must be 'scale' or 'opacity', got {op!r}")
        value = float(value)
        if op == "scale":
            if not np.isfinite(value) or not value > 0.0:
                raise ValueError("the scale must be a finite > 0 number")
        elif not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("the opacity must lie in [0, 1]")
        if self.selection is None:
            raise ValueError("no selection: an expression must run first")
        self.live[op] = value
        self._derive()
        return self.count

    # ---------------------------------------------------------------- read
    def scene_kwargs(self) -> dict:
        """The `scene_from` overrides for this state: `scales`/`body_alphas`
        only where an edit stands (None/1 means the plain frame)."""
        kwargs = {}
        if not (self.scales == 1.0).all():
            kwargs["scales"] = self.scales.copy()
        if not (self.alphas == 1.0).all():
            kwargs["body_alphas"] = self.alphas.copy()
        return kwargs

    def summary(self) -> str:
        """The live edits on one line, for status reports."""
        if not self.live:
            return "no edits"
        count = self.count
        parts = [
            f"scale x{v:g} on {count}" if op == "scale" else f"opacity {v:g} on {count}"
            for op, v in self.live.items()
        ]
        return ", ".join(parts)


class ExpressionSelectionTile(Tile):
    """The Expression Selection tile: a multi-line cell of Python whose
    LAST EXPRESSION is the selection -- one boolean per particle over
    `frame.particles` (see gui.expr).  The cell runs LIVE: every edit
    settles `SETTLE` seconds of typing silence into a run (the Apply
    button and Ctrl+Enter run it now; plain Enter makes a newline), and
    the tile runs once at mount.  `run_code` (from the wiring window)
    takes the cell text and returns the mask, raising with a message when
    the cell or the data is wrong -- the message lands on the tile's
    one-line status and the LAST GOOD SELECTION stays in force until the
    cell turns valid again.  `on_select(mask, highlight)` hears every
    successful run; `on_highlight(on)` hears the checkbox (tinting toward
    #F9F871, display only, on by default) without re-running anything.

    The cell text, the mask and the checkbox live on `self`, so the tile
    survives a rebuild (the sidebar may remount it at any time)."""

    SETTLE = 0.35  # s of typing silence that runs the cell

    def __init__(self, run_code, on_select, on_highlight=None,
                 code="frame.particles.typeid == 0",
                 title="Expression Selection"):
        super().__init__(title)
        self._run_code = run_code
        self._on_select = on_select
        self._on_highlight = on_highlight
        self.code = str(code)
        self.mask = None  # the last successful selection (N,) boolean
        self.highlight = True
        self._status = ""  # the last status line (drives the widget when built)
        self._timer = None  # the debounce timer (only while mounted)
        self._editor = self._button = self._check = self._note = None

    def build(self, parent):
        import wx

        u = self.sidebar.units
        box = wx.Panel(parent)
        s = wx.BoxSizer(wx.VERTICAL)
        self._editor = wx.TextCtrl(
            box, value=self.code, size=(-1, u.rh(3)),
            style=wx.TE_MULTILINE | wx.TE_DONTWRAP | wx.TE_PROCESS_TAB,
        )
        self._editor.SetMinSize((1, u.rh(3)))  # shrink with the column
        self._editor.SetToolTip(
            "python; np, frame (the whole gsd frame), N (particles) are "
            "bound; the last expression selects; runs as you type "
            "(Ctrl+Enter runs it now)"
        )
        self._editor.Bind(wx.EVT_KEY_DOWN, self._on_key)
        self._editor.Bind(wx.EVT_TEXT, self._on_text)
        s.Add(self._editor, 0, wx.EXPAND | wx.BOTTOM, u.rh(0.3))
        row = wx.BoxSizer(wx.HORIZONTAL)
        self._button = wx.Button(box, label="Run now")
        self._button.Bind(wx.EVT_BUTTON, lambda _e: self.run())
        row.Add(self._button, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, u.cw(1))
        self._check = wx.CheckBox(box, label="highlight")
        self._check.SetValue(self.highlight)
        self._check.Bind(wx.EVT_CHECKBOX, self._on_check)
        row.Add(self._check, 0, wx.ALIGN_CENTER_VERTICAL)
        s.Add(row, 0, wx.EXPAND | wx.BOTTOM, u.rh(0.3))
        self._note = wx.StaticText(box, label=self._status or "no selection yet")
        self._note.SetMinSize((1, -1))  # one clipped line, never wider
        s.Add(self._note, 0, wx.EXPAND)
        box.SetSizer(s)
        self.window = box
        wx.CallAfter(self.run)  # live from the first paint: select now
        return box

    def close(self):
        if self._timer is not None:
            self._timer.Stop()
        self._timer = None
        self._note = self._button = self._check = self._editor = None

    def resized(self, width):
        pass  # the editor keeps its rows; the status line clips

    # ------------------------------------------------------------------ act
    def _on_key(self, event):
        """Ctrl+Enter runs the cell now (Enter alone makes a newline -- it
        is a multi-line editor)."""
        import wx

        if event.ControlDown() and event.GetKeyCode() in (
            wx.WXK_RETURN, wx.WXK_NUMPAD_ENTER
        ):
            self.run()
            return
        event.Skip()

    def _on_text(self, _event):
        """The cell changed: run it after a quiet spell, so a whole word
        (not every letter) becomes a selection."""
        import wx

        if self.window is None:  # not mounted: no timer (tests drive run())
            return
        if self._timer is None:
            self._timer = wx.Timer(self.window)
            self.window.Bind(wx.EVT_TIMER, self._debounced, self._timer)
        self._timer.Start(int(self.SETTLE * 1000), wx.TIMER_ONE_SHOT)

    def _debounced(self, _event):
        """The typing went quiet: the cell runs."""
        self.run()

    def _on_check(self, _event):
        self.highlight = bool(self._check.GetValue())
        if self._on_highlight is not None:
            self._on_highlight(self.highlight)

    def evaluate_current(self):
        """Run the cell once WITHOUT announcing it: the new mask on
        success (the tile's status and `mask` update), None when the cell
        fails (the caller's last good selection stays in force, whatever
        this tile's `mask` says).  The wiring window drives file loads
        through this; user actions go through `run`."""
        code = self._editor.GetValue() if self._editor is not None else self.code
        self.code = code
        try:
            mask = self._run_code(code)
        except Exception as e:  # a bad cell is content, not a crash
            message = str(e).strip().splitlines()[-1][:120] if str(e).strip() else repr(e)
            self.mask = None
            self.say(message)
            return None
        self.mask = mask
        self.say(f"{int(mask.sum())} / {len(mask)} selected")
        return mask

    def run(self):
        """Run the cell and announce: the mask and its count on success,
        the error's message on failure -- a bad cell never changes the
        selection in force."""
        mask = self.evaluate_current()
        if mask is not None and self._on_select is not None:
            self._on_select(mask, self.highlight)

    def say(self, text):
        """Put `text` on the tile's status line (clipped to one line).
        Public: the wiring window reports file loads through it."""
        self._status = str(text)
        if self._note is not None:
            self._note.SetLabel(self._status)


class ModifyPropertyTile(Tile):
    """The Modify Property tile: one FIXED value for one property, made
    LIVE on the current selection by an explicit Apply.  From that moment
    the edit FOLLOWS the selection (gui.edit.SceneEdits re-derives it
    onto whatever the expression cell selects next; the old selection
    gives the value back -- a pipeline stage downstream of the selection,
    not a brush).  `ops` picks what a build offers (the shipped set:
    'scale' and 'opacity'); the value is typed, validated on Apply
    (RenderTile's parse-and-report pattern -- a bad value never reaches
    the scene).  `on_apply(op, value)` (wired to the window) performs the
    edit and RETURNS the status line to show; `on_reset()` clears every
    live edit the same way.  Color is deliberately absent: it wants its
    own interface (a native color picker), later."""

    OPS = ("scale", "opacity")
    DEFAULTS: ClassVar[dict] = {"scale": "1.5", "opacity": "0.2"}
    _LO, _HI = 1e-6, 1e6  # sane magnitude bounds for the scale factor

    def __init__(self, on_apply, on_reset, ops=OPS, title="Modify Property"):
        super().__init__(title)
        self._on_apply = on_apply
        self._on_reset = on_reset
        self.ops = tuple(ops)
        self.op = self.ops[0]
        self.values = dict(self.DEFAULTS)
        self._status = "no edits"  # the last status line
        self._choice = self._field = None
        self._note = self._apply_btn = self._reset_btn = None

    @classmethod
    def parse_value(cls, op, text) -> float:
        """('scale', '1.5') -> 1.5.  Raises ValueError with a message fit
        for the status line when the text is not a valid value for `op`
        (also accepts floats, for programmatic use)."""
        try:
            value = float(str(text).strip())
        except (TypeError, ValueError):
            raise ValueError(f"{op} must be a number") from None
        if not np.isfinite(value):
            raise ValueError(f"{op} must be a finite number")
        if op == "scale":
            if not (cls._LO <= value <= cls._HI):
                raise ValueError(
                    f"scale must lie in {cls._LO:g}..{cls._HI:g}"
                )
        elif op == "opacity":
            if not 0.0 <= value <= 1.0:
                raise ValueError("opacity must lie in [0, 1]")
        else:
            raise ValueError(f"op must be 'scale' or 'opacity', got {op!r}")
        return value

    def build(self, parent):
        import wx

        u = self.sidebar.units
        box = wx.Panel(parent)
        s = wx.BoxSizer(wx.VERTICAL)
        row = wx.BoxSizer(wx.HORIZONTAL)
        row.Add(
            wx.StaticText(box, label="Property"),
            0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, u.cw(0.5),
        )
        self._choice = wx.Choice(box, choices=list(self.ops))
        self._choice.SetSelection(self.ops.index(self.op))
        self._choice.SetMinSize((1, -1))
        self._choice.Bind(wx.EVT_CHOICE, self._on_choice)
        row.Add(self._choice, 1)
        s.Add(row, 0, wx.EXPAND | wx.BOTTOM, u.rh(0.3))
        row = wx.BoxSizer(wx.HORIZONTAL)
        row.Add(
            wx.StaticText(box, label="Value"),
            0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, u.cw(0.5),
        )
        self._field = wx.TextCtrl(
            box, value=self.values[self.op], size=(u.cw(6), -1),
            style=wx.TE_PROCESS_ENTER,
        )
        self._field.SetMinSize((1, -1))  # shrink with the column
        self._field.Bind(wx.EVT_TEXT_ENTER, lambda _e: self.apply())
        self._field.SetToolTip("scale: a factor of the body size; "
                               "opacity: 0..1, a fixed value")
        row.Add(self._field, 1)
        s.Add(row, 0, wx.EXPAND | wx.BOTTOM, u.rh(0.3))
        row = wx.BoxSizer(wx.HORIZONTAL)
        self._apply_btn = wx.Button(box, label="Apply")
        self._apply_btn.Bind(wx.EVT_BUTTON, lambda _e: self.apply())
        row.Add(self._apply_btn, 1, wx.RIGHT, u.cw(0.5))
        self._reset_btn = wx.Button(box, label="Reset")
        self._reset_btn.Bind(wx.EVT_BUTTON, lambda _e: self.reset())
        row.Add(self._reset_btn, 1)
        s.Add(row, 0, wx.EXPAND | wx.BOTTOM, u.rh(0.3))
        self._note = wx.StaticText(box, label="no edits")
        self._note.SetMinSize((1, -1))  # one clipped line, never wider
        s.Add(self._note, 0, wx.EXPAND)
        box.SetSizer(s)
        self.window = box
        return box

    def close(self):
        self._note = self._apply_btn = self._reset_btn = None
        self._field = self._choice = None

    # ------------------------------------------------------------------ act
    def _on_choice(self, _event):
        self.op = self.ops[self._choice.GetSelection()]
        self._field.ChangeValue(self.values.get(self.op, ""))

    def apply(self):
        """Validate the value and hand (op, value) to the wiring: the
        returned string (or a raised error's message) lands on the status
        line."""
        try:
            value = self.parse_value(self.op, self._field.GetValue())
        except ValueError as e:
            self.say(str(e))
            return
        self.values[self.op] = f"{value:g}"
        try:
            message = self._on_apply(self.op, value)
        except Exception as e:  # the edit's errors are content
            self.say(str(e)[:120])
            return
        self.say(str(message))

    def reset(self):
        """Clear every edit (the window rebuilds the plain scene)."""
        try:
            message = self._on_reset()
        except Exception as e:
            self.say(str(e)[:120])
            return
        self.say(str(message))

    def say(self, text):
        """Put `text` on the tile's status line (clipped to one line).
        Public: the wiring window reports file loads through it."""
        self._status = str(text)
        if self._note is not None:
            self._note.SetLabel(self._status)
