"""Read a signac statepoint beside a trajectory and display selected keys."""

import json
from pathlib import Path

from .overlay import matplotlib_overlay
from .tiles import Tile

CARD_BOX = (0.62, 0.62, 0.37, 0.26)
NAME = "signac_statepoint.json"
CLIP = 40


def read_statepoint(path):
    """Return the JSON object beside the data file, or None if unavailable."""
    try:
        data = json.loads((Path(path).parent / NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def format_statepoint_value(value) -> str:
    """Format one compact line for the card."""
    text = value if isinstance(value, str) else json.dumps(
        value, separators=(",", ":"), sort_keys=True, default=str
    )
    text = " ".join(text.splitlines())
    return text if len(text) <= CLIP else text[:CLIP - 3] + "..."


class StatepointState:
    """The statepoint and checked keys shared by the card and the tile."""

    def __init__(self, statepoint=None):
        self.statepoint = None
        self.selected = []
        self.load(statepoint)

    @property
    def keys(self):
        return list(self.statepoint or {})

    def load(self, statepoint):
        unchecked = set(self.keys).difference(self.selected)
        self.statepoint = dict(statepoint) if statepoint else None
        self.selected = [key for key in self.keys if key not in unchecked]


def statepoint_overlay(state=None, box=CARD_BOX, *, dpi=200, **kwargs):
    """Build a card whose content reflects the holder's selected keys."""
    state = StatepointState() if state is None else state

    def draw(fig, ov):
        from matplotlib.patches import Rectangle

        fig.patch.set_alpha(0)
        lines = [
            f"{key}: {format_statepoint_value(state.statepoint[key])}"
            for key in state.keys if key in state.selected
        ]
        if not lines:
            return
        width, height = fig.get_size_inches()
        size = min(height / (1.8 * (len(lines) + 0.6)), width / 31)
        row, pad = 1.8 * size / height, 0.35 * size / height
        block = len(lines) * row + 2 * pad
        fig.patches.append(Rectangle(
            (0.01, 1 - block), 0.98, block,
            transform=fig.transFigure, color=(1, 1, 1, 0.6), linewidth=0,
        ))
        limit = int(0.94 * width / (0.63 * size))
        for i, line in enumerate(lines):
            if len(line) > limit:
                line = line[:limit - 3] + "..."
            fig.text(0.03, 1 - pad - (i + 0.5) * row, line,
                     fontsize=72 * size, family="monospace",
                     va="center", parse_math=False)

    kwargs.setdefault("name", "statepoint")
    card = matplotlib_overlay(draw, box=box, dpi=dpi, **kwargs)
    card.state = state
    return card


class StatepointTile(Tile):
    """Choose which loaded statepoint keys appear on the card."""

    def __init__(self, card, on_change=None, title="Statepoint"):
        super().__init__(title)
        self._card = card
        self.state = card.state if card is not None else StatepointState()
        self._on_change = on_change

    def build(self, parent):
        import wx

        self.window = wx.Panel(parent)
        self.window.SetSizer(wx.BoxSizer(wx.VERTICAL))
        self.sync()
        return self.window

    def sync(self):
        if self.window is None:
            return
        import wx

        sizer = self.window.GetSizer()
        sizer.Clear(delete_windows=True)
        for key in self.state.keys:
            check = wx.CheckBox(self.window, label=key)
            check.SetValue(key in self.state.selected)
            check.Bind(wx.EVT_CHECKBOX, lambda _event, key=key: self._toggle(key))
            sizer.Add(check, 0, wx.EXPAND)
        if not self.state.keys:
            note = wx.StaticText(self.window, label="No statepoint beside the data file")
            note.SetMinSize((1, -1))
            sizer.Add(note, 0, wx.EXPAND)
        self.window.Layout()
        if self.holder is not None:
            self.sidebar._relayout()

    def _toggle(self, key):
        selected = set(self.state.selected) ^ {key}
        self.state.selected = [key for key in self.state.keys if key in selected]
        if self._card is not None:
            self._card.mark_stale()
        if self._on_change is not None:
            self._on_change()
