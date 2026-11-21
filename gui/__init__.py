"""The gui layer: rendercanvas windows over ittyon's buffers.

This package sits OUTSIDE the `ittyon` distribution on purpose: the
renderer never imports the gui, and the gui consumes only the public
renderer API -- buffers in (soup, occ, S), camera controls back out (view
matrix, fov, light) into ittyon.Raster.draw / ittyon.shadows / ittyon.key_light_dir.

`view(...)` opens the full window: the render canvas with the tile
sidebar on its right.  The pieces under it, for embedding and custom
sidebars: `Viewer` (buffers in, camera controls out, drives any
RenderCanvas), `MainWindow` (canvas + `Sidebar` in one wx frame, with the
trajectory player's transport bar under both), `Scene` (a scene bound to
every ittyon call the window makes), `Player`/`FrameBar` (the transport
state machine and its OS-native bar), and the swappable tiles themselves
-- subclass `Tile` to add your own panel.
"""

from .camera import AZ0, EL0, WHEEL_RATE, OrbitCamera, Turntable4D
from .edit import (
    ExpressionSelectionTile,
    ModifyPropertyTile,
    SceneEdits,
)
from .expr import evaluate
from .gsd import (
    GSDFrame,
    GSDTile,
    pick_gsd,
    read_frame,
    scene_from,
    type_colors,
    view_gsd,
)
from .overlay import (
    DEFAULT_BOX,
    Overlay,
    OverlayTile,
    matplotlib_overlay,
    overlay_records,
    parse_percent,
)
from .player import DEFAULT_FPS, FrameBar, Player
from .scene import Scene, Scene4D
from .sidebar import Sidebar, TileFrame, Units
from .statepoint import (
    StatepointTile,
    format_statepoint_value,
    read_statepoint,
    statepoint_overlay,
)
from .tiles import CheckTile, RenderTile, TextTile, Tile
from .versor import DoubleVersor
from .window import MODE, SETTLE, MainWindow, Viewer, ensure_app, view

__all__ = [
    "AZ0",
    "DEFAULT_BOX",
    "DEFAULT_FPS",
    "EL0",
    "MODE",
    "SETTLE",
    "WHEEL_RATE",
    "CheckTile",
    "DoubleVersor",
    "ExpressionSelectionTile",
    "FrameBar",
    "GSDFrame",
    "GSDTile",
    "MainWindow",
    "ModifyPropertyTile",
    "OrbitCamera",
    "Overlay",
    "OverlayTile",
    "Player",
    "RenderTile",
    "Scene",
    "Scene4D",
    "SceneEdits",
    "Sidebar",
    "StatepointTile",
    "TextTile",
    "Tile",
    "TileFrame",
    "Turntable4D",
    "Units",
    "Viewer",
    "ensure_app",
    "evaluate",
    "format_statepoint_value",
    "matplotlib_overlay",
    "overlay_records",
    "parse_percent",
    "pick_gsd",
    "read_frame",
    "read_statepoint",
    "scene_from",
    "statepoint_overlay",
    "type_colors",
    "view",
    "view_gsd",
]
