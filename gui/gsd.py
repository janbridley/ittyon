"""The GSD reader: pick a trajectory with the OS file dialog, read a frame.

`read_frame(path, frame)` is the headless half: one `gsd.hoomd` frame ->
the arrays `gui.view` takes (pos, quat, tindex) plus ONE TEMPLATE PER TYPE,
built from the frame's `particles.type_shapes` (the GSD shape spec).  A
frame whose `charge` chunk carries data is FOUR-DIMENSIONAL: charge is
its w coordinate, `angmom` its second orientation (both 4D-only; see
GSDFrame), and `scene_from` builds a `gui.Scene4D` for it.  The shapes:
`ConvexPolyhedron` -> `ittyon.extract_facets` (a flat rounding radius, or
any shape ittyon cannot draw, raises with the type's name), `Sphere` ->
`ittyon.sphere(diameter / 2)`, and the spec's undefined shape `{}` -> a
unit-diameter sphere, the fallback the spec leaves to the viewer.
Identical shape dicts share ONE template object, so `scene_templates`
uploads the geometry once (268.gsd's two types are one prism).

The interactive half: `pick_gsd` opens the native wx file dialog (open
mode, `*.gsd`, must exist), `view_gsd` is the one-liner (pick -> read ->
`gui.view`, or `scene_from` + `MainWindow` for a 4D frame, the file name
in the title bar), and `GSDTile` is the file-picker tile -- two text
rows: the loaded file's name beside an Open... button, one status line --
wired by `MainWindow` to `MainWindow.load`, which swaps the scene without
closing the window.

Nothing here touches the renderer: like the rest of the gui, only the
public ittyon API (extract_facets / sphere) and the gui's own Scene.
"""

import colorsys
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ittyon import CAPSULE_DTYPE, Sphere, box_capsules, extract_facets, sphere

from .scene import Scene, Scene4D
from .tiles import Tile
from .window import ensure_app, view

# the fallback diameter for the spec's undefined shape {} and for a Sphere
# that carries no diameter: HOOMD's own default sphere diameter is 1.0
DEFAULT_DIAMETER = 1.0
WILDCARD = "GSD trajectory (*.gsd)|*.gsd|All files (*.*)|*.*"
# shapes ittyon cannot draw, with the reason for the message
_UNDRAWABLE = {
    "Ellipsoid": "ittyon draws analytic spheres, not ellipsoids",
    "Polygon": "ittyon draws 3D convex bodies, not 2D polygons",
    "Mesh": "ittyon draws congruent convex bodies, not free meshes",
    "SphereUnion": "ittyon draws one sphere per body, not unions",
}


@dataclass(frozen=True)
class GSDFrame:
    """One frame of a GSD trajectory, ready for `gui.view` / `Scene`:
    `pos` (N, 3), `quat` (N, 4) as read (w, x, y, z; identity when the
    frame carries no orientations), `tindex` (N,) per-body type ids,
    `templates` one entry per type (`type_names`) with equal shapes
    sharing one object, and the frame's own `frame` index out of
    `n_frames`.  `box` is the configuration box [Lx, Ly, Lz, xy, xz, yz]
    (zeros when absent) -- the CELL the reader draws as a capsule outline
    by default (`scene_from(box=True)`): decoration around the bodies the
    renderer still frames.  A frame whose `particles.charge` chunk
    carries data is FOUR-DIMENSIONAL (`is4d`): charge IS the w coordinate
    (the data is unused otherwise), carried here as `w` (N,) alongside
    the (x, y, z) `pos` -- `pos4` stacks them -- and the cell is
    hypercubic with L_w = L_x.  "Carries data" means any nonzero entry:
    gsd materializes the schema's zero default into EVERY file it writes
    (this repo's own 3D reference files store all-zero charge chunks), so
    bare chunk presence cannot separate the formats -- a nonzero charge
    is the marker (`read_frame(four_d=True/False)` overrides it for a
    zero-w 4D file or a 3D file with real charges).  A 4D frame's
    `orientation` and `angmom` are the body's two 4D orientation
    quaternions (the double versor's q_l and q_r); 4D mode draws spheres
    only, which are orientation-invariant, so both ride along unused
    (`angmom` through `gsd_frame`).  `gsd_frame` is the frame's own
    `gsd.hoomd.Frame`
    -- the WHOLE loaded frame (every `particles.*` property, the `log`
    dict, `configuration`), materialized at read time so it stays readable
    after the file closes: the expression-selection binding (`frame` in a
    cell, see gui.edit) and any future frame stepping read it."""

    path: Path
    frame: int
    n_frames: int
    type_names: tuple
    pos: np.ndarray
    quat: np.ndarray
    tindex: np.ndarray
    templates: list
    box: np.ndarray
    gsd_frame: object = None
    w: np.ndarray | None = None  # the 4D frame's w (charge); None = 3D

    @property
    def n_types(self) -> int:
        """Number of particle types (len(type_names))."""
        return len(self.type_names)

    @property
    def is4d(self) -> bool:
        """True when the frame's charge chunk carried data -- the 4D
        mode's marker: charge is the w coordinate there, and is unused in
        3D (an all-zero chunk is gsd's materialized default, not data)."""
        return self.w is not None

    @property
    def pos4(self) -> np.ndarray | None:
        """The (N, 4) four-dimensional positions, columns (x, y, z, w):
        `pos` with the charge column as w (None for a 3D frame).  Builds a
        fresh array on each call -- callers take it once, at scene build."""
        return None if self.w is None else np.column_stack([self.pos, self.w])

    def counts(self) -> str:
        """The per-type body counts, one line ("A 7116, B 6708")."""
        counts = np.bincount(self.tindex, minlength=self.n_types)
        return ", ".join(
            f"{name} {count}" for name, count in zip(self.type_names, counts) if count
        )

    def summary(self) -> str:
        """The one-line status for the tile and the console: file, frame,
        body count and the per-type breakdown."""
        return (
            f"{self.path.name}: frame {self.frame + 1}/{self.n_frames}, "
            f"{len(self.pos)} bodies ({self.counts()}"
            f"{', 4D' if self.is4d else ''})"
        )


def _hoomd():
    """`gsd.hoomd`, with a message that names the fix when it is missing."""
    try:
        import gsd.hoomd
    except ImportError as e:
        raise ImportError(
            "reading GSD needs the gsd package (uv add gsd / pip install gsd)"
        ) from e
    return gsd.hoomd


# every per-particle property the HOOMD schema defines -- the reader draws
# from position/orientation/typeid and materializes the rest at read time
# so `GSDFrame.gsd_frame` stays fully readable after the file closes
_PARTICLE_PROPERTIES = (
    "position", "orientation", "typeid", "mass", "charge", "diameter",
    "body", "moment_inertia", "velocity", "angmom", "image",
)


def shape_template(shape, type_name) -> object:
    """One GSD shape dict -> an ittyon template (Facets or Sphere).

    `{}` (the spec's undefined shape) and `Sphere` -> `ittyon.sphere`
    (`diameter / 2`, DEFAULT_DIAMETER when the dict carries none);
    `ConvexPolyhedron` / `ConvexSpheropolyhedron` at rounding radius 0 ->
    `ittyon.extract_facets(vertices)`.  Anything else -- a rounded body, a
    2D polygon, an ellipsoid, a mesh, a union -- raises ValueError naming
    the type and the reason: ittyon draws congruent convex polyhedra and
    analytic spheres, and a wrong template would render a wrong scene
    rather than fail."""
    kind = shape.get("type")
    if not kind:  # {} : the spec leaves the fallback to the viewer
        return sphere(DEFAULT_DIAMETER / 2.0)
    if kind == "Sphere":
        return sphere(float(shape.get("diameter", DEFAULT_DIAMETER)) / 2.0)
    if kind in ("ConvexPolyhedron", "ConvexSpheropolyhedron"):
        if float(shape.get("rounding_radius") or 0.0) > 0.0:
            raise ValueError(
                f"type '{type_name}': ittyon draws flat facets only, not the "
                f"{kind}'s rounding radius"
            )
        try:
            verts = np.asarray(shape["vertices"], np.float64)
        except KeyError:
            raise ValueError(f"type '{type_name}': {kind} carries no vertices") from None
        if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < 4:
            raise ValueError(
                f"type '{type_name}': {kind} needs >= 4 Nx3 vertices, "
                f"got {verts.shape}"
            )
        return extract_facets(verts)
    raise ValueError(
        f"type '{type_name}': {_UNDRAWABLE.get(kind, f'shape {kind!r}')}"
    )


def read_frame(path, frame: int = -1, *, four_d=None) -> GSDFrame:
    """Read one frame of the GSD trajectory at `path` (str or Path).

    `frame` indexes like a list (default -1 = the last frame).  Raises
    ValueError for a file that holds no frames or a frame with no
    particles, IndexError for an out-of-range frame, and ValueError (from
    `shape_template`) for a shape ittyon cannot draw.  Orientations and
    type ids default to identity and 0 when the frame carries none.  A
    frame is read 4D when its `particles.charge` chunk carries any nonzero
    value (a NaN counts) AND every type in use is a sphere: gsd writes the
    schema's zero default into every file, so a present-but-all-zero chunk
    is not data (the repo's 3D reference files store exactly that), and
    the 4D format is spheres-only by spec -- a charged frame of polyhedra
    is an ordinary charged 3D trajectory, read 3D with charge unused,
    exactly as before this mode existed.  `four_d` overrides the
    inference: True forces the 4D read (w = the charge, zeros when the
    chunk is absent) and raises for a non-sphere type; False forces 3D.
    The file opens READ-ONLY (mode="r") and closes before returning; the
    frame's data stays readable through `GSDFrame.gsd_frame`."""
    path = Path(path)
    hoomd = _hoomd()
    with hoomd.open(name=str(path), mode="r") as frames:
        n = len(frames)
        if not n:
            raise ValueError(f"{path.name}: the file holds no frames")
        i = n + int(frame) if frame < 0 else int(frame)
        if not 0 <= i < n:
            raise IndexError(
                f"{path.name}: frame {frame} out of range, the file holds {n}"
            )
        f = frames[i]
        N = int(f.particles.N)
        if N <= 0:
            raise ValueError(f"{path.name} frame {i}: no particles")
        if f.particles.position is None:
            raise ValueError(f"{path.name} frame {i}: no particle positions")
        pos = np.asarray(f.particles.position, np.float64).reshape(N, 3)
        quat = (
            np.tile((1.0, 0.0, 0.0, 0.0), (N, 1))
            if f.particles.orientation is None
            else np.asarray(f.particles.orientation, np.float64).reshape(N, 4)
        )
        names = tuple(str(t) for t in f.particles.types or ())
        if not names:
            raise ValueError(f"{path.name} frame {i}: no particle types")
        tindex = (
            np.zeros(N, np.int64)
            if f.particles.typeid is None
            else np.asarray(f.particles.typeid, np.int64).reshape(N)
        )
        if tindex.min(initial=0) < 0 or tindex.max(initial=0) >= len(names):
            raise ValueError(
                f"{path.name} frame {i}: type ids outside 0..{len(names) - 1}"
            )
        # the 4D marker: charge IS w (the data is unused in 3D frames).
        # gsd materializes the schema's zero default into every file, so
        # "present" must mean "carries data" (see the docstring); four_d
        # overrides for a zero-w 4D file or a charged 3D one
        charge = (
            None
            if f.particles.charge is None
            else np.asarray(f.particles.charge, np.float64).reshape(N)
        )
        if four_d is None:
            w = charge if charge is not None and np.any(charge != 0.0) else None
        elif four_d:
            w = np.zeros(N) if charge is None else charge
        else:
            w = None
        shapes = list(f.particles.type_shapes or ())
        if len(shapes) < len(names):
            if len(shapes) == 1 and not shapes[0]:
                # gsd materializes ONE {} for a missing type_shapes chunk,
                # whatever the type count: "undefined", for every type (the
                # spec's empty shape -- a sphere, as it lets a viewer choose)
                shapes = shapes * len(names)
            else:
                raise ValueError(
                    f"{path.name} frame {i}: type_shapes covers {len(shapes)} "
                    f"of the {len(names)} types"
                )
        templates, shared = [], {}
        for shape, name in zip(shapes, names):  # equal dicts share one object
            key = json.dumps(shape, sort_keys=True, default=str)
            if key not in shared:
                shared[key] = shape_template(shape, name)
            templates.append(shared[key])
        if w is not None:
            # the types BODIES use, as the docstring and Scene4D both say:
            # a stale shape declaration for an unused type is not the
            # scene's business and must not demote the frame to 3D
            charged = [
                names[t] for t in np.unique(tindex)
                if not isinstance(templates[t], Sphere)
            ]
            if charged:
                if four_d:  # explicit: this 4D frame cannot be drawn
                    raise ValueError(
                        f"{path.name} frame {i}: type '{charged[0]}' is not a "
                        f"sphere, and 4D mode (charge = w) draws spheres only "
                        f"-- a rotated 4D polyhedron projects to a per-body "
                        f"hull, not one congruent template"
                    )
                # inferred: a charged frame that is not all spheres is not
                # this 4D format (spheres only, by spec) -- an ordinary
                # charged 3D trajectory, read as one, charge unused
                w = None
        box = (
            np.zeros(6, np.float64)
            if f.configuration.box is None
            else np.asarray(f.configuration.box, np.float64).reshape(6)
        )
        # materialize every per-particle property and the log once, inside
        # the open file: gsd caches each attribute's arrays on the Frame,
        # so `gsd_frame` never re-reads the closed file
        for name in _PARTICLE_PROPERTIES:
            getattr(f.particles, name)
        f.log  # noqa: B018 -- the read materializes the whole dict
        return GSDFrame(
            path, i, n, names, pos, quat, tindex, templates, box, f, w=w
        )


def type_colors(n, *, saturation=0.55, value=0.9) -> list:
    """`n` per-type RGB triples: the golden-angle hue sweep at fixed
    saturation and value.  Type i's color depends only on i, so a file's
    types keep their colors across frames, files and reloads."""
    return [
        colorsys.hsv_to_rgb((0.08 + i * 0.6180339887498949) % 1.0, saturation, value)
        for i in range(int(n))
    ]


def pick_gsd(parent=None, *, default_dir=None, message="Open GSD trajectory"):
    """The native OS file-open dialog for a GSD file: the chosen Path, or
    None when cancelled.  `parent` (any wx window) centers the dialog on
    your window; a wx application is created when none exists yet."""
    import wx  # the gui's own backend toolkit (uv sync --group view)

    ensure_app()
    dlg = wx.FileDialog(
        parent,
        message,
        defaultDir=str(default_dir or Path.cwd()),
        wildcard=WILDCARD,
        style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST,
    )
    try:
        if dlg.ShowModal() != wx.ID_OK:
            return None
        return Path(dlg.GetPath())
    finally:
        dlg.Destroy()


def scene_from(
    frame: GSDFrame,
    *,
    colors=None,
    alphas=None,
    scales=None,
    body_alphas=None,
    d_cut_diam=None,
    edges=False,
    edge_width=0.05,
    box=True,
    rotation=None,
    device=None,
) -> Scene:
    """A `gui.Scene` over the `GSDFrame`: `colors` defaults to the type
    palette (`type_colors`), `alphas` to all opaque; `scales`/`body_alphas`
    are per-BODY overrides (one entry per particle -- the expression-edit
    path: Scene scales each body's template and fixes its opacity); the
    rest are Scene's own keyword arguments (`d_cut_diam` None = the ittyon
    default).  `box` draws the frame's cell as a capsule outline (the
    default radius is geometry.BOX_RADIUS_FRAC of the space diagonal) --
    skipped for a flat or absent box (a 2D frame carries Lz = 0).

    A 4D frame (`frame.is4d`) builds a `gui.Scene4D` instead: the same
    per-type colors/opacities and per-body edits, the hypercubic cell
    (L_w = L_x) as the tesseract outline, and `rotation` -- the 4D
    vantage, a gui.versor.DoubleVersor (None = identity) -- applied
    before the first projection (`rotation` on a 3D frame raises: there
    is nothing to turn).  Facet ink needs polyhedra, so `edges` raises
    for 4D frames."""
    n = frame.n_types
    colors = type_colors(n) if colors is None else colors
    if len(colors) != n:
        raise ValueError(f"colors needs one entry per type ({n}), got {len(colors)}")
    kwargs = {} if d_cut_diam is None else {"d_cut_diam": d_cut_diam}
    if rotation is not None and not frame.is4d:
        raise ValueError("rotation is a 4D-mode argument; the frame is 3D")
    if frame.is4d:
        if edges:
            raise ValueError(
                "facet ink needs a polyhedron template; a 4D frame (charge "
                "carries w) draws spheres only"
            )
        return Scene4D(
            frame.pos4,
            frame.tindex,
            frame.templates,
            colors,
            alphas,
            box=frame.box if box and (frame.box[:3] > 0.0).all() else None,
            scales=scales,
            body_alphas=body_alphas,
            rotation=rotation,
            device=device,
            **kwargs,
        )
    capsules = (
        box_capsules(frame.box)
        if box and (frame.box[:3] > 0.0).all()
        else np.zeros(0, CAPSULE_DTYPE)
    )
    return Scene(
        frame.pos,
        frame.quat,
        frame.tindex,
        frame.templates,
        colors,
        alphas,
        scales=scales,
        body_alphas=body_alphas,
        edges=bool(edges),
        edge_width=edge_width,
        capsules=capsules,
        device=device,
        **kwargs,
    )


def view_gsd(path=None, frame: int = -1, *, colors=None, alphas=None,
             box=True, rotation=None, four_d=None, **kwargs):
    """Pick a GSD file and open it in the interactive window.

    `path` None (the default) opens the native OS file dialog first
    (`pick_gsd`); a cancelled dialog returns None and opens nothing.
    Otherwise: read the trajectory's `frame` (default: the last) and hand
    the scene to `gui.view`, the file name in the title bar -- and the
    GSDFrame to the window (`gsd_frame=`), so the Expression Selection
    tile's `frame` binding reads the whole loaded frame, and a
    MULTI-frame trajectory wakes the window's transport bar (gui.player:
    SPACE plays/pauses, LEFT/RIGHT step one frame, a slow frame holds
    the counter until its draw completes).  `colors` /
    `alphas` override the per-type defaults; `box` draws the frame's cell
    as a capsule outline (the default radius; skipped for a flat or absent
    box); every other keyword goes to `gui.view` (edges, tiles, az, el,
    ...).  Returns the `GSDFrame` shown.

    A 4D frame opens through `scene_from` + `gui.MainWindow` instead (the
    same window; SHIFT-drag turns it through w in the full window), with
    `rotation` -- a gui.versor.DoubleVersor, None = identity -- as the
    starting vantage.  `four_d` is `read_frame`'s dimension override
    (None = infer; True/False force) for the files the inference cannot
    know: a zero-w 4D frame, or a charged 3D sphere trajectory."""
    if path is None and (path := pick_gsd()) is None:
        return None
    g = read_frame(path, frame, four_d=four_d)
    if rotation is not None and not g.is4d:
        raise ValueError("rotation is a 4D-mode argument; the frame is 3D")
    colors = type_colors(g.n_types) if colors is None else colors
    if g.is4d:
        from .window import MainWindow  # late: window imports this module

        scene = scene_from(  # its own edge/rotation guards, one message each
            g,
            colors=colors,
            alphas=alphas,
            box=box,
            rotation=rotation,
            edges=kwargs.pop("edges", False),
            device=kwargs.pop("device", None),
        )
        kwargs.pop("edge_width", None)  # the ink is off: no width to carry
        MainWindow(scene, frame=g, title=g.path.name, **kwargs).run()
        return g
    capsules = box_capsules(g.box) if box and (g.box[:3] > 0.0).all() else None
    view(
        g.pos,
        g.quat,
        g.tindex,
        g.templates,
        colors,
        alphas=alphas,
        capsules=capsules,
        title=g.path.name,
        gsd_frame=g,
        **kwargs,
    )
    return g


class GSDTile(Tile):
    """The file-picker tile, two text rows high: the picker row -- a
    read-only field with the loaded file's name (the full path and frame
    in its tooltip) beside an *Open...* button that opens the OS file
    dialog -- and one clipped status line with the body counts
    (`GSDFrame.counts`) or the read error.  A read error stays on that
    line: a bad file never closes the window (`MainWindow` wires
    `on_load` to `MainWindow.load`, which swaps the scene into the live
    window).  `frame` is the frame a NEWLY OPENED file loads (default -1,
    the last; a multi-frame file says so in the tooltip -- `view_gsd
    (frame=k)` or a custom tile steps them) -- it stays the constructor's
    choice for every new file, and only RE-OPENING the loaded file
    continues at the frame the window is showing; a shorter trajectory
    never inherits a longer one's index.  `four_d` is
    `read_frame`'s dimension override (None = infer from the data;
    True/False force one) for the files the inference cannot know.  The
    status line says "4D" when the loaded frame was read 4D, so the mode
    is visible rather than inferred.  A multi-frame file also wakes the
    window's transport bar (gui.player), which swaps frames through its
    own reads and calls `show` here so the tile keeps step with the
    screen.
    """

    rows = 2  # the picker row + the status line (gui.sidebar.Tile.rows)

    def __init__(self, on_load, *, frame: int = -1, four_d=None, title="GSD"):
        super().__init__(title)
        self._on_load = on_load
        self._frame = int(frame)  # the frame a NEWLY opened file loads
        self._four_d = four_d  # read_frame's dimension override (None = infer)
        self._path = None  # the loaded file (Path)
        self._shown = None  # the frame that file is showing (reload only)
        self._last_dir = None  # where the last Open started

    def build(self, parent):
        import wx

        u = self.sidebar.units
        box = wx.Panel(parent)
        row = wx.BoxSizer(wx.HORIZONTAL)
        self._field = wx.TextCtrl(box, value="no file loaded",
                                  style=wx.TE_READONLY)
        self._field.SetMinSize((1, -1))  # shrink with the column (never push it)
        row.Add(self._field, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, u.cw(0.5))
        self._button = wx.Button(box, label="Open...")
        self._button.Bind(wx.EVT_BUTTON, lambda _e: self.open_dialog())
        row.Add(self._button, 0, wx.ALIGN_CENTER_VERTICAL)
        s = wx.BoxSizer(wx.VERTICAL)
        s.Add(row, 0, wx.EXPAND)
        self._note = wx.StaticText(box, label="")
        self._note.SetMinSize((1, -1))  # one clipped line, never wider
        s.Add(self._note, 0, wx.EXPAND | wx.TOP, u.rh(0.2))
        box.SetSizer(s)
        self.window = box
        return box

    def close(self):
        self._note = self._button = self._field = None

    # ------------------------------------------------------------------ act
    def open_dialog(self):
        """The Open button: the OS dialog, then `_load` on the choice."""
        path = pick_gsd(self.window, default_dir=self._last_dir)
        if path is None:
            return
        self._last_dir = str(path.parent)
        self._load(path)

    def _load(self, path, frame=None):
        """Read `path` and announce the GSDFrame; every failure lands on
        the status line.  The frame: `frame` when given, else the SHOWN
        frame when the SAME file is opened again (a reload continues
        where the window stands -- playback, a scrub), else the
        constructor's default for a NEWLY OPENED file (the last frame).
        The previous file's index never leaks into a new one -- a shorter
        trajectory once read 'frame out of range' and never opened."""
        path = Path(path)
        if frame is None:
            frame = self._frame
            if path == self._path and self._shown is not None:
                frame = self._shown  # the same file: where it stands
        try:
            g = read_frame(path, frame, four_d=self._four_d)
        except Exception as e:  # a bad file is content, not a crash
            self._field.ChangeValue(f"cannot read {path.name}")
            self._field.SetToolTip("")
            self._note.SetLabel(str(e)[:120])
            return
        self.show(g)
        if self._on_load is not None:
            self._on_load(g)

    def show(self, g):
        """Put the loaded `GSDFrame` on the tile's two lines -- the file
        name, the frame tooltip, the body counts -- without reading
        anything.  The state a play/pause/step load leaves behind: the
        window's transport player swaps frames through its own read, and
        calls this so the tile keeps step with the screen.  The SHOWN
        frame is kept separately from the constructor's open default:
        only a reload of the SAME file continues at it."""
        self._path, self._shown = g.path, g.frame
        self._field.ChangeValue(g.path.name)
        self._field.SetToolTip(f"{g.path} -- frame {g.frame + 1}/{g.n_frames}")
        self._note.SetLabel(
            f"{len(g.pos)} bodies: {g.counts()}{', 4D' if g.is4d else ''}"
        )
