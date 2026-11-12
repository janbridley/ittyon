"""The Expression Selection cell: one cell of Python, one boolean mask.

`evaluate(code, frame)` runs `code` as a small program -- statements first,
then the value of its LAST expression -- against a namespace of `frame`
(the whole loaded `gsd.hoomd.Frame`: `frame.particles.position`,
`frame.log['grain/polar_deg']`, `frame.configuration.box`, ...), `np`
(numpy) and `N` (the particle count).  Whatever the last expression makes,
coerced to one boolean per particle, is the selection.

This is REAL Python, deliberately: a restricted dialect would be another
language to specify, test and mis-trust, while a cell can hold intermediate
variables, cross properties, index and slice -- and stays exactly as
powerful as the data.  The trust model is the same as running any script:
the cell executes in-process, full stop; it is for your own trajectories
in your own window.

The frame is the snapshot `gui.gsd.read_frame` retained at load time
(materialized before the file closed), so a cell never re-opens or
re-reads the trajectory -- and when frames step or trajectories
lazy-load, the binding keeps pointing at the current one.
"""

import ast

import numpy as np


def _last_expression(code: str):
    """The cell's last statement must be an expression: (module of the
    statements before it, that final expression)."""
    tree = ast.parse(code, mode="exec")  # SyntaxError carries up as is
    if not tree.body:
        raise ValueError("the cell is empty: write an expression that selects")
    *head, last = tree.body
    if not isinstance(last, ast.Expr):
        raise ValueError(
            "the cell's last line must be the selecting expression, not a "
            "statement (end with the mask, e.g. `... mask` after `mask = ...`)"
        )
    return ast.Module(body=head, type_ignores=[]), last.value


def evaluate(code: str, frame) -> np.ndarray:
    """Run one cell of Python against `frame` -> the selection, a boolean
    (N,) mask indexing `frame.particles`.

    Everything but the final expression runs as statements; the final
    expression's value is the selection and may be anything array-like
    that shapes to (N,) (a scalar broadcasts; NaN -> True, as any nonzero
    float does).  Anything else raises ValueError naming the shape.
    `frame` needs only a `particles.N` the coercion can read."""
    statements, selection = _last_expression(code)
    n = int(frame.particles.N)
    namespace = {"frame": frame, "np": np, "N": n}
    exec(compile(statements, "<cell>", "exec"), namespace)  # noqa: S102
    # real eval, by design: the cell is the user's own code (module doc)
    value = eval(compile(ast.Expression(selection), "<cell>", "eval"), namespace)
    array = np.asarray(value)
    if array.ndim == 0:
        return np.full(n, bool(array))
    if array.shape != (n,):
        raise ValueError(
            f"the selection must be one value per particle ({n},), "
            f"got shape {array.shape}"
        )
    return array.astype(bool)
