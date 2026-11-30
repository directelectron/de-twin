"""Drive the twin's microscope through de_microscope's column interface.

Moving the stage, changing magnification or defocus is `de_microscope
<https://github.com/CSSFrancis/de_microscope>`_'s job: it is the DE-TEM-Channel client and
column layer that Ground Crew, Autopilot and scripts already use on real microscopes. The
twin serves the same DE-TEM-Channel SOAP API (``de-twin serve --soap 5002``), so the code
that drives a twin drives a real column unchanged.

:func:`connect` gives back a column with de_microscope's interface (``stage_xy``,
``move_stage``, ``tilt``, ``tilt_to``, ``get``, ``set``, ``values``, ``on_move``, ...):

* ``connect(twin)``: the twin in this process (no server needed). Works without
  de_microscope installed, through :class:`de_twin.column.ColumnAdapter`.
* ``connect("127.0.0.1:5002")``: a twin (or a real microscope) serving DE-TEM-Channel,
  through ``de_microscope.column.connect``. Needs de_microscope installed.

::

    from de_twin import DigitalTwin
    from de_twin.microscope import connect

    twin = DigitalTwin("Ted Pella 607")
    scope = connect(twin)
    scope.move_stage(10.0, -5.0)          # µm, blocks until the stage arrives
    scope.set("Magnification", 50000)
    frame = twin.snap(0.5)
"""

from __future__ import annotations

from typing import Any

INSTALL_HINT = "install de_microscope (pip install <path or URL of de_microscope>)"


def have_de_microscope() -> bool:
    try:
        import de_microscope  # noqa: F401
    except ImportError:
        return False
    return True


def require_de_microscope():
    """Import de_microscope or raise an ImportError that says how to install it."""
    try:
        import de_microscope
    except ImportError as e:
        raise ImportError(
            f"driving a microscope over DE-TEM-Channel uses de_microscope: {INSTALL_HINT}"
        ) from e
    return de_microscope


def connect(target: Any = None, *, reason: str = ""):
    """A de_microscope-style column for *target*.

    *target* is a :class:`~de_twin.twin.DigitalTwin` or a twin :class:`~de_twin.column.Column`
    (in-process), or ``"host[:port]"`` of a DE-TEM-Channel server (a ``de-twin serve --soap``
    or a real microscope; port 5002 by default). ``None`` follows de_microscope's own
    default (``DE_TEM_HOST``, else a simulated column).
    """
    from .column import ColumnAdapter

    column = getattr(target, "column", None)
    if column is not None and not isinstance(target, str):
        target = column
    if target is not None and not isinstance(target, str):
        if hasattr(target, "stage_xy") and hasattr(target, "values"):
            return target  # already a column interface
        return ColumnAdapter(target, reason=reason or "de_twin digital-twin column")
    dm = require_de_microscope()
    from importlib import import_module

    column_mod = import_module(f"{dm.__name__}.column")
    return column_mod.connect(target)


def widget_dir():
    """The folder holding de_microscope's ES modules (``microscope.js``,
    ``stage_viewer.js``), or None when de_microscope is not installed."""
    if not have_de_microscope():
        return None
    from importlib.resources import files

    try:
        path = files("de_microscope") / "widget"
    except Exception:
        return None
    return path if (path / "microscope.js").is_file() else None


__all__ = ["INSTALL_HINT", "connect", "have_de_microscope", "require_de_microscope", "widget_dir"]
