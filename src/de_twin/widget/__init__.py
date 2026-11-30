"""widget: the digital twin's control panel, one ES module for every host.

``twin_panel.js`` changes the sample, designs one, loads a dataset and drives the
microscope. It is a plain ES module (no build step) and it is the shared contract:

* **Standalone**: ``de-twin gui`` (or ``de-twin serve --control --gui``) serves it from the
  control face at ``/ui/`` and opens a browser.
* **Jupyter**: :class:`TwinPanel` (anywidget; ``pip install 'de-twin[gui]'``).
* **de-shell apps** (Ground Crew, Autopilot): import ``createTwinPanel`` from
  :func:`js_dir` and answer its messages with
  :func:`de_twin.faces.control.handle_message` (see :mod:`de_twin.shell_actions`).

Imported lazily, because anywidget is optional: ``import de_twin.widget`` never fails, and
only asking for :class:`TwinPanel` needs it.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["TwinPanel", "js_dir", "panel_js"]


def js_dir() -> Path:
    """The folder holding ``twin_panel.js``, ``twin_panel.d.ts`` and ``index.html``."""
    return Path(__file__).resolve().parent


def panel_js() -> str:
    """The panel's ES module source."""
    return (js_dir() / "twin_panel.js").read_text(encoding="utf-8")


def __getattr__(name: str):
    if name == "TwinPanel":
        from .panel_widget import TwinPanel

        return TwinPanel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)


