"""TwinPanel: the control panel as a Jupyter widget (anywidget)."""

from __future__ import annotations

import threading
from typing import Any

try:
    import anywidget
    import traitlets
except ImportError as e:  # pragma: no cover - optional dependency
    raise ImportError("the Jupyter control panel needs anywidget: pip install 'de-twin[gui]'") from e

from . import js_dir


class TwinPanel(anywidget.AnyWidget):
    """Change the sample, load data and drive the microscope of *twin*, in a notebook.

    *twin* is a :class:`~de_twin.twin.DigitalTwin` in this kernel. Pass ``microscope=
    "host:port"`` to drive a DE-TEM-Channel (another twin's SOAP face, or a real column)
    through de_microscope instead of the twin's own column::

        from de_twin import DigitalTwin
        from de_twin.widget import TwinPanel

        twin = DigitalTwin("Ted Pella 607")
        TwinPanel(twin)
    """

    _esm = js_dir() / "twin_panel.js"
    theme = traitlets.Unicode("light").tag(sync=True)
    vendor_base = traitlets.Unicode("").tag(sync=True)

    def __init__(self, twin, *, microscope: str | None = None, theme: str = "light", **kw: Any):
        from ..faces.control import TwinController

        super().__init__(theme=theme, **kw)
        self.controller = TwinController(twin, microscope=microscope)
        self.on_msg(self._on_msg)

    def _on_msg(self, _widget, content, _buffers) -> None:
        msg = (content or {}).get("twin_rpc")
        if not isinstance(msg, dict):
            return
        # Renders and stage moves take a while: answer off the kernel's message thread, so
        # the notebook stays responsive and replies arrive as they finish.
        threading.Thread(target=self._answer, args=(msg,), daemon=True).start()

    def _answer(self, msg: dict) -> None:
        from ..faces.control import handle_message

        self.send({"twin_reply": handle_message(self.controller, msg)})
