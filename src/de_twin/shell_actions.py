"""de-shell staged actions for the twin control panel (Ground Crew, Autopilot, ...).

A de-shell app mounts ``createTwinPanel`` (``de_twin/widget/twin_panel.js``) in its
renderer with an ``rpcTransport`` whose ``send`` dispatches the staged action
``twin_call``; this module answers it with the same router the HTTP control face uses
(:func:`de_twin.faces.control.handle_message`) and emits the reply as a
``{"type": "twin_reply", ...}`` protocol message for the renderer to ``receive``.

Wire it in the app, once at import::

    from de_twin.shell_actions import register
    register()

and in the renderer::

    import { createTwinPanel, rpcTransport } from '<de_twin js_dir>/twin_panel.js'
    const t = rpcTransport((msg) => shell.action('twin_call', msg))
    shell.on('twin_reply', (m) => t.receive(m.reply))
    createTwinPanel(el, { transport: t, vendorBase: '<de_microscope widget dir>/' })

The twin is the session's own (``session.twin``, an app that hosts one in-process) or one
reached over the network (``twin_open`` with ``{"url": "127.0.0.1:5010"}``): the panel
cannot tell the difference. de-shell stays free of domain code; everything here is
de_twin's.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

log = logging.getLogger(__name__)

TABLE = {
    "twin_open": "de_twin.shell_actions.twin_open",
    "twin_call": "de_twin.shell_actions.twin_call",
    "twin_close": "de_twin.shell_actions.twin_close",
}


def register() -> None:
    """Add the twin's staged actions to de-shell's registry."""
    from de_shell.actions.registry import register_staged_table

    register_staged_table(TABLE)


class _Remote:
    """A controller that forwards to a control face over HTTP (``twin_open`` with a url)."""

    def __init__(self, url: str):
        from .control import TwinControl

        self.client = TwinControl(url)

    def handle_message(self, msg: dict) -> dict:
        import urllib.error

        method = str(msg.get("method", "GET"))
        path = str(msg.get("path", "/"))
        body = msg.get("body")
        try:
            if path.endswith((".png", ".yaml")):
                import base64

                raw, headers = self.client._call(method, path, None, raw=True)
                ctype = headers.get("Content-Type", "application/octet-stream")
                return {
                    "id": msg.get("id"),
                    "status": 200,
                    "ok": True,
                    "headers": headers,
                    "data_url": f"data:{ctype};base64," + base64.b64encode(raw).decode(),
                }
            data = self.client._call(method, path, body if method != "GET" else None)
            return {"id": msg.get("id"), "status": 200, "ok": True, "data": data}
        except Exception as e:  # ControlError carries the status
            status = getattr(e, "status", 502 if isinstance(e, urllib.error.URLError) else 500)
            detail = getattr(e, "detail", None) or {"error": str(e)}
            return {"id": msg.get("id"), "status": status, "ok": False, "data": detail}


def _controller(session) -> Any:
    ctl = getattr(session, "_twin_controller", None)
    if ctl is None:
        twin = getattr(session, "twin", None)
        if twin is None:
            raise RuntimeError("no twin: call twin_open with a url, or give the session a .twin")
        from .faces.control import TwinController

        ctl = TwinController(twin)
        session._twin_controller = ctl
    return ctl


def twin_open(session, plot, payload: dict | None) -> None:
    """``{"url": "host:port"}`` points the panel at a served twin; without it, at
    ``session.twin``. ``{"microscope": "host:port"}`` drives that DE-TEM-Channel instead."""
    payload = payload or {}
    if payload.get("url"):
        session._twin_controller = _Remote(str(payload["url"]))
    else:
        from .faces.control import TwinController

        twin = getattr(session, "twin", None)
        if twin is None:
            raise RuntimeError("no twin in this session: pass {'url': 'host:port'}")
        session._twin_controller = TwinController(twin, microscope=payload.get("microscope"))


def twin_call(session, plot, payload: dict | None) -> None:
    """Answer one panel request (a TwinRequest) with a ``twin_reply`` message."""
    from de_shell.ipc import emit

    msg = dict(payload or {})

    def run():
        try:
            ctl = _controller(session)
            if isinstance(ctl, _Remote):
                reply = ctl.handle_message(msg)
            else:
                from .faces.control import handle_message

                reply = handle_message(ctl, msg)
        except Exception as e:
            log.exception("twin_call failed")
            reply = {"id": msg.get("id"), "status": 500, "ok": False, "data": {"error": str(e)}}
        emit({"type": "twin_reply", "reply": reply})

    threading.Thread(target=run, name="twin-call", daemon=True).start()


def twin_close(session, plot, payload: dict | None) -> None:
    session._twin_controller = None


__all__ = ["TABLE", "register", "twin_call", "twin_close", "twin_open"]
