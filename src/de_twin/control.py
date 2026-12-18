"""Python client for a running twin's control face (``de-twin serve --control``).

::

    from de_twin.control import TwinControl

    tc = TwinControl()                          # 127.0.0.1:5010
    tc.set_specimen("Ted Pella 607")            # a preset, standard, pattern or .yaml file
    tc.set_options(particle_density_per_um2=50)
    tc.load_recording(r"D:/data/run_0042")      # replay a dataset instead
    tc.unload_recording()
    tc.move_stage(12.0, -3.5)                   # µm (through de_microscope's column)
    tc.set("Magnification", 50000)
    print(tc.state()["specimen"]["name"])

Standard library only, so a test harness or an automation script can use it from any
Python environment. :class:`TwinControl` also accepts a local
:class:`~de_twin.twin.DigitalTwin` (``TwinControl(twin)``) and then calls it directly,
so the same script runs against an in-process twin or a served one.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


class ControlError(RuntimeError):
    """The control face refused a request; ``status`` and ``detail`` say why."""

    def __init__(self, status: int, message: str, detail: dict | None = None):
        super().__init__(message)
        self.status = status
        self.detail = detail or {}

    @property
    def side_needed(self) -> bool:
        return bool(self.detail.get("side_needed"))


class TwinControl:
    """A twin's sample, data and microscope, over HTTP or in-process."""

    def __init__(self, target: Any = "127.0.0.1:5010", *, timeout: float = 120.0):
        self.timeout = float(timeout)
        self._local = None
        if isinstance(target, str):
            t = target if "://" in target else f"http://{target}"
            if t.count(":") < 2:
                t += ":5010"
            self.url = t.rstrip("/")
        else:
            from .faces.control import TwinController

            self._local = (
                target
                if hasattr(target, "set_specimen") and hasattr(target, "catalogue")
                else TwinController(target)
            )
            self.url = ""

    # -- transport -----------------------------------------------------------------------------
    def _call(self, method: str, path: str, body: dict | None = None, raw: bool = False):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                payload = r.read()
                return (payload, dict(r.headers)) if raw else json.loads(payload or b"{}")
        except urllib.error.HTTPError as e:
            try:
                detail = json.loads(e.read() or b"{}")
            except ValueError:
                detail = {}
            raise ControlError(e.code, detail.get("error", str(e)), detail) from None

    def _local_call(self, fn, *args):
        from .faces.control import ApiError

        try:
            return fn(*args)
        except ApiError as e:
            raise ControlError(e.status, str(e), {"error": str(e), **e.extra}) from None

    # -- what is served ------------------------------------------------------------------------
    def state(self) -> dict:
        if self._local:
            return self._local_call(self._local.state)
        return self._call("GET", "/api/state")

    def catalogue(self) -> dict:
        if self._local:
            return self._local_call(self._local.catalogue)
        return self._call("GET", "/api/catalogue")

    # -- the sample ----------------------------------------------------------------------------
    def set_specimen(self, specimen: Any, *, seed: int | None = None, start: bool = True) -> dict:
        """*specimen*: a preset/standard/pattern name, a specimen-file path, or a dict of
        specimen-file data (or a ``SpecimenConfig``)."""
        body: dict[str, Any] = {"start": start}
        if seed is not None:
            body["seed"] = int(seed)
        if hasattr(specimen, "to_dict"):
            specimen = specimen.to_dict()
        if isinstance(specimen, dict):
            body["config"] = specimen
        else:
            s = os.fspath(specimen)
            body["name"] = os.path.abspath(s) if os.path.exists(s) else s
        if self._local:
            return self._local_call(self._local.set_specimen, body)
        return self._call("POST", "/api/specimen", body)

    def set_options(self, **options) -> dict:
        body = {"options": options}
        if self._local:
            return self._local_call(self._local.set_options, body)
        return self._call("PATCH", "/api/specimen", body)

    def save_specimen(self, path: str | os.PathLike, name: str | None = None) -> str:
        body = {"path": os.path.abspath(os.fspath(path))}
        if name:
            body["name"] = name
        out = (
            self._local_call(self._local.save_specimen, body)
            if self._local
            else self._call("POST", "/api/specimen/save", body)
        )
        return out["path"]

    # -- data ----------------------------------------------------------------------------------
    def load_recording(self, path: str | os.PathLike, side: int | None = None) -> dict:
        body = {"path": os.path.abspath(os.fspath(path))}
        if side is not None:
            body["side"] = int(side)
        if self._local:
            return self._local_call(self._local.load_recording, body)
        return self._call("POST", "/api/recording", body)

    def unload_recording(self) -> dict:
        if self._local:
            return self._local_call(self._local.unload_recording)
        return self._call("DELETE", "/api/recording")

    # -- the microscope (de_microscope's column interface on the server) -----------------------
    def values(self) -> dict:
        out = self._local_call(self._local.column_values) if self._local else self._call("GET", "/api/column")
        return out["values"]

    def get(self, prop: str) -> Any:
        return self.values().get(prop)

    def set(self, prop: str, value: Any) -> dict:
        body = {"prop": prop, "value": value}
        if self._local:
            return self._local_call(self._local.column_control, body)
        return self._call("POST", "/api/column", body)

    def move_stage(
        self, x: float | None = None, y: float | None = None, *, alpha: float | None = None
    ) -> dict:
        body = {"x": x, "y": y, "alpha": alpha}
        if self._local:
            return self._local_call(self._local.stage, body)
        return self._call("POST", "/api/stage", body)

    def stage_xy(self) -> tuple[float, float]:
        v = self.values()
        return float(v.get("StageX", 0.0)), float(v.get("StageY", 0.0))

    def features(self) -> list[dict]:
        """Navigable features (particle clusters, lamellae, ...), in stage coordinates."""
        if self._local:
            return self._local.features()
        return self._call("GET", "/api/features")["features"]

    def go_to(self, feature: dict | int) -> dict:
        """Move the stage onto a feature (a :meth:`features` entry or its index)."""
        f = self.features()[feature] if isinstance(feature, int) else feature
        return self.move_stage(f["x"], f["y"])

    # -- pictures ------------------------------------------------------------------------------
    def overview_png(self, size: int = 512) -> tuple[bytes, list]:
        if self._local:
            return self._local.overview(size)
        png, headers = self._call("GET", f"/api/overview.png?size={int(size)}", raw=True)
        return png, json.loads(headers.get("X-Stage-Extent", "null"))

    def snap_png(self, exposure: float = 0.1, size: int = 512) -> bytes:
        if self._local:
            return self._local.snap(exposure, size)
        return self._call("GET", f"/api/snap.png?exposure={float(exposure)}&size={int(size)}", raw=True)[0]


__all__ = ["ControlError", "TwinControl"]
