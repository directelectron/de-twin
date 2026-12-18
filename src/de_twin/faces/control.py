"""The control face: change a running twin's sample, data and microscope over HTTP/JSON.

``de-twin serve --control [PORT]`` (default 5010) runs this next to the other faces, so a
twin that feeds DE-Server/DE-MC (``--shm``), a deapi client (``--deapi``) or SerialEM
(``--soap``) can be re-pointed while it runs: another specimen, a specimen file, a recorded
dataset, an option change, a stage move. The twin control panel (``de-twin gui``,
:mod:`de_twin.widget`) is a page over these routes, and :class:`de_twin.control.TwinControl`
is the Python client.

Routes (JSON in and out unless noted):

=========================  ===============================================================
``GET  /api/state``        what the twin serves now: specimen (config), recording, camera,
                           stage, column summary
``GET  /api/catalogue``    presets, calibration standards, patterns, preparations, holders,
                           films, materials and every option's schema
``POST /api/specimen``     ``{"name": ...}`` (preset/standard/pattern/file path) or
                           ``{"config": {...}}`` (specimen-file data); optional ``seed``,
                           ``start`` (default true: move the stage onto the new specimen)
``PATCH /api/specimen``    ``{"options": {...}}``: live option change
``POST /api/specimen/save`` ``{"path": "x.yaml"}``: save the current specimen as a file
``GET  /api/specimen.yaml`` the current specimen as a YAML file (text)
``POST /api/recording``    ``{"path": ..., "side": N?}``: replay a dataset (409 +
                           ``side_needed`` when the files do not give the scan side)
``DELETE /api/recording``  back to the rendered specimen
``GET  /api/overview.png`` the whole holder, stage coordinates (``?size=``, ``?name=``)
``GET  /api/features``     navigable features, in stage coordinates
``GET  /api/column``       the column's values (de_microscope ``values()``)
``POST /api/column``       ``{"prop": ..., "value": ...}`` / ``{"prop", "delta"}`` /
                           ``{"action": "stop"}``: a de_microscope control message
``POST /api/stage``        ``{"x": µm, "y": µm}`` and/or ``{"alpha": deg}``
``GET  /api/snap.png``     one camera image now (``?exposure=``, ``?size=``)
``GET  /api/files``        ``?dir=``: list a folder (the panel's file picker)
``GET  /ui/...``           the control panel; ``/vendor/de_microscope/...`` its viewers
=========================  ===============================================================

The column routes go through de_microscope's column interface
(:func:`de_twin.microscope.connect`), so the panel drives the twin exactly as it would a
real microscope. The server binds 127.0.0.1 by default: it can list folders and load files,
so expose it beyond the machine only on a trusted network.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import mimetypes
import os
import struct
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files as resource_files
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_PORT = 5010
_RECORDING_SUFFIXES = (".mrc", ".up1", ".up2")
_MAP_SUFFIXES = (".png", ".tif", ".tiff", ".npy", ".npz", ".mrc")
_SPECIMEN_SUFFIXES = (".yaml", ".yml", ".json")


class ApiError(Exception):
    def __init__(self, status: int, message: str, **extra):
        super().__init__(message)
        self.status = int(status)
        self.extra = extra


# -- images -----------------------------------------------------------------------------------
def png_bytes(image: np.ndarray, *, lo: float | None = None, hi: float | None = None) -> bytes:
    """An 8-bit grey PNG of *image* (contrast stretched to 0.5-99.5 % unless lo/hi given)."""
    a = np.asarray(image, np.float64)
    finite = a[np.isfinite(a)]
    if lo is None or hi is None:
        if finite.size:
            plo, phi = np.percentile(finite, [0.5, 99.5])
        else:
            plo, phi = 0.0, 1.0
        lo = plo if lo is None else lo
        hi = phi if hi is None else hi
    span = (hi - lo) or 1.0
    g = np.clip((np.nan_to_num(a, nan=lo) - lo) / span * 255.0, 0, 255).astype(np.uint8)
    h, w = g.shape
    raw = b"".join(b"\x00" + g[r].tobytes() for r in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


def _bin_to(image: np.ndarray, size: int) -> np.ndarray:
    """Mean-bin *image* so its longer side is at most *size*."""
    h, w = image.shape
    k = max(1, math.ceil(max(h, w) / max(size, 1)))
    if k == 1:
        return image
    h2, w2 = h // k * k, w // k * k
    return image[:h2, :w2].reshape(h2 // k, k, w2 // k, k).mean(axis=(1, 3))


# -- the twin-side logic ----------------------------------------------------------------------
class TwinController:
    """The operations behind the routes, on one twin (usable without HTTP)."""

    def __init__(self, twin, *, microscope: str | None = None):
        from ..microscope import connect

        self.twin = twin
        self.lock = threading.RLock()
        self._column = connect(microscope if microscope else twin)
        self._overview_cache: dict[tuple, tuple[bytes, list]] = {}

    @property
    def column(self):
        return self._column

    # -- state ----------------------------------------------------------------------------------
    def _config(self):
        return getattr(self.twin.specimen, "config", None)

    def specimen_state(self) -> dict:
        cfg = self._config()
        sp = self.twin.specimen
        out: dict[str, Any] = {"kind": type(sp).__name__}
        if cfg is not None and hasattr(cfg, "to_dict"):
            out["config"] = cfg.to_dict()
            out["name"] = cfg.name
        else:
            out["name"] = getattr(getattr(sp, "config", None), "name", type(sp).__name__)
        bounds = getattr(sp, "bounds_um", None)
        if callable(bounds):
            x0, y0, x1, y1 = bounds()
            out["bounds_um"] = [x0, y0, x1, y1]
        return out

    def state(self) -> dict:
        twin = self.twin
        replay = twin.recording
        rec = None
        if replay is not None:
            rec = getattr(getattr(replay, "recording", None), "describe", dict)()
        col = self.column
        try:
            x, y = col.stage_xy()
        except Exception:
            x = y = None
        try:
            alpha = col.tilt()
        except Exception:
            alpha = None
        return {
            "specimen": self.specimen_state(),
            "recording": rec,
            "source": "recording" if rec else "specimen",
            "camera": twin.detector.model.name,
            "stage": {"x": x, "y": y, "alpha": alpha},
            "column": {
                "real": bool(getattr(col, "real", False)),
                "host": getattr(col, "host", ""),
                "reason": getattr(col, "reason", ""),
            },
            "seed": twin.seed,
        }

    def catalogue(self) -> dict:
        from ..detector import CAMERAS
        from ..specimen import (
            CALIBRATION_STANDARDS,
            FILMS,
            HOLDERS,
            PATTERNS,
            PRESETS,
            SpecimenOptions,
            material_names,
            preparations,
        )
        from ..specimen.bulk import BULK_PRESETS
        from ..specimen.io import relevant_options
        from ..specimen.standards import PRODUCTS

        def entry(name, cfg, group):
            return {"name": name, "group": group, "config": cfg.to_dict()}

        items = [entry(n, c, "Presets") for n, c in PRESETS.items()]
        for n, c in CALIBRATION_STANDARDS.items():
            e = entry(n, c, "Calibration standards")
            prod = PRODUCTS.get(str(c.options.get("standard")))
            if prod is not None:
                e.update(family=prod.family, description=prod.description, use=prod.use)
            items.append(e)
        items += [entry(n, c, "Test patterns") for n, c in PATTERNS.items()]
        items += [{"name": n, "group": "Bulk (EBSD)", "config": None} for n in BULK_PRESETS]
        return {
            "specimens": items,
            "preparations": {k: v.to_dict() for k, v in preparations().items()},
            "holders": list(HOLDERS),
            "films": list(FILMS),
            "materials": material_names(),
            "options": _jsonable(SpecimenOptions.describe()),
            "cameras": list(CAMERAS),
            "relevant_options": {
                f"{prep}|{holder}": relevant_options(prep, holder)
                for prep in preparations()
                for holder in HOLDERS
            },
        }

    # -- sample ---------------------------------------------------------------------------------
    def set_specimen(self, body: dict) -> dict:
        from ..specimen.io import SpecimenFileError, config_from_dict

        seed = body.get("seed")
        start = bool(body.get("start", True))
        try:
            if body.get("config") is not None:
                spec = config_from_dict(dict(body["config"]), base_dir=body.get("base_dir"))
            elif body.get("name"):
                spec = str(body["name"])
            else:
                raise ApiError(400, "give 'name' (a preset, standard, pattern or file) or 'config'")
            with self.lock:
                self.twin.set_specimen(spec, start=start, seed=None if seed is None else int(seed))

        except (KeyError, ValueError, FileNotFoundError, SpecimenFileError) as e:
            raise ApiError(400, str(e.args[0] if e.args else e)) from None
        self._overview_cache = {k: v for k, v in self._overview_cache.items() if k[0] != "current"}
        return self.state()

    def set_options(self, body: dict) -> dict:
        options = body.get("options") or {}
        if not isinstance(options, dict):
            raise ApiError(400, "'options' must be an object")
        sp = self.twin.specimen
        if not hasattr(sp, "set_options"):
            raise ApiError(409, f"{type(sp).__name__} has no live options")
        try:
            with self.twin.lock:
                sp.set_options(**options)
        except (KeyError, ValueError) as e:
            raise ApiError(400, str(e.args[0] if e.args else e)) from None
        self._overview_cache = {k: v for k, v in self._overview_cache.items() if k[0] != "current"}
        return self.state()

    def save_specimen(self, body: dict) -> dict:
        cfg = self._config()
        if cfg is None or not hasattr(cfg, "to_file"):
            raise ApiError(409, "the current specimen cannot be saved as a specimen file")
        path = str(body.get("path") or "")
        if not path.lower().endswith(_SPECIMEN_SUFFIXES):
            raise ApiError(400, f"save to a {'/'.join(_SPECIMEN_SUFFIXES)} path")
        p = Path(os.path.expanduser(path))
        if body.get("name"):
            cfg = cfg.copy()
            cfg.name = str(body["name"])
        cfg.to_file(p)
        return {"path": str(p.resolve())}

    def specimen_yaml(self) -> str:
        from ..specimen.io import FORMAT_VERSION, to_yaml

        cfg = self._config()
        if cfg is None:
            raise ApiError(409, "the current specimen is not a specimen config")
        return to_yaml({"version": FORMAT_VERSION, **cfg.to_dict()})

    # -- data -----------------------------------------------------------------------------------
    def load_recording(self, body: dict) -> dict:
        from ..recording import SideNeeded

        path = str(body.get("path") or "")
        if not path:
            raise ApiError(400, "give the recording's 'path'")
        side = body.get("side")
        try:
            self.twin.load_recording(os.path.expanduser(path), side=None if side in (None, "") else int(side))
        except SideNeeded as e:
            raise ApiError(409, str(e), side_needed=True) from None
        except (OSError, ValueError) as e:
            raise ApiError(400, str(e)) from None
        return self.state()

    def unload_recording(self) -> dict:
        self.twin.unload_recording()
        return self.state()

    # -- pictures ------------------------------------------------------------------------------
    def overview(self, size: int = 512, name: str | None = None) -> tuple[bytes, list]:
        """(PNG, stage extent [x0, x1, y0, y1]) of the whole holder.

        The image is laid out in *stage* coordinates (the stage moves the specimen the other
        way: stage = -specimen), so it drops straight under de_microscope's stage viewer.
        """
        size = int(min(max(size, 64), 2048))
        key = ("current", size) if not name else ("named", name, size)
        hit = self._overview_cache.get(key)
        if hit is not None:
            return hit
        if name:
            from ..specimen import Specimen, from_name

            sp = Specimen(from_name(name))
        else:
            sp = self.twin.specimen
        if not hasattr(sp, "overview"):
            raise ApiError(409, f"{type(sp).__name__} has no overview")
        x0, y0, x1, y1 = sp.bounds_um()
        with self.twin.lock if not name else _nolock():
            img = np.asarray(sp.overview((size, size)), np.float64)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        half = 0.5 * max(x1 - x0, y1 - y0) * 1.05
        world = (cx - half, cx + half, cy - half, cy + half)
        # rows run with +y world (= -y stage: the viewer's top row is stage max y, world min y);
        # columns run with +x world, so flip them for stage x = -world x.
        img = img[:, ::-1]
        extent = [-world[1], -world[0], -world[3], -world[2]]
        png = png_bytes(img, lo=0.0, hi=float(np.percentile(img, 99.5)) or 1.0)
        out = (png, extent)
        if len(self._overview_cache) > 64:
            self._overview_cache.clear()
        self._overview_cache[key] = out
        return out

    def features(self, limit: int = 200) -> list[dict]:
        sp = self.twin.specimen
        feats = getattr(sp, "features", None)
        if not callable(feats):
            return []
        out = []
        for i, f in enumerate(feats()[:limit]):
            x, y = f.center_um
            out.append(
                {
                    "name": f.label or f.kind or f"feature {i + 1}",
                    "x": -float(x),
                    "y": -float(y),
                    "radius_um": float(f.radius_um),
                    "kind": f.kind,
                    "weight": int(f.weight),
                }
            )
        return out

    def snap(self, exposure: float = 0.1, size: int = 512) -> bytes:
        with self.lock:
            frame = np.asarray(self.twin.snap(max(float(exposure), 1e-3)), np.float64)
        return png_bytes(_bin_to(frame, size))

    # -- microscope ----------------------------------------------------------------------------
    def column_values(self) -> dict:
        col = self.column
        values = _jsonable(col.values())
        try:
            x, y = col.stage_xy()
            values.setdefault("StageX", x)
            values.setdefault("StageY", y)
        except Exception:
            pass
        return {
            "values": values,
            "real": bool(getattr(col, "real", False)),
            "host": getattr(col, "host", ""),
            "reason": getattr(col, "reason", ""),
        }

    def column_control(self, body: dict) -> dict:
        col = self.column
        try:
            if body.get("action") == "stop":
                col.stop()
            elif body.get("action"):
                raise ApiError(400, f"unknown action {body['action']!r}")
            else:
                prop = str(body.get("prop") or "")
                if not prop:
                    raise ApiError(400, "give 'prop' and 'value' (or 'delta'), or an 'action'")
                if "delta" in body and body["delta"] is not None:
                    cur = col.get(prop)
                    d = body["delta"]
                    if isinstance(d, (list, tuple)):
                        cur = list(cur or [0.0] * len(d))
                        value = [float(c) + float(x) for c, x in zip(cur, d)]
                    else:
                        value = float(cur or 0.0) + float(d)
                else:
                    value = body.get("value")
                col.set(prop, value)
        except ApiError:
            raise
        except (KeyError, ValueError, TypeError) as e:
            if _refused(e):
                raise ApiError(409, str(e)) from None
            raise ApiError(400, str(e.args[0] if e.args else e)) from None
        except Exception as e:  # ColumnRefused and friends: the operator's message
            raise ApiError(409, str(e)) from None
        return self.column_values()

    def stage(self, body: dict) -> dict:
        col = self.column
        try:
            if body.get("x") is not None or body.get("y") is not None:
                x0, y0 = col.stage_xy()
                x = x0 if body.get("x") is None else float(body["x"])
                y = y0 if body.get("y") is None else float(body["y"])
                col.move_stage(x, y)
            if body.get("alpha") is not None:
                col.tilt_to(float(body["alpha"]))
        except (ValueError, TypeError) as e:
            if _refused(e):
                raise ApiError(409, str(e)) from None
            raise ApiError(400, str(e)) from None
        except Exception as e:
            raise ApiError(409, str(e)) from None
        return self.column_values()

    # -- files ---------------------------------------------------------------------------------
    @staticmethod
    def list_files(folder: str | None) -> dict:
        p = Path(os.path.expanduser(folder or os.getcwd())).resolve()
        if p.is_file():
            p = p.parent
        if not p.is_dir():
            raise ApiError(404, f"{p} is not a folder")
        entries = []
        try:
            children = sorted(p.iterdir(), key=lambda c: (not c.is_dir(), c.name.lower()))
        except PermissionError as e:
            raise ApiError(403, str(e)) from None
        for c in children[:2000]:
            if c.name.startswith("."):
                continue
            try:
                is_dir = c.is_dir()
                kind = "folder" if is_dir else _file_kind(c.name)
                if not is_dir and kind is None:
                    continue
                entries.append(
                    {
                        "name": c.name,
                        "path": str(c),
                        "kind": kind,
                        "run_folder": is_dir and (c / "dataset.json").exists(),
                    }
                )
            except OSError:
                continue
        return {"dir": str(p), "parent": str(p.parent) if p.parent != p else None, "entries": entries}


def _refused(e: BaseException) -> bool:
    """A column (the twin's or de_microscope's) refusing an unsafe or out-of-range request."""
    return any(c.__name__ == "ColumnRefused" for c in type(e).__mro__)


def _file_kind(name: str) -> str | None:
    n = name.lower()
    if n.endswith(_SPECIMEN_SUFFIXES):
        return "specimen"
    if n.endswith(_RECORDING_SUFFIXES):
        return "recording" if not n.endswith(".mrc") else "mrc"
    if n.endswith(_MAP_SUFFIXES) or n.endswith(".cif"):
        return "image" if not n.endswith(".cif") else "cif"
    if n.endswith(".py"):
        return "plugin"
    return None


class _nolock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    return str(obj)


# -- routing (one table, three transports: HTTP, Jupyter, de-shell) --------------------------
class Response:
    """What a route answers: a status and JSON data, or raw bytes with a content type."""

    __slots__ = ("body", "ctype", "data", "headers", "status")

    def __init__(
        self,
        status=200,
        data=None,
        body: bytes | None = None,
        ctype="application/json",
        headers: dict | None = None,
    ):
        self.status, self.data, self.body, self.ctype = int(status), data, body, ctype
        self.headers = dict(headers or {})

    def to_message(self) -> dict:
        """The response as one JSON-able message (binary as a data URL) for RPC transports."""
        out: dict[str, Any] = {"status": self.status, "ok": self.status < 400}
        if self.body is not None:
            out["data_url"] = f"data:{self.ctype};base64," + base64.b64encode(self.body).decode()
            out["headers"] = self.headers
        else:
            out["data"] = _jsonable(self.data)
        return out


def _ui_root():
    return resource_files("de_twin") / "widget"


def _static(root, rel: str) -> Response:
    parts = [p for p in rel.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise ApiError(404, "not found")
    node = root
    for p in parts:
        node = node / p
    if not node.is_file():
        raise ApiError(404, f"{rel} not found")
    ctype = (
        "text/javascript"
        if parts[-1].endswith(".js")
        else (mimetypes.guess_type(parts[-1])[0] or "application/octet-stream")
    )
    return Response(body=node.read_bytes(), ctype=ctype)


def handle(
    c: TwinController, method: str, path: str, query: dict | None = None, body: dict | None = None
) -> Response:
    """Route one request to the controller. Errors come back as a Response, never raise."""
    method = method.upper()
    q = dict(query or {})
    body = dict(body or {})
    path = path.rstrip("/") or "/"
    try:
        if method in ("GET", "HEAD"):
            if path in ("/", "/ui"):
                return Response(302, body=b"", ctype="text/plain", headers={"Location": "/ui/index.html"})
            if path.startswith("/ui/"):
                return _static(_ui_root(), path[len("/ui/") :])
            if path.startswith("/vendor/de_microscope/"):
                from ..microscope import widget_dir

                root = widget_dir()
                if root is None:
                    raise ApiError(404, "de_microscope is not installed")
                return _static(root, path[len("/vendor/de_microscope/") :])
            if path == "/api/state":
                return Response(data=c.state())
            if path == "/api/catalogue":
                return Response(data=c.catalogue())
            if path == "/api/specimen.yaml":
                return Response(
                    body=c.specimen_yaml().encode(),
                    ctype="text/yaml; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="specimen.yaml"'},
                )
            if path == "/api/overview.png":
                png, extent = c.overview(int(q.get("size", 512)), q.get("name") or None)
                return Response(body=png, ctype="image/png", headers={"X-Stage-Extent": json.dumps(extent)})
            if path == "/api/overview":
                _, extent = c.overview(int(q.get("size", 512)), q.get("name") or None)
                return Response(data={"extent": extent})
            if path == "/api/features":
                return Response(data={"features": c.features(int(q.get("limit", 200)))})
            if path == "/api/column":
                return Response(data=c.column_values())
            if path == "/api/snap.png":
                return Response(
                    body=c.snap(float(q.get("exposure", 0.1)), int(q.get("size", 512))), ctype="image/png"
                )
            if path == "/api/files":
                return Response(data=c.list_files(q.get("dir")))
        elif method == "POST":
            if path == "/api/specimen":
                return Response(data=c.set_specimen(body))
            if path == "/api/specimen/save":
                return Response(data=c.save_specimen(body))
            if path == "/api/recording":
                return Response(data=c.load_recording(body))
            if path == "/api/column":
                return Response(data=c.column_control(body))
            if path == "/api/stage":
                return Response(data=c.stage(body))
        elif method == "PATCH" and path == "/api/specimen":
            return Response(data=c.set_options(body))
        elif method == "DELETE" and path == "/api/recording":
            return Response(data=c.unload_recording())
        raise ApiError(404, f"no route {method} {path}")
    except ApiError as e:
        return Response(e.status, data={"error": str(e), **e.extra})
    except Exception as e:  # a bug: say so instead of hanging up
        log.exception("control face: %s %s failed", method, path)
        return Response(500, data={"error": f"{type(e).__name__}: {e}"})


def handle_message(c: TwinController, msg: dict) -> dict:
    """RPC form of :func:`handle`: ``{"id", "method", "path", "query"?, "body"?}`` in,
    ``{"id", "status", "ok", "data" | "data_url"}`` out. Used by the Jupyter widget and by
    de-shell apps, which have a message channel instead of HTTP."""
    url = urlparse(str(msg.get("path", "/")))
    query = {k: v[-1] for k, v in parse_qs(url.query).items()}
    query.update(msg.get("query") or {})
    out = handle(c, str(msg.get("method", "GET")), url.path, query, msg.get("body"))
    return {"id": msg.get("id"), **out.to_message()}


# -- HTTP --------------------------------------------------------------------------------------
class _Handler(BaseHTTPRequestHandler):
    server_version = "de-twin-control/1"
    controller: TwinController  # set on the subclass

    def log_message(self, fmt, *args):  # route through logging, quietly
        log.debug("%s - %s", self.address_string(), fmt % args)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        try:
            data = json.loads(self.rfile.read(n).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ApiError(400, f"body is not JSON: {e}") from None
        if not isinstance(data, dict):
            raise ApiError(400, "body must be a JSON object")
        return data

    def _dispatch(self, method: str) -> None:
        url = urlparse(self.path)
        q = {k: v[-1] for k, v in parse_qs(url.query).items()}
        try:
            body = self._body() if method in ("POST", "PATCH", "DELETE") else {}
            r = handle(self.controller, method, url.path, q, body)
        except ApiError as e:
            r = Response(e.status, data={"error": str(e)})
        payload = r.body if r.body is not None else json.dumps(_jsonable(r.data)).encode()
        self.send_response(r.status)
        self.send_header("Content-Type", r.ctype)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        for k, v in r.headers.items():
            self.send_header(k, v)
        self.end_headers()
        if method != "HEAD":
            self.wfile.write(payload)

    def do_GET(self):
        self._dispatch("GET")

    def do_HEAD(self):
        self._dispatch("HEAD")

    def do_POST(self):
        self._dispatch("POST")

    def do_PATCH(self):
        self._dispatch("PATCH")

    def do_DELETE(self):
        self._dispatch("DELETE")


class ControlServer:
    """Serve :class:`TwinController` over HTTP. ``port=0`` picks a free port (see ``.port``)."""

    def __init__(
        self, twin, *, host: str = "127.0.0.1", port: int = DEFAULT_PORT, microscope: str | None = None
    ):
        self.controller = TwinController(twin, microscope=microscope)
        handler = type("Handler", (_Handler,), {"controller": self.controller})
        self.httpd = ThreadingHTTPServer((host, int(port)), handler)
        self.httpd.daemon_threads = True
        self.host = host
        self.port = int(self.httpd.server_address[1])
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host = "127.0.0.1" if self.host in ("0.0.0.0", "") else self.host
        return f"http://{host}:{self.port}"

    def start(self) -> ControlServer:
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="de-twin-control", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def __enter__(self) -> ControlServer:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


__all__ = [
    "DEFAULT_PORT",
    "ApiError",
    "ControlServer",
    "Response",
    "TwinController",
    "handle",
    "handle_message",
    "png_bytes",
]
