"""DE-TEM-Channel's screen capture (``core/ScreenCapture.cpp``), over the twin's screen camera.

The channel serves the camera watching the viewing screen through three batch commands:

* ``SCREEN_VideoDevices`` -> ``"0:<name>|1:<name>|..."`` (``,`` ``;`` ``|`` in names become
  spaces), ``"pending"`` before the devices have been listed;
* ``SCREEN_Frame`` -> ``"path=<file>;width=..;height=..;ageMs=..;frames=..;device=<name>"``,
  the status written when the latest frame was captured (its ``ageMs`` is the age then);
  ``"pending"`` before the first frame, ``"error=<why>"`` after a failure;
* ``SCREEN_FrameJpeg`` -> ``"width;height;frames;ageMs;<base64 JPEG>"`` with ``ageMs`` the
  frame's age now, or ``"pending"`` / ``"error=<why>"`` while there is no frame.

Any of them keeps capture running for 30 s: nothing is captured unless a client is reading
frames, so the first request usually answers ``pending``. Captures are paced by an interval
(the channel's ``[DEScreenCapture] IntervalMs``, 500 ms by default), each one encoded as
JPEG (``JpegQuality``, 0.8) and written atomically to ``<folder>/latest.jpg``. The base64
alphabet has neither commas nor semicolons, so a frame survives the batch reply's split.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger(__name__)

#: How long one request keeps capture running (the channel's ``kRequestHoldMs``).
REQUEST_HOLD_S = 30.0


def _clean(text: str) -> str:
    """What the channel does to a device name: the batch reply's separators become spaces."""
    return "".join(" " if ch in ",;|" else ch for ch in str(text))


def encode_jpeg(image, quality: float) -> bytes:
    """``image`` (uint8 RGB or grayscale) as JPEG bytes at ``quality`` in (0, 1]."""
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=max(1, min(100, round(quality * 100))))
    return buffer.getvalue()


class ScreenCapture:
    """The channel's capture thread, taking its frames from a screen camera.

    *camera* is called for the :class:`~de_twin.screen_camera.ScreenCamera` on each capture,
    so a camera attached to the column later is picked up.
    """

    def __init__(
        self,
        camera: Callable[[], object],
        *,
        folder: str | os.PathLike | None = None,
        interval_s: float = 0.5,
        jpeg_quality: float = 0.8,
        hold_s: float = REQUEST_HOLD_S,
    ):
        self._camera = camera
        #: Where ``latest.jpg`` is written; without one, a folder of its own in the temporary
        #: directory, made on the first capture and removed by :meth:`stop`.
        self.folder = Path(folder) if folder is not None else None
        self._own_folder = folder is None
        self.interval_s = max(0.05, float(interval_s))  # the channel's 50 ms floor
        self.jpeg_quality = float(jpeg_quality)
        self.hold_s = float(hold_s)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._request_wall_s = 0.0
        self._status = "pending"
        self._device_list = ""
        self._jpeg = b""
        self._width = 0
        self._height = 0
        self._frames = 0
        self._frame_wall_s = 0.0

    # ------------------------------------------------------------ requests
    def devices(self) -> str:
        """``SCREEN_VideoDevices``."""
        self._requested()
        with self._lock:
            return self._device_list or "pending"

    def request_frame(self) -> str:
        """``SCREEN_Frame``."""
        self._requested()
        with self._lock:
            return self._status

    def frame_jpeg(self) -> str:
        """``SCREEN_FrameJpeg``."""
        self._requested()
        with self._lock:
            if not self._jpeg:
                return self._status if self._status.startswith("error=") else "pending"
            age_ms = round((time.monotonic() - self._frame_wall_s) * 1000.0)
            encoded = base64.b64encode(self._jpeg).decode("ascii")
            return f"{self._width};{self._height};{self._frames};{age_ms};{encoded}"

    def _requested(self) -> None:
        with self._lock:
            self._request_wall_s = time.monotonic()
            if self._thread is None or not self._thread.is_alive():
                self._stop.clear()
                self._thread = threading.Thread(target=self._run, name="screen-capture", daemon=True)
                self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=5.0)
        if self._own_folder and self.folder is not None:
            for name in ("latest.jpg", "latest.jpg.tmp"):
                (self.folder / name).unlink(missing_ok=True)
            try:
                self.folder.rmdir()
            except OSError:
                pass
            self.folder = None

    # ------------------------------------------------------------- capture
    def _wanted(self) -> bool:
        with self._lock:
            return time.monotonic() - self._request_wall_s < self.hold_s

    def _run(self) -> None:
        with self._lock:
            if self.folder is None:
                self.folder = Path(tempfile.mkdtemp(prefix="de_twin_screen_capture_"))
            path = self.folder / "latest.jpg"
        while not self._stop.is_set() and self._wanted():
            try:
                camera = self._camera()
                device = _clean(camera.config.device_name)
                with self._lock:
                    self._device_list = f"0:{device}"
                frame = camera.frame()
                jpeg = encode_jpeg(frame.image, self.jpeg_quality)
                self._write(path, jpeg)
            except Exception as error:
                log.exception("screen capture failed")
                with self._lock:
                    self._status = "error=" + _clean(f"{type(error).__name__}: {error}")
                self._stop.wait(1.0)
                continue
            with self._lock:
                self._jpeg = jpeg
                self._width, self._height = frame.width, frame.height
                self._frames += 1
                self._frame_wall_s = time.monotonic()
                age_ms = round((time.monotonic() - self._frame_wall_s) * 1000.0)
                self._status = (
                    f"path={path};width={frame.width};height={frame.height};"
                    f"ageMs={age_ms};frames={self._frames};device={device}"
                )
            self._stop.wait(self.interval_s)

    @staticmethod
    def _write(path: Path, data: bytes) -> None:
        """Replace ``path`` in one step, so a reader never sees half a frame. A reader holding
        it open only delays the file, as on the channel: the frame is served from memory."""
        partial = path.with_name(path.name + ".tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            partial.write_bytes(data)
            os.replace(partial, path)
        except OSError:
            log.debug("could not write %s", path, exc_info=True)
