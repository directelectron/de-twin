"""One deapi acquisition: frames rendered on a background thread, and image conversion for the wire."""

from __future__ import annotations

import contextlib
import itertools
import logging
import threading
import time
import traceback
from collections import deque
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from ..state import AcquisitionRequest, ExposureMode, FrameChunk
from .deapi_protocol import (
    GPU_BUFFER_FRAMES,
    GPU_PUBLISH_S,
    INTERVAL_TIME_PROPERTY,
    PIXEL_DTYPES,
    PRE_RECORD_PROPERTY,
)
from .deapi_request import (
    _CoilTimeline,
    camera_in_scan,
    park_position,
    parked,
    queued_scan_points,
    scan_coil_settings,
)

if TYPE_CHECKING:
    from .deapi_server import TwinFakeServer

log = logging.getLogger(__name__)

#: While a Meridian moves, how much of an acquisition renders before its pattern centre follows.
BUFFER_S = 0.1


def _resample(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize to (h, w), preserving dtype."""
    if image.shape == shape:
        return image
    ys = (np.arange(shape[0]) * image.shape[0] / shape[0]).astype(int)
    xs = (np.arange(shape[1]) * image.shape[1] / shape[1]).astype(int)
    return image[ys][:, xs]


def _gpu_image_dtype():
    from .gpu_frames import IMAGE

    return IMAGE


def _chunks(twin, request: AcquisitionRequest, *, pace: bool, stop: threading.Event):
    """*twin*'s frames for *request* as :class:`FrameChunk` s: its own when it makes them
    (`DigitalTwin.frame_chunks`), else its frames one at a time."""
    make = getattr(twin, "frame_chunks", None)
    if callable(make):
        yield from make(request, pace=pace, stop=stop)
        return
    for raw, meta in twin.frames(request, pace=pace, stop=stop):
        yield FrameChunk.of_frame(raw, meta)


def _sum(frames: np.ndarray) -> np.ndarray:
    """The sum of a stack of frames, without a float per pixel per frame for whole numbers
    (a chunk of 16-bit frames cannot overflow 64 bits)."""
    if frames.dtype.kind in "ui":
        return np.add.reduce(frames, axis=0, dtype=np.uint64)
    return np.add.reduce(frames, axis=0, dtype=np.float64)


def _convert(image: np.ndarray, pixel_format: int) -> np.ndarray:
    dtype = PIXEL_DTYPES[pixel_format]
    if dtype is np.float32:
        return np.ascontiguousarray(image, dtype=np.float32)
    info = np.iinfo(dtype)
    return np.ascontiguousarray(
        np.clip(np.rint(image) if image.dtype.kind == "f" else image, info.min, info.max).astype(dtype)
    )


def _on(server, name: str) -> bool:
    """An On/Off (or Save/Discard) property, Off when the server does not have it."""
    try:
        return str(server[name]).strip().lower() in ("on", "save", "true", "1")
    except Exception:
        return False


class _Acquisition:
    """One start_acquisition: frames rendered by a background thread."""

    def __init__(self, server: TwinFakeServer, request: AcquisitionRequest, n_acq: int, movie: bool):
        self.request = request
        # 0 acquisitions = repeat until stopped (live view), as DE-Server does
        self.n_acq = max(0, int(n_acq))
        self.continuous = self.n_acq == 0
        self.movie = movie
        self.stop = threading.Event()
        self.cond = threading.Condition()
        self.last: np.ndarray | None = None
        self.last_meta = None
        self.sum: np.ndarray | None = None
        self.count = 0
        self.index = 0  # acquisition index within n_acq
        self.movie_frames: deque = deque()
        self.movie_next = 0
        self.error: str | None = None
        self.refs = None
        self.done = False
        self.started = time.time()
        self.gpu_images: list = []
        self.gpu_info: list = []
        self.gpu_batch_started = 0.0
        scan = request.scan
        #: A scan with ``Scan - Use DE Camera`` Off forms only the external (HAADF) image:
        #: the beam still dwells, but nothing of the camera's is kept.
        self.camera = not scan.enabled or scan.park or camera_in_scan(server.__getitem__)
        self.virtual = None
        if scan.enabled and not scan.park:
            nx, ny = scan.size
            self.virtual = np.zeros((5, ny, nx), np.float64)
        self._server = server
        mode = request.exposure_mode
        #: Intervals: each exposure starts this long after the one before (Camera.cpp:3210-3243).
        self.interval_s = float(server[INTERVAL_TIME_PROPERTY]) if mode == ExposureMode.INTERVALS else 0.0
        #: Continuous keeps this many of its newest frames for a manual movie save to start from
        #: (ProcessorSaving.cpp:727-783); any other mode saves from the frame the save starts on.
        fps = 1.0 / max(float(request.frame_time_s), 1e-9)
        pre_record_s = float(server[PRE_RECORD_PROPERTY] or 0) if mode == ExposureMode.CONTINUOUS else 0.0
        self.pre_record_frames = round(pre_record_s * fps)
        #: The frames a manual movie save covers: from, and up to (None while it goes on).
        self.saving_from: int | None = None
        self.saving_to: int | None = None
        #: Whether this acquisition's movie is being saved: by the autosave from the start,
        #: or once a manual start is taken up (Processor.cpp:3388-3405).
        self.saving = _on(server, "Autosave Movie")
        if self.saving:
            self.saving_from = 0
        self.thread = threading.Thread(target=self._run, name="TwinFakeServer-acq", daemon=True)

    def start(self) -> _Acquisition:
        self.thread.start()
        return self

    @property
    def running(self) -> bool:
        return self.thread.is_alive()

    def take_up_manual_movie(self) -> None:
        """Act on the server's pending manual movie word at a frame, as DE-Server does
        (ProcessorSaving.cpp:741-761, Processor.cpp:3388-3405): a start is taken up only
        when the movie is not being saved, a stop only when it is. A word not taken up
        stays pending, into the next acquisition. Started in Continuous with a pre-record,
        the save covers the pre-recorded frames as well."""
        srv = self._server
        with self.cond:
            word = srv.manual_movie_pending
            if word == "start" and not self.saving:
                self.saving = True
                # Taken up at the frame just counted, which is saved with the pre-record.
                self.saving_from = self.count - min(self.count, max(1, self.pre_record_frames))
                self.saving_to = None
                if self.n_acq == 1:
                    srv.manual_movie_pending = None
            elif word == "stop" and self.saving:
                self.saving = False
                self.saving_to = self.count - 1  # the frame just counted is not saved
                srv.manual_movie_pending = None

    @property
    def movie_written(self) -> int:
        """The frames a manual movie save has covered so far (the twin writes no file)."""
        with self.cond:
            if self.saving_from is None:
                return 0
            return (self.count if self.saving_to is None else self.saving_to) - self.saving_from

    def _prepare_references(self) -> None:
        """Pick up (or measure) dark/gain references like DE-Server's RefFinder. A recording's
        frames were corrected before they were saved, and are served as they were."""
        self.refs = None
        processor = getattr(self._server.twin, "processor", None)
        recording = getattr(self._server.twin, "recording", None)
        corrected = self.request.exposure_mode not in (ExposureMode.DARK, ExposureMode.GAIN)
        if processor is not None and corrected and recording is None:
            self.refs = processor.lookup(self.request)
            missing = self.refs is None or self.refs.gain is None
            if missing and getattr(self._server, "auto_references", False):
                self.refs = processor.references(self.request)
        self._server.apply_references(self.request)

    def _store_references(self) -> None:
        processor = getattr(self._server.twin, "processor", None)
        if processor is None or self.sum is None or self.stop.is_set():
            return
        if getattr(self._server.twin, "recording", None) is not None:
            return  # a recording's frames need none, and its sensor is not the camera's
        mean = (self.sum / self.count).astype(np.float32)
        mode = self.request.exposure_mode
        if mode == ExposureMode.DARK:
            processor.store_dark(self.request, mean, self.count)
        elif mode == ExposureMode.GAIN:
            try:
                processor.store_gain(self.request, mean, self.count)
            except RuntimeError as exc:
                log.warning("gain reference not stored: %s", exc)

    def _run(self) -> None:
        acquiring = getattr(self._server.twin, "acquiring", None)
        try:
            with acquiring(self.request) if callable(acquiring) else contextlib.nullcontext():
                self._acquire()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            log.error("twin acquisition failed:\n%s", traceback.format_exc())
        finally:
            with self.cond:
                if self.saving_from is not None and self.saving_to is None:
                    self.saving_to = self.count
                self.done = True
                self.cond.notify_all()

    def _acquire(self) -> None:
        srv = self._server
        self._prepare_references()
        for a in itertools.count() if self.continuous else range(self.n_acq):
            self.index = a
            if self.interval_s and a:
                # Each exposure stands alone.
                with self.cond:
                    self.sum = None
            if self.continuous and a:
                with self.cond:
                    self.sum = None  # the sum is per repetition, like one live buffer
                # a client steers the probe while it scans: take the coils' settings now
                if self.request.scan.enabled:
                    self.request = replace(
                        self.request,
                        scan=replace(self.request.scan, **scan_coil_settings(srv.__getitem__)),
                    )
            # DE-Server moves a parked beam the moment the position is written; here it
            # moves at the next acquisition (a parked probe runs one after another).
            if a and self.request.scan.park and parked(srv.__getitem__):
                self.request = replace(
                    self.request,
                    scan=replace(self.request.scan, park_position=park_position(srv.__getitem__)),
                )
            if self.request.scan.enabled:
                self._scan()
            elif self.interval_s:
                # A stop in Intervals lets the exposure under way finish (Camera.cpp:3395-3403).
                for chunk in _chunks(srv.twin, self.request, pace=srv.pace, stop=None):
                    self._add(chunk)
            else:
                for chunk in self._frame_chunks(self.request):
                    self._add(chunk)
                    if self.stop.is_set():
                        break
            # The interval is waited out after every exposure, the last one too, and a
            # stop ends the wait at once (Camera.cpp:3224-3241, 3472-3473).
            until = self.started + (a + 1) * self.interval_s
            if self.interval_s and self.stop.wait(max(0.0, until - time.time())):
                break
            if self.stop.is_set():
                break
        if self.interval_s:
            srv.manual_movie_pending = None  # SetManualSavingToIdle (Camera.cpp:3248-3249)
        self._share_gpu_frames()
        self._store_references()

    def _frame_chunks(self, request: AcquisitionRequest):
        """``request``'s frames, as chunks (`_chunks`). While a Meridian's actuator moves, the twin renders a buffer
        at a time and its EBSD geometry follows the camera between buffers (the twin holds the
        geometry for the frames of one request); once the camera rests, the rest in one go."""
        srv = self._server
        actuator = getattr(srv, "actuator", None)
        if actuator is None or request.seed is not None:  # a pinned request is seeded by index
            yield from _chunks(srv.twin, request, pace=srv.pace, stop=self.stop)
            return
        buffer = max(int(request.frames_per_buffer), round(BUFFER_S / max(request.frame_time_s, 1e-9)), 1)
        done, total = 0, int(request.total_frames)
        while total <= 0 or done < total:
            srv._follow_actuator()
            count = 0 if not actuator.moving() else buffer
            if total > 0:
                count = total - done if count == 0 else min(count, total - done)
            part = replace(request, total_frames=count)
            for raw, meta in srv.twin.frames(part, pace=srv.pace, stop=self.stop):
                yield FrameChunk.of_frame(raw, replace(meta, frame_index=done + meta.frame_index))
            done += count
            if self.stop.is_set() or count <= 0:
                return

    def _scan(self) -> None:
        """One scan acquisition, a repeat at a time, each repeat with the coil settings
        DE-Server would have written for it (see :class:`_CoilTimeline`)."""
        srv, request = self._server, self.request
        scan = request.scan
        repeats = max(1, scan.repeats)
        frames_per_repeat = request.total_frames // repeats
        points_per_repeat = max(1, frames_per_repeat // max(1, scan.frames_per_point))
        queued = queued_scan_points(srv.__getitem__, 1.0 / max(request.frame_time_s, 1e-9))
        timeline = _CoilTimeline({name: getattr(scan, name) for name in scan_coil_settings(srv.__getitem__)})
        frames = 0
        for repeat in range(repeats):
            settings = timeline.at(repeat * points_per_repeat - queued)
            this_repeat = replace(
                request, total_frames=frames_per_repeat, scan=replace(scan, repeats=1, **settings)
            )
            for chunk in _chunks(srv.twin, this_repeat, pace=srv.pace, stop=self.stop):
                self._add(chunk)
                frames += len(chunk)
                timeline.record(frames // max(1, scan.frames_per_point), scan_coil_settings(srv.__getitem__))
                if self.stop.is_set():
                    return

    def _share_gpu_frames(self) -> None:
        """Hand the frames gathered so far to a GPU frames client, if one is attached."""
        shared = self._server._shared_frames
        if not self.gpu_images or shared is None:
            self.gpu_images, self.gpu_info = [], []
            return
        images = np.stack(self.gpu_images).astype(np.float32, copy=False)
        info = np.zeros(len(images), _gpu_image_dtype())
        info["frame"], info["scanX"], info["scanY"] = np.array(self.gpu_info).T
        info["valid"] = 1
        self.gpu_images, self.gpu_info = [], []
        shared.allocate(GPU_BUFFER_FRAMES, *images.shape[1:])
        shared.publish(images, info, stop=self.stop)

    def _gather_gpu_frames(self, frames: np.ndarray, chunk: FrameChunk, first_count: int) -> None:
        shared = self._server._shared_frames
        if shared is None or not shared.attached:
            return
        for i, frame in enumerate(frames):
            if not self.gpu_images:
                self.gpu_batch_started = time.monotonic()
            point = chunk.point(i)
            self.gpu_images.append(frame)
            self.gpu_info.append((first_count + i, *(point if point is not None else (-1, -1))))
            if (
                len(self.gpu_images) >= GPU_BUFFER_FRAMES
                or time.monotonic() - self.gpu_batch_started >= GPU_PUBLISH_S
            ):
                self._share_gpu_frames()

    def _add(self, chunk: FrameChunk) -> None:
        """Take in a chunk of frames: the last one, the sum, the movie and the virtual
        detectors, a stack at a time (the virtual detectors are the masks, as a matrix,
        times the stack)."""
        frames = chunk.frames
        n = len(frames)
        if not n:
            return
        last_meta = chunk.meta(n - 1)
        if not self.camera:
            with self.cond:
                self.last_meta = last_meta
                self.count += n
                self.cond.notify_all()
            self.take_up_manual_movie()
            return
        if self.refs is not None:
            correct = self._server.twin.processor.correct
            frames = np.stack([correct(frame, self.refs) for frame in frames])
        vi_values = None
        if self.virtual is not None and chunk.points is not None:
            weights = self._server._mask_weights(frames.shape[1:])
            vi_values = frames.reshape(n, -1).astype(np.float32, copy=False) @ weights.T  # (n, 5)
        total = _sum(frames)
        # a chunk of one is the twin's own frame; from a larger one the last is copied, so the
        # chunk's buffer is free to be used again
        last = frames[-1] if n == 1 else frames[-1].copy()
        with self.cond:
            first_count = self.count
            self.last = last
            self.last_meta = last_meta
            self.sum = total.astype(np.float64) if self.sum is None else self.sum + total
            self.count += n
            if self.movie:
                self.movie_frames.extend(frames)
            if vi_values is not None:
                ix, iy = chunk.points[:, 0], chunk.points[:, 1]
                ny, nx = self.virtual.shape[1:]
                inside = (iy >= 0) & (iy < ny) & (ix >= 0) & (ix < nx)
                np.add.at(self.virtual, (slice(None), iy[inside], ix[inside]), vi_values[inside].T)
            self.cond.notify_all()
        self.take_up_manual_movie()
        self._gather_gpu_frames(frames, chunk, first_count)

    def wait_first(self, timeout: float) -> bool:
        with self.cond:
            return self.cond.wait_for(lambda: self.count > 0 or self.done, timeout)
