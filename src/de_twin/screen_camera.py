"""The camera that watches the viewing screen.

A TEM's fluorescent screen sits above the DE camera. Lowered, it stops the beam and glows
where electrons hit it; a small video camera looks at it through the viewing window, and
DE-TEM-Channel serves that camera's frames (``SCREEN_*`` batch commands). Raised, the beam
goes on to the DE camera and the screen camera sees the dark chamber.

:class:`ScreenCamera` renders that picture from the twin's column and specimen:

* the round phosphor screen, ``screen_diameter_mm`` across, seen obliquely through the
  window (a homography from screen millimeters to picture pixels, set by where the corners of
  the square around the screen appear, ``screen_corners_px``);
* in TEM imaging, the illuminated disc, placed by beam shift and sized by the condenser
  exactly as the DE camera sees it, with the specimen's image inside it at the screen's
  magnification (the magnification the column reports); in diffraction, the pattern at the
  reported camera length; in STEM, the bright-field disc of the probe;
* a brightness that follows the current density on the screen (pA/cm²), through the
  camera's tone curve, gamma, noise, a phosphor tint and some vignetting.

The DE camera is hidden beneath the screen, so the picture never shows it. Where it sits is
ground truth for testing a calibration between the two (:meth:`ScreenCamera.camera_footprint`):
its sensor center lies ``camera_offset_mm`` from the screen center, turned by
``camera_rotation_deg``, and the twin keeps the optic axis on the sensor center. The sensor's
size on the screen follows from the two magnifications the twin already models: the one
the column reports (the screen's) and the one the DE camera really images at (its
calibration, including any post-magnification).

Rendering is cheap enough for a live view: a picture is re-rendered only when the column's
state, the specimen or (for a specimen that changes with time) the clock has changed, and
never more often than ``max_fps``. The specimen is rendered by a renderer of the screen
camera's own, so the DE camera's caches and lock are never touched.
"""

from __future__ import annotations

import dataclasses
import math
import threading
import time
from dataclasses import dataclass

import numpy as np

from .state import AcquisitionRequest, MicroscopeState, RenderMode

#: Charge of one electron per second, in picoamperes: turns electrons/s into pA.
_PICOAMPERES_PER_ELECTRON_PER_SECOND = 1.602176634e-19 * 1e12
_SQUARE_CENTIMETERS_PER_SQUARE_MILLIMETER = 0.01


@dataclass(frozen=True)
class ScreenCameraConfig:
    """How the viewing screen and the camera watching it are built."""

    #: Diameter of the round phosphor screen.
    screen_diameter_mm: float = 160.0
    #: The screen camera's picture, pixels.
    width: int = 640
    height: int = 480
    #: Where the corners of the square around the screen appear in the picture, pixels
    #: ``(x, y)``, in the order screen ``(-r, -r)``, ``(+r, -r)``, ``(+r, +r)``, ``(-r, +r)``
    #: (r the screen's radius; screen x along the DE sensor's columns, y along its rows, before
    #: ``camera_rotation_deg``). A trapezoid, because the camera looks through the viewing
    #: window at an angle: the far edge of the screen appears shorter than the near one.
    screen_corners_px: tuple[tuple[float, float], ...] = (
        (150.0, 28.0),
        (490.0, 28.0),
        (565.0, 462.0),
        (75.0, 462.0),
    )
    #: Where the DE camera's sensor center (the optic axis) lies, mm from the screen center.
    camera_offset_mm: tuple[float, float] = (6.0, -4.0)
    #: The DE sensor's columns turned from the screen's x axis towards its y axis, degrees
    #: (clockwise as the picture shows it, its y pointing down).
    camera_rotation_deg: float = 2.0
    #: Current density on the screen that the camera's tone curve takes to 63 % of white.
    reference_current_density_pa_per_cm2: float = 30.0
    #: Brightness of the lowered screen with no beam on it (room light through the window).
    phosphor_floor: float = 0.012
    #: Brightness of everything else the camera sees (the chamber; the whole frame when the
    #: screen is raised).
    ambient: float = 0.002
    #: The phosphor's color as red, green, blue weights; ``(1, 1, 1)`` for a grayscale camera.
    tint: tuple[float, float, float] = (0.78, 1.0, 0.38)
    gamma: float = 2.2
    #: Gaussian noise, fraction of white: a floor, and a part that grows as sqrt(brightness).
    read_noise: float = 0.012
    shot_noise: float = 0.02
    #: The camera lens's blur, picture pixels (sigma).
    blur_px: float = 0.8
    #: Fractional darkening at the picture's corners.
    vignetting: float = 0.25
    #: The most pictures per second :meth:`ScreenCamera.frame` makes; faster calls get the last.
    max_fps: float = 10.0
    #: Side of the square raster the specimen is rendered at over the whole screen.
    raster_side: int = 384
    #: The capture device's name, as the channel lists it.
    device_name: str = "de-twin screen camera"
    seed: int = 0


@dataclass(frozen=True)
class ScreenFrame:
    """One picture from the screen camera.

    ``image`` is ``uint8`` RGB, shape ``(height, width, 3)``, read only. ``frames`` counts
    the pictures this camera has made, this one included. ``time_s`` is the twin's clock and
    ``captured_wall_s`` the wall clock (``time.monotonic``) when it was made.
    """

    image: np.ndarray
    frames: int
    time_s: float
    captured_wall_s: float
    screen_down: bool
    device: str

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    def age_ms(self) -> int:
        """Milliseconds of wall time since the picture was made."""
        return round((time.monotonic() - self.captured_wall_s) * 1000.0)


@dataclass(frozen=True)
class CameraFootprint:
    """Where the DE camera's sensor lies under the screen: ground truth for calibrations.

    Sensor pixels are ``(column, row)`` with pixel centers at whole numbers, so the sensor
    spans ``-0.5 .. width - 0.5``. The corners are, in order, the sensor's ``(0, 0)``,
    ``(width, 0)``, ``(width, height)`` and ``(0, height)`` corners (outer edges).
    """

    #: The four sensor corners on the screen, mm from its center, shape (4, 2).
    corners_screen_mm: np.ndarray
    #: The same corners in the screen camera's picture, pixels ``(x, y)``, shape (4, 2).
    corners_picture_px: np.ndarray
    #: The sensor's center (the optic axis) on the screen, mm, and in the picture, pixels.
    center_screen_mm: np.ndarray
    center_picture_px: np.ndarray
    #: How much more the DE camera magnifies than the screen (its post-magnification).
    camera_to_screen_ratio: float
    #: The DE sensor's pixel pitch, um, and its shape (height, width).
    sensor_pixel_um: float
    sensor_shape: tuple[int, int]
    #: Screen mm -> picture pixels, 3x3, acting on ``(x, y, 1)``.
    homography: np.ndarray
    #: Sensor pixel ``(column, row, 1)`` -> screen mm, 2x3.
    sensor_to_screen: np.ndarray

    def sensor_to_picture(self, points) -> np.ndarray:
        """DE sensor pixels ``(column, row)``, shape (..., 2) -> picture pixels ``(x, y)``."""
        points = np.asarray(points, dtype=np.float64)
        screen = points @ self.sensor_to_screen[:, :2].T + self.sensor_to_screen[:, 2]
        return apply_homography(self.homography, screen)


def homography_from_points(source, target) -> np.ndarray:
    """The 3x3 projective map taking four ``source`` points to four ``target`` points."""
    source = np.asarray(source, dtype=np.float64).reshape(4, 2)
    target = np.asarray(target, dtype=np.float64).reshape(4, 2)
    rows = []
    rhs = []
    for (x, y), (u, v) in zip(source, target):
        rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        rows.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        rhs.extend([u, v])
    solution = np.linalg.solve(np.array(rows), np.array(rhs))
    return np.append(solution, 1.0).reshape(3, 3)


def apply_homography(matrix: np.ndarray, points) -> np.ndarray:
    """``matrix`` applied to points ``(x, y)`` of shape (..., 2)."""
    points = np.asarray(points, dtype=np.float64)
    projected = points @ matrix[:, :2].T + matrix[:, 2]
    return projected[..., :2] / projected[..., 2:3]


def _rotation(degrees: float) -> np.ndarray:
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


class ScreenCamera:
    """The viewing screen and the camera watching it, rendered from a column.

    *twin* (a :class:`~de_twin.twin.DigitalTwin`) supplies the specimen, the DE camera, the
    calibration and the optics; without one the screen shows the beam alone (a column with
    nothing loaded) over a default camera and calibration. Thread safe.
    """

    def __init__(self, column, twin=None, config: ScreenCameraConfig | None = None):
        self.column = column
        self.twin = twin
        self.config = config or ScreenCameraConfig()
        #: How many times the screen has been rendered (as opposed to re-exposed).
        self.renders = 0
        self._lock = threading.Lock()
        self._rng = np.random.default_rng(self.config.seed)
        self._frames = 0
        self._latest: ScreenFrame | None = None
        self._scene_key = None
        self._current_density: np.ndarray | None = None
        self._renderer = None
        self._renderer_specimen = None
        self._defaults = None
        self._homography = homography_from_points(self._screen_square(), self.config.screen_corners_px)
        self._picture_geometry()

    # ------------------------------------------------------------ geometry
    def _screen_square(self) -> np.ndarray:
        r = 0.5 * self.config.screen_diameter_mm
        return np.array([(-r, -r), (r, -r), (r, r), (-r, r)])

    def _picture_geometry(self) -> None:
        """What depends on the configuration alone: each picture pixel's place on the screen,
        the screen's outline in the picture and the vignetting."""
        config = self.config
        ys, xs = np.mgrid[0 : config.height, 0 : config.width].astype(np.float64)
        screen = apply_homography(np.linalg.inv(self._homography), np.stack([xs, ys], axis=-1))
        self._picture_screen_mm = screen
        radius = 0.5 * config.screen_diameter_mm
        distance = np.hypot(screen[..., 0], screen[..., 1])
        edge_mm = 0.004 * config.screen_diameter_mm
        self._screen_mask = np.clip((radius - distance) / edge_mm + 0.5, 0.0, 1.0).astype(np.float32)
        cx, cy = (config.width - 1) / 2.0, (config.height - 1) / 2.0
        falloff = ((xs - cx) ** 2 + (ys - cy) ** 2) / (cx * cx + cy * cy)
        self._vignette = (1.0 - config.vignetting * falloff).astype(np.float32)

    def screen_to_picture(self, points_mm) -> np.ndarray:
        """Screen mm ``(x, y)`` from its center, shape (..., 2) -> picture pixels ``(x, y)``."""
        return apply_homography(self._homography, points_mm)

    def picture_to_screen(self, points_px) -> np.ndarray:
        """Picture pixels ``(x, y)``, shape (..., 2) -> screen mm from its center."""
        return apply_homography(np.linalg.inv(self._homography), points_px)

    # ------------------------------------------------------------- scene
    def _scene(self):
        """(specimen or None, DE camera model, calibration, optics config, render config)."""
        twin = self.twin
        if twin is not None:
            return (
                twin.specimen,
                twin.detector.model,
                twin.calibration,
                twin.optics_config,
                twin.renderer.config,
            )
        if self._defaults is None:
            from .detector import camera
            from .optics import Calibration, OpticsConfig
            from .render import RenderConfig

            self._defaults = (None, camera("DE16"), Calibration.default(), OpticsConfig(), RenderConfig())
        return self._defaults

    def _clock_now(self) -> float:
        twin = self.twin
        if twin is not None:
            return float(twin.clock.now())
        return float(self.column.now())

    @staticmethod
    def _screen_down(state: MicroscopeState) -> bool:
        return int(state.screen_position) == 1

    def _optics(self, state: MicroscopeState):
        """The DE camera's optics for this column state, as if the screen were raised: the
        screen stops what the camera would otherwise get."""
        from .optics import derive_optics

        _, camera_model, calibration, optics_config, _ = self._scene()
        raised = state.copy()
        raised.screen_position = 0
        return derive_optics(raised, AcquisitionRequest(), camera_model, calibration, optics_config)

    @staticmethod
    def _diffraction_like(optics) -> bool:
        return optics.render_mode in (
            RenderMode.TEM_DIFFRACTION,
            RenderMode.STEM_PARKED,
            RenderMode.STEM_4D,
        )

    def _camera_to_screen_ratio(self, state: MicroscopeState, optics) -> float:
        """How much more the DE camera magnifies than the screen: the ratio of the image (or
        camera length) the camera really sees to the one the column reports for the screen."""
        _, camera_model, *_ = self._scene()
        pixel_um = float(camera_model.pixel_um)
        if self._diffraction_like(optics):
            mrad_per_px = float(optics.extras.get("mrad_per_px", 0.0))
            screen_length_mm = float(state.camera_length_mm or optics.camera_length_mm)
            if mrad_per_px > 0 and screen_length_mm > 0:
                return (pixel_um / mrad_per_px) / screen_length_mm
            return 1.0
        if optics.specimen_pixel_nm > 0 and state.magnification > 0:
            return (pixel_um * 1000.0 / optics.specimen_pixel_nm) / float(state.magnification)
        return 1.0

    def _sensor_to_screen(self, ratio: float) -> np.ndarray:
        """Sensor pixel (column, row, 1) -> screen mm, 2x3."""
        _, camera_model, *_ = self._scene()
        height, width = (int(v) for v in camera_model.sensor_shape)
        mm_per_px = float(camera_model.pixel_um) / 1000.0 / ratio
        linear = _rotation(self.config.camera_rotation_deg) * mm_per_px
        center = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
        offset = np.asarray(self.config.camera_offset_mm, dtype=np.float64) - linear @ center
        return np.column_stack([linear, offset])

    def camera_footprint(self) -> CameraFootprint:
        """Where the DE camera's sensor lies on the screen at the column's current state
        (ground truth: the picture never shows it)."""
        state = self.column.state()
        optics = self._optics(state)
        ratio = self._camera_to_screen_ratio(state, optics)
        _, camera_model, *_ = self._scene()
        height, width = (int(v) for v in camera_model.sensor_shape)
        to_screen = self._sensor_to_screen(ratio)
        corners = np.array(
            [(-0.5, -0.5), (width - 0.5, -0.5), (width - 0.5, height - 0.5), (-0.5, height - 0.5)]
        )
        corners_mm = corners @ to_screen[:, :2].T + to_screen[:, 2]
        center_mm = np.asarray(self.config.camera_offset_mm, dtype=np.float64)
        return CameraFootprint(
            corners_screen_mm=corners_mm,
            corners_picture_px=self.screen_to_picture(corners_mm),
            center_screen_mm=center_mm,
            center_picture_px=self.screen_to_picture(center_mm),
            camera_to_screen_ratio=float(ratio),
            sensor_pixel_um=float(camera_model.pixel_um),
            sensor_shape=(height, width),
            homography=self._homography.copy(),
            sensor_to_screen=to_screen,
        )

    # ------------------------------------------------------------ frames
    def frame(self) -> ScreenFrame:
        """The screen camera's latest picture (see :class:`ScreenFrame`).

        Calls closer together than ``1 / max_fps`` get the same picture; otherwise a new one
        is exposed (fresh noise), re-rendering the screen only when the column, the specimen
        or a time-dependent specimen's clock has changed.
        """
        with self._lock:
            now_wall = time.monotonic()
            latest = self._latest
            if latest is not None and now_wall - latest.captured_wall_s < 1.0 / self.config.max_fps:
                return latest
            state = self.column.state()
            screen_down = self._screen_down(state) and not getattr(self.column, "sem", False)
            key = self._key(state, screen_down)
            if key != self._scene_key:
                self._current_density = self._render_current_density(state) if screen_down else None
                self._scene_key = key
                self.renders += 1
            image = self._expose(self._current_density, screen_down)
            self._frames += 1
            self._latest = ScreenFrame(
                image=image,
                frames=self._frames,
                time_s=self._clock_now(),
                captured_wall_s=now_wall,
                screen_down=screen_down,
                device=self.config.device_name,
            )
            return self._latest

    def _key(self, state: MicroscopeState, screen_down: bool):
        if not screen_down:
            return ("raised",)
        specimen, *_, render_config = self._scene()
        time_key = 0
        if specimen is not None and self._specimen_changes_with_time(specimen):
            quantum = float(render_config.time_quantum_s)
            time_key = round(self._clock_now() / quantum) if quantum > 0 else self._clock_now()
        generation = getattr(specimen, "generation", 0)
        return (repr(state), id(specimen), generation, time_key)

    @staticmethod
    def _specimen_changes_with_time(specimen) -> bool:
        changes = getattr(specimen, "time_dependent", None)
        if callable(changes):
            changes = changes()
        if changes is None:
            ask = getattr(specimen, "is_time_dependent", None)
            changes = ask() if callable(ask) else False
        return bool(changes)

    # --------------------------------------------------------- rendering
    def _render_current_density(self, state: MicroscopeState) -> np.ndarray:
        """Current density on the screen, pA/cm², sampled at each picture pixel."""
        config = self.config
        shape = (config.height, config.width)
        beam_on = state.ht_on and state.column_valves_open and not state.beam_blanked
        if not beam_on:
            return np.zeros(shape, np.float32)
        optics = self._optics(state)
        if optics.beam_blanked or optics.render_mode == RenderMode.EBSD:
            return np.zeros(shape, np.float32)
        ratio = self._camera_to_screen_ratio(state, optics)
        offset = np.asarray(config.camera_offset_mm, dtype=np.float64)
        side = int(config.raster_side)
        half_extent_mm = 1.02 * (0.5 * config.screen_diameter_mm + float(np.hypot(*offset)))
        raster_mm = 2.0 * half_extent_mm / side
        raster = self._raster(state, optics, ratio, raster_mm, side)
        # screen mm -> raster pixels: the raster is centered on the optic axis, along the
        # DE sensor's axes
        unturned = (self._picture_screen_mm - offset) @ _rotation(config.camera_rotation_deg)
        columns = unturned[..., 0] / raster_mm + (side - 1) / 2.0
        rows = unturned[..., 1] / raster_mm + (side - 1) / 2.0
        from scipy.ndimage import gaussian_filter, map_coordinates

        electrons = map_coordinates(raster, [rows, columns], order=1, mode="constant", cval=0.0)
        area_cm2 = raster_mm * raster_mm * _SQUARE_CENTIMETERS_PER_SQUARE_MILLIMETER
        density = (electrons * (_PICOAMPERES_PER_ELECTRON_PER_SECOND / area_cm2)).astype(np.float32)
        if config.blur_px > 0:
            density = gaussian_filter(density, config.blur_px)
        return density

    def _raster(self, state, optics, ratio: float, raster_mm: float, side: int) -> np.ndarray:
        """Electrons per second per raster pixel, over the square around the screen."""
        _, camera_model, *_ = self._scene()
        # DE sensor pixels per raster pixel
        sensor_px = raster_mm * ratio * 1000.0 / float(camera_model.pixel_um)
        if optics.render_mode == RenderMode.TEM_IMAGING:
            return self._imaging_raster(state, optics, sensor_px, side)
        return self._diffraction_raster(optics, sensor_px, side)

    def _imaging_raster(self, state, optics, sensor_px: float, side: int) -> np.ndarray:
        raster_um = sensor_px * optics.specimen_pixel_nm / 1000.0
        view_scale = optics.view.pixel_um / raster_um
        bx, by = optics.beam_offset_px
        screen_optics = dataclasses.replace(
            optics,
            view=dataclasses.replace(optics.view, pixel_um=raster_um, shape=(side, side)),
            output_shape=(side, side),
            raster_downsample=1,
            dose_e_per_px_s=optics.dose_e_per_px_s * sensor_px * sensor_px,
            beam_offset_px=(bx * view_scale, by * view_scale),
            extras={**optics.extras, "roi_offset_px": (0.0, 0.0)},
        )
        renderer = self._specimen_renderer()
        if renderer is None:
            from .render.tem import finish_tem

            *_, render_config = self._scene()
            return finish_tem(np.ones((side, side), np.float32), screen_optics, render_config)
        return np.asarray(renderer.render(screen_optics, time_s=self._clock_now()), np.float32)

    def _diffraction_raster(self, optics, sensor_px: float, side: int) -> np.ndarray:
        axis = optics.extras.get("axis_center_px", optics.diffraction_center_px)
        center = (side - 1) / 2.0
        pattern_center = (
            center + (optics.diffraction_center_px[0] - axis[0]) / sensor_px,
            center + (optics.diffraction_center_px[1] - axis[1]) / sensor_px,
        )
        renderer = self._specimen_renderer()
        if optics.render_mode == RenderMode.TEM_DIFFRACTION and renderer is not None:
            mrad_per_px = float(optics.extras.get("mrad_per_px", 0.0)) * sensor_px
            screen_optics = dataclasses.replace(
                optics,
                output_shape=(side, side),
                recip_pixel_inv_nm=optics.recip_pixel_inv_nm * sensor_px,
                disk_radius_px=max(optics.disk_radius_px / sensor_px, 0.75),
                diffraction_center_px=pattern_center,
                extras={**optics.extras, "mrad_per_px": mrad_per_px, "axis_center_px": (center, center)},
            )
            return np.asarray(renderer.render(screen_optics, time_s=self._clock_now()), np.float32)
        # the probe's bright-field disc (STEM), or the undiffracted beam with nothing loaded
        if optics.render_mode == RenderMode.TEM_DIFFRACTION:
            radius = optics.disk_radius_px / sensor_px
        else:
            mrad_per_px = float(optics.extras.get("mrad_per_px", 0.0)) * sensor_px
            radius = optics.convergence_mrad / mrad_per_px if mrad_per_px > 0 else 1.0
        return _disc(side, pattern_center, max(radius, 0.75), optics.pattern_e_per_s)

    def _specimen_renderer(self):
        """A renderer of the screen camera's own over the twin's specimen (None without one),
        so the DE camera's caches are never evicted by the screen's much larger field."""
        specimen, *_, render_config = self._scene()
        if specimen is None:
            return None
        if self._renderer is None or self._renderer_specimen is not specimen:
            from .render import Renderer

            config = dataclasses.replace(render_config, prefetch=False, beam_stop_radius_px=0.0)
            self._renderer = Renderer(specimen, config)
            self._renderer.ebsd_user_masters = getattr(self.twin, "_user_masters", {})
            self._renderer_specimen = specimen
        return self._renderer

    # ----------------------------------------------------------- exposure
    def _expose(self, density: np.ndarray | None, screen_down: bool) -> np.ndarray:
        """The camera's picture of the screen: tone curve, gamma, noise and tint, as uint8 RGB."""
        config = self.config
        if screen_down and density is not None:
            glow = 1.0 - np.exp(-density / np.float32(config.reference_current_density_pa_per_cm2))
            screen = config.phosphor_floor + (1.0 - config.phosphor_floor) * glow
            level = config.ambient + self._screen_mask * (screen - config.ambient)
        else:
            level = np.full((config.height, config.width), config.ambient, np.float32)
        level = np.clip(level * self._vignette, 0.0, 1.0) ** np.float32(1.0 / config.gamma)
        sigma = np.sqrt(config.read_noise**2 + config.shot_noise**2 * level)
        level = level + sigma * self._rng.standard_normal(level.shape, dtype=np.float32)
        level = np.clip(level, 0.0, 1.0)
        tint = np.asarray(config.tint, dtype=np.float32) * np.float32(255.0)
        image = (level[..., None] * tint + np.float32(0.5)).astype(np.uint8)
        image.flags.writeable = False
        return image


def _disc(side: int, center: tuple[float, float], radius: float, total: float) -> np.ndarray:
    """A soft-edged disc holding ``total`` in all, on a ``side`` square raster."""
    rows, columns = np.mgrid[0:side, 0:side].astype(np.float32)
    distance = np.hypot(columns - np.float32(center[0]), rows - np.float32(center[1]))
    disc = np.clip(np.float32(radius) - distance + np.float32(0.5), 0.0, 1.0)
    weight = float(disc.sum())
    if weight <= 0:
        return np.zeros((side, side), np.float32)
    return disc * np.float32(total / weight)


def screen_camera_for(column) -> ScreenCamera:
    """The screen camera watching *column*: the one a twin attached, else one that shows the
    beam alone (made on first use and kept on the column)."""
    camera = getattr(column, "screen_camera", None)
    if camera is None:
        with column.lock:
            camera = getattr(column, "screen_camera", None)
            if camera is None:
                camera = ScreenCamera(column)
                column.screen_camera = camera
    return camera


__all__ = [
    "CameraFootprint",
    "ScreenCamera",
    "ScreenCameraConfig",
    "ScreenFrame",
    "apply_homography",
    "homography_from_points",
    "screen_camera_for",
]
