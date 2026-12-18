"""The properties a deapi client reads and writes: deapi's table plus the twin's and the instrument's."""

from __future__ import annotations

import logging
import time

import numpy as np

from .deapi_compat import DynamicProperty, round_float
from .deapi_protocol import (
    _PROJECT_NAMES,
    DEFAULT_EXPOSURE_S,
    EBSD_PROPERTIES,
    INTERVAL_TIME_PROPERTY,
    INTERVAL_TIME_RANGE,
    MANUAL_MOVIE_PENDING_PROPERTY,
    MOVIE_FRAMES_WRITTEN_PROPERTY,
    MOVIE_PATH_PROPERTY,
    PRE_RECORD_LIMIT_S,
    PRE_RECORD_MAX_PROPERTY,
    PRE_RECORD_PROPERTY,
    TEMPERATURE_PROP,
    _property_key,
    _to_bool,
)
from .deapi_request import (
    OUTPUT_BUFFER_PROPERTY,
    PARK_ENABLE_PROPERTY,
    PARK_POSITION_PROPERTIES,
    SCAN_COIL_PROPERTIES,
    SCAN_FLIP_PROPERTIES,
    SIMULATOR_SOURCE_PROPERTY,
    USE_CAMERA_OPTIONS,
    USE_CAMERA_PROPERTY,
    model_counting,
    use_camera_value,
)

log = logging.getLogger(__name__)


#: A counting camera's cycles per frame (Grabber::SetHWQuanta, GetMinHWQuanta;
#: ApolloConstants.h:100-105): at least CASPAR2_HWQUANTA_MIN, at most 64.
FEWEST_CYCLES = 42
MOST_CYCLES = 64
#: Pixels per nanosecond the counting camera's link carries, by centroiding mode.
PIXELS_PER_NS = {"Standard": 2.04, "Super-resolution": 4.08}


def fewest_cycles(model, frame_shape: tuple[int, int], centroiding: str = "Standard") -> int:
    """``Grabber::GetMinHWQuanta`` (Grabber.cpp:6333-6370): the cycles a counting camera's
    link needs per frame of this size, even, and never below CASPAR2_HWQUANTA_MIN. Centuri
    cameras are held to 60 frames per second in their counting modes."""
    cycle_ns = float(model.full_frame_time_s) * 1e9
    if str(getattr(model, "de_model", "")).upper() in ("CENTURI", "CENTURIPLUS"):
        cycles = int(0.5 + 1e9 / (2.0 * 60.0 * cycle_ns)) * 2
    else:
        rows, columns = frame_shape
        per_ns = PIXELS_PER_NS.get(centroiding, PIXELS_PER_NS["Standard"])
        cycles = int(0.5 + rows * columns / (2.0 * cycle_ns * per_ns)) * 2
    return max(cycles, FEWEST_CYCLES)


def minimum_frame_time_ns(
    model, roi_rows: int, frame_shape: tuple[int, int], centroiding: str = "Standard"
) -> int:
    """The shortest frame time DE-Server allows the twin's camera (Grabber.cpp:3284-3386).

    A counting (CASPAR2) camera's frame is a whole number of sensor cycles, at least
    :func:`fewest_cycles` of them (Grabber.cpp:5620-5640, 3137-3141). Elsewhere DE-Server
    reads the sensor's ``MainSensorMinFrameTime`` register; the twin's sensor reads its rows
    out in turn, so the register is taken as the full frame's time scaled by the hardware ROI's
    rows (an assumption: the register's value is the hardware's). On ADELE cameras it is
    rounded up to a microsecond, and DE-Server's floors for Celeritas (by the binned frame) and
    DirectView2 (by the ROI's rows) apply on top. ``frame_shape`` is the binned hardware
    frame, (rows, columns).
    """
    family = str(getattr(model, "sensor_family", "ADELE"))
    camera = str(getattr(model, "de_model", "")).upper()
    full_frame_s = float(getattr(model, "full_frame_time_s", 0.01) or 0.01)
    if family == "CASPAR2":
        return round(full_frame_s * 1e9) * fewest_cycles(model, frame_shape, centroiding)
    nanoseconds = round(
        full_frame_s * 1e9 * min(int(roi_rows), int(model.sensor_shape[0])) / model.sensor_shape[0]
    )
    if family == "ADELE":
        nanoseconds = (nanoseconds + 999) // 1000 * 1000
    if camera == "CELERITAS":
        rows, columns = frame_shape
        if rows <= 256 and columns <= 256:
            nanoseconds = max(62_500, nanoseconds)
        elif rows <= 512 and columns <= 512:
            nanoseconds = max(250_000, nanoseconds)
        else:
            nanoseconds = max(1_000_000, nanoseconds)
    elif camera == "DIRECTVIEW2":
        for most_rows, fastest_fps in ((128, 1000), (256, 500), (512, 280), (1024, 168), (2048, 84)):
            if roi_rows <= most_rows:
                break
        else:
            fastest_fps = 42
        nanoseconds = max(int(1e9 / fastest_fps), nanoseconds)
    return max(nanoseconds, 1000)


def frame_time_ns(
    model, requested_ns: float, roi_rows: int, frame_shape: tuple[int, int], centroiding: str = "Standard"
) -> int:
    """The frame time DE-Server sets for a requested one: a counting camera's rounded to whole
    cycles between the fewest and 64 (Grabber::SetHWQuanta, Grabber.cpp:5620-5640), any
    other's held to the minimum (Grabber.cpp:3151-3155)."""
    if str(getattr(model, "sensor_family", "ADELE")) == "CASPAR2":
        cycle_ns = round(float(model.full_frame_time_s) * 1e9)
        cycles = int(0.5 + requested_ns / cycle_ns)
        cycles = min(max(cycles, fewest_cycles(model, frame_shape, centroiding)), MOST_CYCLES)
        return cycle_ns * cycles
    return max(int(requested_ns), minimum_frame_time_ns(model, roi_rows, frame_shape, centroiding))


class PropertiesMixin:
    """The properties a deapi client reads and writes: deapi's table plus the twin's and the instrument's."""

    def _install_properties(self, default_fps: float) -> None:
        model = self.twin.detector.model
        h, w = (int(v) for v in model.sensor_shape)
        v = self._values
        v["camera_name"]._value = str(model.name)
        self._set_sensor(h, w)
        v["exposure_mode"].options = "'Dark', 'Gain', 'Normal*', 'Trial', 'Vacuum', 'Intervals', 'Continuous'"
        self._install_in_situ_properties()
        # hardware binning: X also sets Y (deapi's set_also passes a sympy float that its
        # own Set check then rejects, so the coupling is done here)
        self._hw_bin = [1, 1]

        def set_bin(axis):
            def setter(value):
                b = int(float(value))
                if b not in (1, 2, 4):
                    log.warning("hardware binning %s not supported", value)
                    return
                if axis == 0:
                    self._hw_bin[:] = [b, b]
                else:
                    self._hw_bin[1] = b
                self._apply_frame_rate()

            return setter

        for i, axis in enumerate("XY"):
            self._put(
                DynamicProperty(
                    f"Hardware Binning {axis}",
                    (lambda i=i: self._hw_bin[i]),
                    set_bin(i),
                    data_type="Integer",
                    value_type="Set",
                    options="'1*', '2'",
                    default_value="1",
                    category="Basic",
                )
            )
        # exposure: frames per second / frame count / exposure time stay consistent.
        # DE-Server takes any rate in the property's range, then sets the frame time the
        # camera can do as it applies the settings, at the write of the rate, the ROI, the
        # binning or the centroiding (Camera.cpp:1676-1681 -> Grabber.cpp:3797-3806), so a
        # client reads the clamp back as the fastest rate (de_automate's maximise_frame_rate
        # does). The clamp is kept: a later, faster readout does not bring the old rate back.
        self._fps = float(default_fps)
        # A 0.5 s exposure to begin with, not one frame: a DE frame is sparse by
        # design (a pixel holds a few electrons), and an image is the sum of frames
        # over the exposure. One frame per image reads as pure noise.
        self._frame_count = max(1, round(DEFAULT_EXPOSURE_S * self._fps))
        self._apply_frame_rate()

        def set_fps(value):
            exposure = self._frame_count / self._fps
            self._fps = round_float(min(max(float(value), 0.06), 1.0e6))
            self._frame_count = max(1, round(exposure * self._fps))
            self._apply_frame_rate()

        def set_count(value):
            self._frame_count = max(1, int(float(value)))

        def set_exposure(value):
            self._frame_count = max(1, round(float(value) * self._fps))

        for axis in ("x", "y"):
            self._apply_frame_rate_after(f"hardware_roi_size_{axis}")

        self._put(
            DynamicProperty(
                "Frames Per Second",
                lambda: self._fps,
                set_fps,
                data_type="Float",
                value_type="Range",
                options="0.06, 1000000.0, '0.06 - 1000000.0'",
                category="Basic",
            )
        )
        self._put(
            DynamicProperty(
                "Frames Per Second (Max)",
                self.maximum_frame_rate,
                data_type="Float",
                value_type="AllowAll",  # read only all the same: it has no setter
                category="Basic",
            )
        )
        # "On" for the cameras DE-Server builds with m_hwCounting (Camera.cpp:396; Apollo.h:72,
        # ApolloXS.h:82, Artemis.h:82, Centuri.h:69, CenturiPlus.h:69).
        counting = "On" if getattr(model, "hardware_counting", False) else "Off"
        self._put(
            DynamicProperty(
                "Feature - Hardware Counting",
                lambda: counting,
                data_type="String",
                value_type="AllowAll",  # read only, and like DE-Server's, with no option list
                category="Basic",
            )
        )
        self._put(
            DynamicProperty(
                "Frame Count",
                lambda: self._frame_count,
                set_count,
                data_type="Integer",
                value_type="Range",
                options="1.0, 100000000.0, '1 - 100000000'",
                category="Basic",
            )
        )
        self._put(
            DynamicProperty(
                "Exposure Time (seconds)",
                lambda: self._frame_count / self._fps,
                set_exposure,
                data_type="Float",
                value_type="Range",
                options="0.0, 1000000.0, '0.0 - 1000000.0'",
                category="Basic",
            )
        )
        # twin extras
        self._put(
            DynamicProperty(
                TEMPERATURE_PROP,
                self._get_temperature,
                self._set_temperature,
                data_type="Float",
                category="Simulator",
            )
        )
        self._put(
            DynamicProperty(
                "Simulator Virtual Specimen",
                lambda: self._specimen_name,
                self._set_specimen,
                category="Simulator",
            )
        )
        for name, value in SCAN_COIL_PROPERTIES.items():
            self._plain(name, value, "Float", category="Scan")
        self._plain(OUTPUT_BUFFER_PROPERTY, 0.0, "Float", category="Scan")
        for name in SCAN_FLIP_PROPERTIES:
            self._plain(name, "Off", category="Scan")
        self._use_camera = USE_CAMERA_OPTIONS[0]
        self._put(
            DynamicProperty(
                USE_CAMERA_PROPERTY,
                lambda: self._use_camera,
                lambda value: setattr(self, "_use_camera", use_camera_value(value)),
                value_type="Set",
                options=", ".join(
                    f"'{option}{'*' if i == 0 else ''}'" for i, option in enumerate(USE_CAMERA_OPTIONS)
                ),
                default_value=USE_CAMERA_OPTIONS[0],
                category="Scan",
            )
        )
        self._plain(PARK_ENABLE_PROPERTY, "Off", value_type="Set", options="'On', 'Off*'", category="Scan")
        for name in PARK_POSITION_PROPERTIES:
            self._plain(name, 0, "Integer", category="Scan")
        clock = getattr(self.twin, "clock", None)
        self._put(
            DynamicProperty(
                "Twin Clock (seconds)",
                lambda: clock.now() if hasattr(clock, "now") else time.time(),
                data_type="Float",
            )
        )
        self._put(DynamicProperty("Twin Holder", lambda: self._holder_state().kind))
        self.auto_references = True
        self._put(
            DynamicProperty(
                "Simulator Auto References",
                lambda: "On" if self.auto_references else "Off",
                lambda v: setattr(self, "auto_references", _to_bool(v)),
                category="Simulator",
                options="On, Off",
            )
        )
        self._install_ebsd_properties()
        self._install_instrument_properties()
        self.virtual_masks = [np.ones((self._image_shape()), np.int8) for _ in range(5)]

    def _set_sensor(self, h: int, w: int) -> None:
        """Say the sensor is *h* by *w*, with the hardware ROI the whole of it."""
        v = self._values
        self._sensor = (int(h), int(w))
        for axis, n in (("x", int(w)), ("y", int(h))):
            v[f"sensor_size_{axis}_pixels"]._value = str(n)
            v[f"sensor_size_{axis}_pixels"].default_value = str(n)
            # the property itself, under `_apply_frame_rate_after`'s wrapper
            for size in {v[f"hardware_roi_size_{axis}"], self._unwrapped(f"hardware_roi_size_{axis}")}:
                size.options = f"1.0, {float(n)}, '1 - {n}'"
            self._unwrapped(f"hardware_roi_size_{axis}")._value = str(n)
            v[f"hardware_roi_offset_{axis}"]._value = "0"
            v[f"hardware_roi_offset_{axis}"].options = f"0.0, {float(n - 1)}, '0 - {n - 1}'"

    def _follow_sensor(self) -> None:
        """The twin's sensor changes when a recording is loaded (its frame) or unloaded: say
        so before answering anything else, as a camera swapped in DE-Server would."""
        shape = tuple(int(v) for v in self.twin.detector.model.sensor_shape)
        if shape != getattr(self, "_sensor", shape):
            self._set_sensor(*shape)
            self._mask_cache = {}
        if self._clamp_roi():
            self._apply_frame_rate()  # a smaller window reads out faster

    def _clamp_roi(self) -> bool:
        """Keep the hardware ROI on the sensor, as DE-Server does: a window larger than
        the sensor (a preset made for a larger camera, a recording's smaller frame) is the
        sensor, and its offset keeps it on it. Whether it changed the window."""
        v = self._values
        changed = False
        for axis, n in (("x", self._sensor[1]), ("y", self._sensor[0])):
            size_prop = self._unwrapped(f"hardware_roi_size_{axis}")
            offset_prop = v[f"hardware_roi_offset_{axis}"]
            try:
                size, offset = int(float(size_prop._value)), int(float(offset_prop._value))
            except (TypeError, ValueError):
                continue
            fitted = min(max(1, size), n)
            placed = min(max(0, offset), n - fitted)
            if (fitted, placed) != (size, offset):
                size_prop._value, offset_prop._value = str(fitted), str(placed)
                changed = True
        return changed

    def _readout(self) -> tuple[int, tuple[int, int], str]:
        """The hardware ROI's rows, the binned hardware frame and the centroiding mode."""
        values = self._values
        rows = int(float(values["hardware_roi_size_y"].value))
        columns = int(float(values["hardware_roi_size_x"].value))
        binning_x, binning_y = self._hw_bin
        frame = (max(1, rows // binning_y), max(1, columns // binning_x))
        return rows, frame, getattr(self, "_centroiding", "Standard")

    def maximum_frame_rate(self) -> float:
        """``Frames Per Second (Max)``: one over ``Grabber::GetMinFrameTimeNs``
        (Camera::OnGetMaxFps, Camera.cpp:5428-5435). On a counting camera DE-Server multiplies
        the cycle time by the cycles a frame now takes, not the fewest (Grabber.cpp:3356-3359),
        so there it reads the current frame rate; the fewest cycles only bound a rate written."""
        model = self.twin.detector.model
        if str(getattr(model, "sensor_family", "ADELE")) == "CASPAR2":
            return 1.0e9 / frame_time_ns(model, 1.0e9 / self._fps, *self._readout())
        return 1.0e9 / minimum_frame_time_ns(model, *self._readout())

    def _apply_frame_rate(self) -> None:
        """Set the frame rate the camera can do for the one asked for, keeping the exposure, as
        DE-Server does when it applies the settings (Grabber.cpp:3801-3805)."""
        actual = 1.0e9 / frame_time_ns(self.twin.detector.model, 1.0e9 / self._fps, *self._readout())
        if actual != self._fps:
            exposure = self._frame_count / self._fps
            self._fps = round_float(actual)
            self._frame_count = max(1, round(exposure * self._fps))

    def _unwrapped(self, key: str):
        """The deapi-table property *key*, under the frame rate's wrapper if it has one."""
        return self.__dict__.get("_wrapped", {}).get(key, self._values[key])

    def _apply_frame_rate_after(self, key: str) -> None:
        """Apply the frame rate after every write of a deapi-table property (the ROI's size)."""
        original = self._values[key]
        self.__dict__.setdefault("_wrapped", {})[key] = original

        def write(value):
            original.value = value
            self._apply_frame_rate()

        self._put(
            DynamicProperty(
                original.name,
                lambda: original.value,
                write,
                data_type=original.data_type,
                value_type=original.value_type,
                options=original.options,
                default_value=original.default_value,
                category=original.category,
            )
        )

    def _install_in_situ_properties(self) -> None:
        """Intervals' interval, Continuous' pre-record, what a manual movie save wrote, and
        the twin's own word on the manual save waiting for a frame."""
        # DE-Server's movie autosave starts at Discard (Camera.cpp:953); deapi's table has On.
        self._values[_property_key("Autosave Movie")]._value = "Off"
        low, high = INTERVAL_TIME_RANGE
        self._plain(
            INTERVAL_TIME_PROPERTY,
            low,
            "Float",
            value_type="Range",
            options=f"{low}, {high}, '{low:g} - {high:g}'",
            category="Basic",
        )
        self._plain(
            PRE_RECORD_PROPERTY,
            0.0,
            "Float",
            value_type="Range",
            options=f"0.0, {PRE_RECORD_LIMIT_S}, '0 - {PRE_RECORD_LIMIT_S:g}'",
            category="Basic",
        )
        self._put(DynamicProperty(PRE_RECORD_MAX_PROPERTY, lambda: PRE_RECORD_LIMIT_S, data_type="Float"))
        self._put(
            DynamicProperty(
                MOVIE_FRAMES_WRITTEN_PROPERTY,
                lambda: self._acq.movie_written if self._acq is not None else 0,
                data_type="Integer",
                category="Basic",
            )
        )
        # DE-Server lists the movie's path (PropertiesName.h:38); the twin writes no file,
        # so it stays empty.
        self._plain(MOVIE_PATH_PROPERTY, "", category="Basic")
        self._put(
            DynamicProperty(
                MANUAL_MOVIE_PENDING_PROPERTY,
                lambda: {"start": "Start", "stop": "Stop"}.get(self.manual_movie_pending, "Idle"),
                category="Simulator",
            )
        )

    def _install_ebsd_properties(self) -> None:
        """``Simulator EBSD ...``: the twin's EBSD geometry (``DigitalTwin.configure_ebsd``), so a
        deapi client can switch the twin to an SEM-EBSD system and set its pattern centre. A
        real DE-Server has none of these: its metadata carries no EBSD geometry."""
        twin = self.twin
        if not callable(getattr(twin, "configure_ebsd", None)):
            return
        from ..ebsd import EbsdGeometry

        def current():
            self._follow_actuator()  # a Meridian's moves have moved the pattern centre
            return twin.ebsd or EbsdGeometry(enabled=False)

        def setter(field):
            def set_field(value):
                if field == "enabled" or isinstance(getattr(EbsdGeometry, field, None), bool):
                    value = _to_bool(value)
                twin.configure_ebsd(current(), **{field: value})

            return set_field

        descriptions = EbsdGeometry.describe()
        for field, label in EBSD_PROPERTIES.items():
            if isinstance(descriptions[field]["default"], bool):
                self._put(
                    DynamicProperty(
                        f"Simulator EBSD {label}",
                        (lambda field=field: "On" if getattr(current(), field) else "Off"),
                        setter(field),
                        category="Simulator",
                        options="On, Off",
                    )
                )
            else:
                self._put(
                    DynamicProperty(
                        f"Simulator EBSD {label}",
                        (lambda field=field: getattr(current(), field)),
                        setter(field),
                        data_type="Float",
                        category="Simulator",
                    )
                )

        def set_beam_kv(value):
            twin.configure_ebsd(current(), beam_kv=float(value))

        # user master pattern: a file on the twin's machine (deapi properties are strings: no upload)
        self._ebsd_master_phase = "Nickel"
        self._ebsd_master_status = "kinematic"

        def set_master_file(value):
            path = str(value).strip()
            try:
                if path:
                    master = twin.set_master_pattern(self._ebsd_master_phase, path)
                    self._ebsd_master_status = (
                        f"{self._ebsd_master_phase}: {path} at {master.kv:g} kV, {master.nbytes / 1e6:.1f} MB"
                    )
                else:
                    twin.clear_master_patterns(self._ebsd_master_phase)
                    self._ebsd_master_status = "kinematic"
            except Exception as exc:  # reported through the status property
                self._ebsd_master_status = f"error: {exc}"
                log.warning("EBSD master pattern %s: %s", path, exc)

        self._put(
            DynamicProperty(
                "Simulator EBSD Master Pattern Phase",
                lambda: self._ebsd_master_phase,
                lambda v: setattr(self, "_ebsd_master_phase", str(v)),
                category="Simulator",
            )
        )
        self._put(
            DynamicProperty(
                "Simulator EBSD Master Pattern File", lambda: "", set_master_file, category="Simulator"
            )
        )
        self._put(
            DynamicProperty(
                "Simulator EBSD Master Pattern Status", lambda: self._ebsd_master_status, category="Simulator"
            )
        )
        self._put(
            DynamicProperty(
                "Simulator EBSD Beam Energy (kV)",
                lambda: twin.column.state().ht_kv,
                set_beam_kv,
                data_type="Float",
                category="Simulator",
            )
        )

    def _install_instrument_properties(self) -> None:
        col = self.twin.column

        def st():
            return col.state()

        def g(name):
            return lambda: col.get(name)

        from ..column.soap import DESERVER_BATCH
        from .temchannel_soap import TemChannelServer

        batcher = TemChannelServer(col, port=0)  # formatter only, never started

        def metadata():
            fields = []
            for key in DESERVER_BATCH:
                val = batcher.batch_field(key)
                if not val:
                    continue
                fields.append(f"{key}={val.replace(';', ',')}")
            return ";".join(fields)

        def project_name():
            s = st()
            return _PROJECT_NAMES.get((col.function_mode, int(s.tem_stem)), "Unknown")

        def binning(axis):
            # DE-Server reports pixel sizes per *binned* pixel: hardware x software binning
            b = 1.0
            for name in (f"Hardware Binning {axis}", f"Binning {axis}"):
                try:
                    b *= float(self[name] or 1)
                except Exception:
                    pass
            return b

        def pixel_nm(axis="X"):
            try:
                px = float(self.twin.calibration.specimen_pixel_nm(st(), self.twin.detector.model))
            except Exception:
                return -1.0
            return px * binning(axis)

        def recip_px():
            try:
                return float(self.twin.calibration.recip_pixel_inv_nm(st(), self.twin.detector.model))
            except Exception:
                return -1.0

        ro = [
            ("Instrument Metadata", metadata, "String"),
            ("Instrument Project Name", project_name, "String"),
            ("Instrument Project Mode", g("ProjectionMode"), "Integer"),
            ("Instrument Project Sub Mode", g("SubMode"), "Integer"),
            ("Instrument Project Magnification", g("Magnification"), "Float"),
            ("Instrument Project Camera Length (centimeters)", g("CameraLength"), "Float"),
            ("Instrument Project TEMorSTEM Mode", g("TemStemMode"), "Integer"),
            ("Instrument Accelerating Voltage (V)", g("HighTension"), "Integer"),
            ("Instrument Screen Position", g("ScreenPosition"), "Integer"),
            ("Instrument Beam Blanking", g("BeamBlank"), "Integer"),
            ("Instrument Stage Position X (micrometers)", g("StageX"), "Float"),
            ("Instrument Stage Position Y (micrometers)", g("StageY"), "Float"),
            ("Instrument Stage Position Z (micrometers)", g("StageZ"), "Float"),
            ("Instrument Stage Tilt Alpha (degrees)", g("StageA"), "Float"),
            ("Instrument Stage Tilt Beta (degrees)", g("StageB"), "Float"),
            ("Instrument Beam Shift X (micrometers)", lambda: col.get("BeamShift")[0], "Float"),
            ("Instrument Beam Shift Y (micrometers)", lambda: col.get("BeamShift")[1], "Float"),
            ("Instrument Image Shift X (micrometers)", lambda: col.get("ImageShift")[0], "Float"),
            ("Instrument Image Shift Y (micrometers)", lambda: col.get("ImageShift")[1], "Float"),
            ("Instrument Defocus (micrometers)", g("Defocus"), "Float"),
            ("Instrument Spot Size", g("SpotSize"), "Integer"),
            ("Instrument Probe Mode", lambda: st().probe_mode.name, "String"),
            ("Instrument Convergence Semi-Angle (mrad)", g("ConvergenceAngle"), "Float"),
            ("Instrument Alpha Selector", g("AlphaSelector"), "Integer"),
            ("Instrument Condenser Aperture Index", g("CondenserApertureIndex"), "Integer"),
            ("Instrument Type", g("InstrumentType"), "String"),
            ("Specimen Pixel Size X (nanometers)", lambda: pixel_nm("X"), "Float"),
            ("Specimen Pixel Size Y (nanometers)", lambda: pixel_nm("Y"), "Float"),
            ("Diffraction Pixel Size X", recip_px, "Float"),
            ("Diffraction Pixel Size Y", recip_px, "Float"),
        ]

        # [twin] aberration corrector (read only): which side(s), and the residual of the
        # probe side (image side when only an image corrector is fitted). Ground truth,
        # from MicroscopeState, so a MirrorColumn shows the real corrector's last reading.
        def corr_ab():
            s = st()
            side = "image" if s.corrector == "image" else "probe"
            return s, side, (s.image_aberrations if side == "image" else s.probe_aberrations)

        def corr_mag(name, scale=1.0):
            def get():
                _, _, ab = corr_ab()
                return abs(complex(ab.get(name, 0j))) * scale

            return get

        def corr_pi4():
            s, _, ab = corr_ab()
            if not ab:
                return 0.0
            from ..column.ceos import pi4_angle_mrad
            from ..optics.aberrations import Aberrations

            return pi4_angle_mrad(Aberrations(ab), s.ht_kv)

        ro += [
            ("Instrument Corrector", lambda: st().corrector, "String"),
            ("Instrument Corrector Residual C1 (nm)", corr_mag("C1"), "Float"),
            ("Instrument Corrector Residual A1 (nm)", corr_mag("A1"), "Float"),
            ("Instrument Corrector Residual B2 (nm)", corr_mag("B2"), "Float"),
            ("Instrument Corrector Residual A2 (nm)", corr_mag("A2"), "Float"),
            ("Instrument Corrector Residual C3 (um)", corr_mag("C3", 1e-3), "Float"),
            ("Instrument Corrector Residual S3 (um)", corr_mag("S3", 1e-3), "Float"),
            ("Instrument Corrector Residual A3 (um)", corr_mag("A3", 1e-3), "Float"),
            ("Instrument Corrector Residual C5 (mm)", corr_mag("C5", 1e-6), "Float"),
            ("Instrument Corrector Pi/4 Angle (mrad)", corr_pi4, "Float"),
        ]
        for name, getter, dt in ro:
            self._put(DynamicProperty(name, getter, data_type=dt, category="Instrument"))
        # Counting cameras: DE-Server's "Centroiding Mode" (Standard | Super-resolution).
        # Super-resolution reads out 2x the ROI each way, and the image size says so.
        if model_counting(self.twin):
            self._centroiding = "Standard"

            def set_centroiding(value):
                v = str(value).strip()
                if v.lower() not in ("standard", "super-resolution"):
                    log.warning("centroiding mode %s not supported", value)
                    return
                self._centroiding = "Super-resolution" if "super" in v.lower() else "Standard"
                self._apply_frame_rate()  # the link carries a super-resolution frame faster

            self._put(
                DynamicProperty(
                    "Centroiding Mode",
                    lambda: self._centroiding,
                    set_centroiding,
                    data_type="String",
                    value_type="Set",
                    options="'Standard*', 'Super-resolution'",
                    default_value="Standard",
                    category="Basic",
                )
            )
            for axis in ("x", "y"):
                orig = self._values.get(f"image_size_{axis}_pixels")
                if orig is None:
                    continue

                def size(orig=orig):
                    n = int(float(orig.value))
                    return (
                        2 * n
                        if (self._centroiding == "Super-resolution" and tuple(self._hw_bin) == (1, 1))
                        else n
                    )

                self._put(DynamicProperty(orig.name, size, data_type="Integer", category=orig.category))

        # Provenance: frames from here are simulated, and by what
        from .. import __version__

        self._put(
            DynamicProperty(
                SIMULATOR_SOURCE_PROPERTY,
                lambda: f"de-twin {__version__}",
                data_type="String",
                category="Twin",
            )
        )

    def _holder_state(self):
        holder = self.twin.holder
        fn = getattr(holder, "state", None)
        if callable(fn):
            return fn()
        from ..state import HolderState

        return HolderState()

    def _get_temperature(self) -> float:
        return float(self._holder_state().temperature_c)

    def _set_temperature(self, value) -> None:
        """Written by autopilot's ServerFurnace: the twin's holder follows it.
        A holder without a temperature channel is swapped for a simulated
        heating holder on the twin's clock (the twin now has a furnace)."""
        holder = self.twin.holder
        if "temperature" not in tuple(getattr(holder, "channels", ())):
            from ..holder import SimHeatingHolder

            holder = SimHeatingHolder(
                reason="created by a deapi temperature write", clock=getattr(self.twin, "clock", None)
            )
            with self.twin.lock:
                self.twin.holder = holder
        holder.set(float(value))

    def _set_specimen(self, value) -> None:
        name = str(value)
        setter = getattr(self.twin, "set_specimen", None)
        if callable(setter):
            setter(name)
        self._specimen_name = name

    def _property_specifications(self, command):
        name = command.command[0].parameter[0].p_string
        prop = self._values.get(_property_key(name))
        if prop is None:
            return (self._ack(command, f"Property not in Server: '{name}'", error=True),)
        vt = str(prop.value_type)
        opts: list = []
        raw = prop.options if isinstance(prop.options, str) else ",".join(map(str, prop.options or []))
        if vt == "Range" and raw:
            parts = raw.split(",")[:2]
            try:
                opts = [float(parts[0]), float(parts[1])]
            except (ValueError, IndexError):
                opts = []
        elif vt == "Set" and raw:
            opts = [o.replace("*", "").replace("'", "").replace("`", "").strip() for o in raw.split(",")]
        read_only = vt in ("ReadOnly", "READ_ONLY", "Read Only", "Server") or getattr(
            prop, "read_only", False
        )
        values = [
            str(prop.data_type),
            vt,
            *opts,
            str(prop.category),
            str(prop.default_value or ""),
            str(prop.value),
            bool(read_only),
        ]
        return (self._ack(command, *values),)
