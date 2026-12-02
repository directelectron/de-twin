"""The Meridian's actuator properties a deapi client reads and writes, answered the way
DE-Server answers them (:mod:`de_twin.faces.meridian`), and the twin's EBSD pattern centre
following the camera as it moves.

DE-Server adds these properties only for a camera of type Meridian (Grabber.cpp:70-73,
1900-1954), and on such a camera ``Camera Position Control`` offers the actuator's commands
(Grabber.cpp:1958-1961). The face does the same: :meth:`MeridianMixin._install_meridian` runs
for a twin whose camera is a Meridian (or when the face is told to).

Pattern centre
--------------
``Detector Distance (mm)`` is the horizontal distance from the beam axis to the sensor's
centre, so an insertion of ``d`` moves the screen ``d`` towards the source. A tilt turns the
screen and moves its centre in by :func:`~de_twin.faces.meridian.tilt_insertion_mm`. When the
twin is in EBSD mode its pattern centre follows: the twin's
:class:`~de_twin.ebsd.EbsdGeometry` (pattern centre and detector tilt) is anchored to the
actuator where it stands when the geometry is first seen or changed by a client, and every
move changes it as the real screen would move. Sensor Tilt is taken as the twin's detector
tilt (DE-Server reports it as ``EBSD - Camera Elevation``, ProcProp.cpp:222-232), so a tilt
changes the twin's detector tilt by the same angle; past the twin's detector-tilt range the
twin's screen stops turning.

At the anchor the twin sets ``Electron Beam Axis Calibration EBSD (mm)`` so that the
detector distance is the source-to-screen distance of the twin's geometry, as DE-Server
assumes when it derives ``EBSD - zstar`` from it (ProcProp.cpp:233-245): with the sensor
upright, ``Pattern Center Z`` (Bruker, in sensor heights) is the detector distance over the
sensor height.
"""

from __future__ import annotations

import logging
import math
import threading

from .deapi_compat import DynamicProperty
from .meridian import (
    BEAM_AXIS_CALIBRATION_LIMITS_MM,
    EXTENDED_LIMIT_MM,
    FAULTS,
    HOME_MM,
    MAXIMUM_TILT_DEG,
    MINIMUM_TILT_DEG,
    POSITION_CONTROLS,
    TILT_CONTROL_STATUSES,
    TILT_CONTROLS,
    TILT_STEP_LIMITS_DEG,
    TRUE_FALSE,
    MeridianActuator,
)

log = logging.getLogger(__name__)

#: The camera type DE-Server gives a Zaber actuator (Grabber.cpp:70-73).
ACTUATED_CAMERA = "MERIDIAN"


def _set_options(values, default: str = "") -> str:
    return ", ".join(f"'{value}{'*' if value == default and value else ''}'" for value in values)


def _range_options(low: float, high: float) -> str:
    return f"{float(low)}, {float(high)}, '{low} - {high}'"


def has_actuator(twin) -> bool:
    """Whether DE-Server would drive this twin's camera on a Zaber actuator."""
    model = getattr(getattr(twin, "detector", None), "model", None)
    return str(getattr(model, "de_model", "")).upper() == ACTUATED_CAMERA


class MeridianMixin:
    """``Camera Position ...`` for an actuator, ``Sensor Tilt ...``, ``Electron Beam Axis ...``,
    ``Detector Distance (mm)`` and the twin's ``Simulator Actuator Fault``."""

    actuator: MeridianActuator | None = None

    def _install_meridian(self, actuator: bool | None = None) -> None:
        """Install the actuator's properties when ``actuator`` is True, or (None) when the
        twin's camera is a Meridian."""
        if not (has_actuator(self.twin) if actuator is None else actuator):
            self.actuator = None
            return
        self.actuator = MeridianActuator()
        self._anchor = None
        self._anchor_lock = threading.RLock()

        def meridian():
            return self.actuator

        def refusing(name, apply):
            def setter(value):
                if apply(value) is False:
                    log.warning("%s: %r refused", name, value)

            return setter

        def clamped(attribute, low, high):
            """A float written to a property with limits is held to them (Property.cpp:371-383)."""

            def apply(value):
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    return False
                setattr(meridian(), attribute, min(max(value, low), high))
                return True

            return apply

        settable = [
            (
                "Camera Position Control",
                lambda: meridian().position_control(),
                lambda value: meridian().command_position(value),
                "String",
                "Set",
                _set_options(POSITION_CONTROLS),
                "",
                "Basic",
            ),
            (
                "Camera Position Extend Location (mm)",
                lambda: meridian().extend_location_mm,
                clamped("extend_location_mm", HOME_MM, EXTENDED_LIMIT_MM),
                "Float",
                "Range",
                _range_options(HOME_MM, EXTENDED_LIMIT_MM),
                "100.0",
                "Advanced",
            ),
            (
                "Camera Position Step Size (mm)",
                lambda: meridian().step_mm,
                clamped("step_mm", 0.01, EXTENDED_LIMIT_MM - HOME_MM),
                "Float",
                "Range",
                _range_options(0.01, EXTENDED_LIMIT_MM - HOME_MM),
                "1.0",
                "Advanced",
            ),
            (
                "Camera Position ATM Move To (mm)",
                lambda: meridian().move_to_mm,
                clamped("move_to_mm", HOME_MM, EXTENDED_LIMIT_MM),
                "Float",
                "Range",
                _range_options(HOME_MM, EXTENDED_LIMIT_MM),
                "0.0",
                "Advanced",
            ),
            (
                "Camera Position Boundary (mm)",
                lambda: meridian().boundary_mm,
                clamped("boundary_mm", HOME_MM, EXTENDED_LIMIT_MM),
                "Float",
                "Range",
                _range_options(HOME_MM, EXTENDED_LIMIT_MM),
                "80.0",
                "Engineering",
            ),
            (
                "Sensor Tilt Control",
                lambda: meridian().tilt_control(),
                lambda value: meridian().command_tilt(value),
                "String",
                "Set",
                _set_options(TILT_CONTROLS),
                "",
                "Advanced",
            ),
            (
                "Sensor Tilt Step Size (deg)",
                lambda: meridian().tilt_step_deg,
                clamped("tilt_step_deg", *TILT_STEP_LIMITS_DEG),
                "Float",
                "Range",
                _range_options(*TILT_STEP_LIMITS_DEG),
                "1.0",
                "Advanced",
            ),
            (
                "Sensor Tilt To (deg)",
                lambda: meridian().tilt_to_deg,
                clamped("tilt_to_deg", MINIMUM_TILT_DEG, MAXIMUM_TILT_DEG),
                "Float",
                "Range",
                _range_options(MINIMUM_TILT_DEG, MAXIMUM_TILT_DEG),
                "0.0",
                "Advanced",
            ),
            (
                "Electron Beam Axis Calibration EBSD (mm)",
                lambda: self._anchored(lambda: meridian().beam_axis_calibration_mm),
                clamped("beam_axis_calibration_mm", *BEAM_AXIS_CALIBRATION_LIMITS_MM),
                "Float",
                "Range",
                _range_options(*BEAM_AXIS_CALIBRATION_LIMITS_MM),
                "150.44",
                "Engineering",
            ),
            (
                "Simulator Actuator Fault",
                lambda: meridian().fault,
                lambda value: meridian().set_fault(value),
                "String",
                "Set",
                _set_options(FAULTS, "None"),
                "None",
                "Simulator",
            ),
        ]
        for name, getter, apply, data_type, value_type, options, default, category in settable:
            self._put(
                DynamicProperty(
                    name,
                    getter,
                    refusing(name, apply),
                    data_type=data_type,
                    value_type=value_type,
                    options=options,
                    default_value=default,
                    category=category,
                )
            )

        def true_false(flag):
            return lambda: "True" if flag() else "False"

        read_only = [
            ("Camera Position Status", lambda: meridian().position_status(), "String", None, "Basic"),
            (
                "Camera Position Ready",
                true_false(lambda: meridian().position_homed),
                "String",
                TRUE_FALSE,
                "Advanced",
            ),
            ("Camera Position (mm)", lambda: meridian().position_mm(), "Float", (), "Advanced"),
            (
                "Camera Position Vertically Aligned",
                true_false(lambda: meridian().vertically_aligned),
                "String",
                TRUE_FALSE,
                "Advanced",
            ),
            (
                "Sensor Tilt Ready",
                true_false(lambda: meridian().tilt_homed),
                "String",
                TRUE_FALSE,
                "Advanced",
            ),
            ("Sensor Tilt (deg)", lambda: meridian().tilt_deg(), "Float", (), "Advanced"),
            (
                "Sensor Tilt Control Status",
                lambda: meridian().tilt_control_status(),
                "String",
                TILT_CONTROL_STATUSES,
                "Advanced",
            ),
            ("Sensor Tilt Minimum (deg)", lambda: MINIMUM_TILT_DEG, "Float", (), "Engineering"),
            ("Sensor Tilt Maximum (deg)", lambda: MAXIMUM_TILT_DEG, "Float", (), "Engineering"),
            (
                "Electron Beam Axis (mm)",
                lambda: self._anchored(meridian().beam_axis_mm),
                "Float",
                (),
                "Engineering",
            ),
            (
                "Detector Distance (mm)",
                lambda: self._anchored(meridian().detector_distance_mm),
                "Float",
                (),
                "Advanced",
            ),
        ]
        position_statuses = self._values["camera_position_status"].options
        for name, getter, data_type, options, category in read_only:
            self._put(
                DynamicProperty(
                    name,
                    getter,
                    data_type=data_type,
                    value_type="Set" if options != () else "AllowAll",
                    # Camera Position Status keeps the options camera health gave it.
                    options=position_statuses if options is None else _set_options(options),
                    category=category,
                )
            )

    # ------------------------------------------------------------ pattern centre
    def _anchored(self, reading):
        """A reading that depends on the beam-axis calibration, taken once the twin's EBSD
        geometry has been anchored to the actuator."""
        self._follow_actuator()
        return reading()

    def _follow_actuator(self) -> None:
        """Move the twin's EBSD pattern centre (and detector tilt) with the actuator, or anchor
        the geometry to it when a client has set a new one. Nothing without an actuator or
        outside EBSD mode."""
        actuator = self.actuator
        twin = self.twin
        geometry = getattr(twin, "ebsd", None)
        if actuator is None or geometry is None or not getattr(geometry, "enabled", False):
            return
        if not (actuator.position_homed and actuator.tilt_homed):
            return  # its readings say nothing of where the screen is, and the screen has not moved
        if not callable(getattr(twin, "configure_ebsd", None)):
            return
        height_mm = float(twin.detector.model.sensor_shape[0]) * float(twin.detector.model.pixel_um) / 1000.0
        with self._anchor_lock:
            anchor = self._anchor
            if anchor is None or geometry != anchor["written"]:
                self._anchor = self._anchor_geometry(geometry, actuator, height_mm)
                return
            followed = _moved_geometry(anchor, actuator, height_mm)
            if followed != geometry:
                anchor["written"] = twin.configure_ebsd(followed)

    @staticmethod
    def _anchor_geometry(geometry, actuator: MeridianActuator, height_mm: float) -> dict:
        """Where the screen's centre is relative to the source, in the vertical plane through
        the beam and the actuator (``h`` towards the detector, ``v`` up), with the calibration
        set so the detector distance is its horizontal distance from the beam axis."""
        theta = math.radians(geometry.detector_tilt_deg)
        z_axis = (math.cos(theta), -math.sin(theta))  # source to screen, along the screen normal
        y_axis = (-math.sin(theta), -math.cos(theta))  # down the pattern
        along_z = geometry.pcz * height_mm
        along_y = (0.5 - geometry.pcy) * height_mm
        centre_h = along_z * z_axis[0] + along_y * y_axis[0]
        centre_v = along_z * z_axis[1] + along_y * y_axis[1]
        actuator.beam_axis_calibration_mm = centre_h + actuator.position_mm() + _insertion(actuator)
        return {
            "written": geometry,
            "centre_v": centre_v,
            "tilt_deg": actuator.tilt_deg(),
            "detector_tilt_deg": geometry.detector_tilt_deg,
        }


def _insertion(actuator: MeridianActuator) -> float:
    return actuator.beam_axis_calibration_mm - actuator.beam_axis_mm()


def _moved_geometry(anchor: dict, actuator: MeridianActuator, height_mm: float):
    """The anchored geometry with the screen's centre at the actuator's detector distance from
    the beam axis, turned by the tilt since the anchor."""
    geometry = anchor["written"]
    limits = type(geometry).describe()["detector_tilt_deg"]
    tilt = anchor["detector_tilt_deg"] + actuator.tilt_deg() - anchor["tilt_deg"]
    tilt = min(max(tilt, limits["lo"]), limits["hi"])
    theta = math.radians(tilt)
    centre_h = actuator.detector_distance_mm()
    centre_v = anchor["centre_v"]
    along_z = centre_h * math.cos(theta) - centre_v * math.sin(theta)
    along_y = -centre_h * math.sin(theta) - centre_v * math.cos(theta)
    return geometry.replace(
        pcz=along_z / height_mm,
        pcy=0.5 - along_y / height_mm,
        detector_tilt_deg=tilt,
    )
