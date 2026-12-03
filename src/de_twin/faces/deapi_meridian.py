"""The Meridian's actuator properties a deapi client reads and writes, answered the way
DE-Server answers them (:mod:`de_twin.faces.meridian`), and the twin's EBSD pattern centre
following the camera as it moves.

DE-Server adds these properties only for a camera of type Meridian (Grabber.cpp:70-73,
1900-1954), and on such a camera ``Camera Position Control`` offers the actuator's commands
(Grabber.cpp:1958-1961). The face does the same: :meth:`MeridianMixin._install_meridian` runs
for a twin whose camera is a Meridian (or when the face is told to).

While the camera acquires, DE-Server refuses every write to these properties, Stop included:
none of them is settable during an acquisition (Camera.cpp:1648-1652; the actuator's
properties are added without ``writeableDuringAcqusition``, Grabber.cpp:1900-1961). The face
refuses them too; only the twin's own ``Simulator Actuator Fault`` can be written.
While it grabs, DE-Server answers ``Camera Position Status`` from the position it cached
before the grab, not from the actuator (Grabber.cpp:4272-4275); so does the face.

Pattern centre
--------------
``Detector Distance (mm)`` is the horizontal distance from the beam axis to the sensor's
centre, so an insertion of ``d`` moves the screen ``d`` towards the source. A tilt turns the
screen and moves its centre in by :func:`~de_twin.faces.meridian.tilt_insertion_mm`. When the
twin is in EBSD mode its pattern centre follows: the twin's
:class:`~de_twin.ebsd.EbsdGeometry` (pattern centre and detector tilt) is anchored to the
actuator where it stands when its pattern centre is first seen or set by a client, and every
move changes it as the real screen would move. The geometry follows before any change to it
(the face wraps the twin's ``configure_ebsd``, once a twin whatever the faces on it, and
``TwinDeapiServer.stop`` gives it back), before an acquisition, and once a buffer while an
acquisition runs with the camera moving; a change to other fields (the probe current, say)
keeps the anchor. Writing ``Electron Beam Axis Calibration EBSD (mm)`` moves no screen: as on
DE-Server it shifts the distance and beam-axis readings only (Grabber.h:938,
Grabber.cpp:2951-2965).

At the anchor the twin sets the calibration, unless a client has written one, so that the
detector distance is the screen's distance from the beam. With the sensor upright the twin's
``Pattern Center Z`` (Bruker, in sensor heights) is then the distance over the sensor height,
which is the zstar DE-Server reports (distance / 26.624 mm, ProcProp.cpp:233-245).

Tilt is where the twin and DE-Server part. DE-Server keeps zstar at distance / 26.624 mm at
every tilt, and never moves ``EBSD - Camera Elevation`` with the sensor: its position
callback is only ever called with ``isTilt=false`` (Grabber.cpp:2968-2976, ProcProp.cpp:224),
and on a Meridian the elevation is read only (ProcProp.cpp:180-190). The twin turns its screen
instead, about the screen's own centre, which keeps its height: a larger Sensor Tilt turns the
screen's face down, towards the sample, so it lowers the twin's detector tilt by the same
angle (whose larger values turn the face up). A tilt so moves the pattern centre's y and z,
as de_ebsd's ``pattern_center_after_move(..., screen_face_turns="down")`` predicts, and the
twin's zstar is no longer DE-Server's. DE-Server gives only the horizontal insertion, so the
sensor's centre keeping its height is the instrument's design, not the source's; past the
twin's +-30 deg detector-tilt range the twin's screen stops turning.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import weakref
from contextlib import ExitStack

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
    tilt_insertion_mm,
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
        self._calibration_written = False
        self._wrap_configure_ebsd()

        def meridian():
            return self.actuator

        def refusing(name, apply):
            def setter(value):
                if name != "Simulator Actuator Fault" and self.acquisition_status == "Acquiring":
                    log.warning("%s: not allowed during acquisitions", name)
                elif apply(value) is False:
                    log.warning("%s: %r refused", name, value)

            return setter

        def clamped(attribute, low, high):
            """A float written to a property with limits: read as ``atof`` reads it (0 for
            anything not a number) and held to them (Property.cpp:371-383, 410-413)."""

            def apply(value):
                setattr(meridian(), attribute, min(max(_atof(value), low), high))
                return True

            return apply

        def set_calibration(value):
            self._follow_actuator()  # the screen stays where it is
            self._calibration_written = True
            return clamped("beam_axis_calibration_mm", *BEAM_AXIS_CALIBRATION_LIMITS_MM)(value)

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
                set_calibration,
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

        position_statuses = self._values["camera_position_status"].options
        tilt_range = _range_options(MINIMUM_TILT_DEG, MAXIMUM_TILT_DEG)
        read_only = [
            # Camera Position Status keeps the options camera health gave it (Grabber.cpp:1961).
            (
                "Camera Position Status",
                self._position_status,
                "String",
                position_statuses,
                "Basic",
            ),
            (
                "Camera Position Ready",
                true_false(lambda: meridian().position_homed),
                "String",
                _set_options(TRUE_FALSE),
                "Advanced",
            ),
            ("Camera Position (mm)", lambda: meridian().position_mm(), "Float", "", "Advanced"),
            (
                "Camera Position Vertically Aligned",
                true_false(lambda: meridian().vertically_aligned),
                "String",
                _set_options(TRUE_FALSE),
                "Advanced",
            ),
            (
                "Sensor Tilt Ready",
                true_false(lambda: meridian().tilt_homed),
                "String",
                _set_options(TRUE_FALSE),
                "Advanced",
            ),
            # a read-only range (Grabber.cpp:1930)
            ("Sensor Tilt (deg)", lambda: meridian().tilt_deg(), "Float", tilt_range, "Advanced"),
            (
                "Sensor Tilt Control Status",
                lambda: meridian().tilt_control_status(),
                "String",
                _set_options(TILT_CONTROL_STATUSES),
                "Advanced",
            ),
            ("Sensor Tilt Minimum (deg)", lambda: MINIMUM_TILT_DEG, "Float", "", "Engineering"),
            ("Sensor Tilt Maximum (deg)", lambda: MAXIMUM_TILT_DEG, "Float", "", "Engineering"),
            (
                "Electron Beam Axis (mm)",
                lambda: self._anchored(meridian().beam_axis_mm),
                "Float",
                "",
                "Engineering",
            ),
            (
                "Detector Distance (mm)",
                lambda: self._anchored(meridian().detector_distance_mm),
                "Float",
                "",
                "Advanced",
            ),
        ]
        for name, getter, data_type, options, category in read_only:
            if not options:
                value_type = "AllowAll"
            else:
                value_type = "Range" if options is tilt_range else "Set"
            self._put(
                DynamicProperty(
                    name,
                    getter,
                    data_type=data_type,
                    value_type=value_type,
                    options=options,
                    category=category,
                )
            )

    # ------------------------------------------------------------ pattern centre
    def _anchored(self, reading):
        """A reading that depends on the beam-axis calibration, taken once the twin's EBSD
        geometry has been anchored to the actuator."""
        self._follow_actuator()
        return reading()

    def _wrap_configure_ebsd(self) -> None:
        """Have the twin follow this face's actuator before any change to its EBSD geometry, so
        a change made in process (a GUI, a test, a hosted twin) never takes a move the face has
        not yet followed for a new anchor. One wrapper a twin, whatever the faces on it."""
        self._configure_ebsd = _follow_before_configure(self.twin, self)

    def close_meridian(self) -> None:
        """Stop following: the twin's ``configure_ebsd`` is its own again once no face follows."""
        _stop_following(self.twin, self)

    def _camera_starts_grabbing(self) -> None:
        """Cache the position for the grab, as DE-Server does."""
        if self.actuator is not None:
            self._grabbing_position = self.actuator.grabbing_status()

    def _position_status(self) -> str:
        if self.acquisition_status == "Acquiring" and getattr(self, "_grabbing_position", None):
            return self.actuator.position_status_while_grabbing(self._grabbing_position)
        return self.actuator.position_status()

    def _follow_actuator(self) -> None:
        """Move the twin's EBSD pattern centre (and detector tilt) with the actuator, or anchor
        it to the actuator when a client has set a new pattern centre. Nothing without an
        actuator, outside EBSD mode, or while an axis is not homed (its readings say nothing of
        where the screen is, and the screen has not moved).

        The geometry is read and written under the anchor's lock and then the twin's, so no
        other change to the geometry (a client's, or the column's working distance) lands in
        between and is lost."""
        actuator = self.actuator
        twin = self.twin
        if actuator is None or not callable(getattr(self, "_configure_ebsd", None)):
            return
        if not (actuator.position_homed and actuator.tilt_homed):
            return
        model = twin.detector.model
        height_mm = float(model.sensor_shape[0]) * float(model.pixel_um) / 1000.0
        with self._anchor_lock, twin.lock:
            geometry = getattr(twin, "ebsd", None)
            if geometry is None or not getattr(geometry, "enabled", False):
                return
            anchor = self._anchor
            if anchor is None or _pattern_centre(geometry) != anchor["pattern_centre"]:
                self._anchor = _anchor(geometry, actuator, height_mm, calibrate=not self._calibration_written)
                return
            followed = _moved(geometry, anchor, actuator, height_mm)
            if _pattern_centre(followed) == anchor["pattern_centre"]:
                return
            # Read again just before writing: a pattern centre set meanwhile is a new anchor,
            # and anything else set meanwhile is kept.
            current = twin.ebsd
            if _pattern_centre(current) != anchor["pattern_centre"]:
                self._anchor = _anchor(current, actuator, height_mm, calibrate=not self._calibration_written)
                return
            pcy, pcz, detector_tilt = _pattern_centre(followed)
            written = self._configure_ebsd(current.replace(pcy=pcy, pcz=pcz, detector_tilt_deg=detector_tilt))
            anchor["pattern_centre"] = _pattern_centre(written)


def _follow_before_configure(twin, face):
    """Register ``face`` to follow before the twin's ``configure_ebsd``, wrapping it once; the
    twin's own method, for the face to write with."""
    followers = twin.__dict__.get("_ebsd_followers")
    if followers is None:
        original = getattr(twin, "configure_ebsd", None)
        if not callable(original):
            return None
        followers = weakref.WeakSet()  # a face that is gone follows no more

        def configure_ebsd(*args, **kwargs):
            # every face's anchor lock, in one order, then the twin's (taken inside)
            faces = sorted(followers, key=id)
            with ExitStack() as held:
                for each in faces:
                    held.enter_context(each._anchor_lock)
                for each in faces:
                    each._follow_actuator()
                return original(*args, **kwargs)

        twin._ebsd_followers = followers
        twin._ebsd_configure = original
        twin.configure_ebsd = configure_ebsd
    followers.add(face)
    return twin._ebsd_configure


def _stop_following(twin, face) -> None:
    followers = twin.__dict__.get("_ebsd_followers")
    if followers is None:
        return
    followers.discard(face)
    if not followers:
        del twin.configure_ebsd, twin._ebsd_followers, twin._ebsd_configure


def _atof(value) -> float:
    """C's ``atof``: the number a string starts with, else 0."""
    match = re.match(r"\s*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", str(value))
    return float(match.group(0)) if match else 0.0


def _pattern_centre(geometry) -> tuple[float, float, float]:
    return geometry.pcy, geometry.pcz, geometry.detector_tilt_deg


def _anchor(geometry, actuator: MeridianActuator, height_mm: float, *, calibrate: bool) -> dict:
    """Where the screen's centre is relative to the source, in the vertical plane through the
    beam and the actuator (``h`` towards the detector, ``v`` up), and where the actuator stood.
    With ``calibrate`` the calibration is set so the detector distance is the centre's
    horizontal distance from the beam axis."""
    theta = math.radians(geometry.detector_tilt_deg)
    z_axis = (math.cos(theta), -math.sin(theta))  # source to screen, along the screen normal
    y_axis = (-math.sin(theta), -math.cos(theta))  # down the pattern
    along_z = geometry.pcz * height_mm
    along_y = (0.5 - geometry.pcy) * height_mm
    centre_h = along_z * z_axis[0] + along_y * y_axis[0]
    insertion = tilt_insertion_mm(actuator.tilt_deg())
    if calibrate:
        actuator.beam_axis_calibration_mm = centre_h + actuator.position_mm() + insertion
    return {
        "pattern_centre": _pattern_centre(geometry),
        "centre_h": centre_h,
        "centre_v": along_z * z_axis[1] + along_y * y_axis[1],
        "position_mm": actuator.position_mm(),
        "insertion_mm": insertion,
        "tilt_deg": actuator.tilt_deg(),
        "detector_tilt_deg": geometry.detector_tilt_deg,
    }


def _moved(geometry, anchor: dict, actuator: MeridianActuator, height_mm: float):
    """``geometry`` with the screen moved as the actuator has moved since the anchor: its centre
    in by the insertion and the tilt's extra insertion, turned about itself by the tilt. A larger
    Sensor Tilt turns the face down, towards the sample: a smaller detector tilt."""
    limits = type(geometry).describe()["detector_tilt_deg"]
    tilt = anchor["detector_tilt_deg"] - (actuator.tilt_deg() - anchor["tilt_deg"])
    tilt = min(max(tilt, limits["lo"]), limits["hi"])
    theta = math.radians(tilt)
    centre_h = (
        anchor["centre_h"]
        - (actuator.position_mm() - anchor["position_mm"])
        - (tilt_insertion_mm(actuator.tilt_deg()) - anchor["insertion_mm"])
    )
    centre_v = anchor["centre_v"]
    along_z = centre_h * math.cos(theta) - centre_v * math.sin(theta)
    along_y = -centre_h * math.sin(theta) - centre_v * math.cos(theta)
    return geometry.replace(pcz=along_z / height_mm, pcy=0.5 - along_y / height_mm, detector_tilt_deg=tilt)
