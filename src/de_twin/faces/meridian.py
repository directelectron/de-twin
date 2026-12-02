"""The Meridian's actuator as DE-Server reports it: how far the camera is inserted, how far its
sensor is tilted, and the detector distance that follows from both.

A Meridian is an EBSD camera on a Zaber actuator with two axes (Grabber.cpp:70-73, 1900-1954):
the insertion axis ("ATM", ``Camera Position ... (mm)``, driven through ``Camera Position
Control``) and the tilt axis ("VAC", ``Sensor Tilt ...``, driven through ``Sensor Tilt
Control``). A pure model in DE-Server's vocabulary (Grabber/Grabber.cpp,
ZaberMotion/ZaberActuator.cpp) with no deapi: the deapi face installs it as properties
(:mod:`de_twin.faces.deapi_meridian`). Every reading is a function of the state and the clock,
as in :mod:`de_twin.faces.camera_health`, so a client that polls sees a move pass through
"In Progress" without anything ticking in the background.

Where DE-Server stops to ask the person at the server (a modal message box: a move while an
axis is not homed, or a move towards the chamber wall while the port is not vertically
aligned), the twin answers No: the move is refused and the client sees nothing happen, as a
deapi client of DE-Server does while the box is up.

The twin moves in seconds, not at the Zaber's 3 mm/s: a client exercising its wait-for-ready
path should not wait for real hardware.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable

#: ``Camera Position Control`` on a camera with a Zaber actuator (Grabber.cpp:1959).
POSITION_CONTROLS = ("", "Extend", "Move To", "Middle", "Retract", "Step In", "Step Out", "Stop", "Rehome")
#: ``Sensor Tilt Control`` and ``Sensor Tilt Control Status`` (Grabber.cpp:1933-1934).
TILT_CONTROLS = ("", "Minimum", "Maximum", "Tilt Up", "Tilt Down", "Tilt To", "Stop", "Rehome")
TILT_CONTROL_STATUSES = ("Stopped", "Completed", "In Progress")
#: ``Camera Position Ready``, ``Sensor Tilt Ready`` and ``Camera Position Vertically Aligned``.
TRUE_FALSE = ("True", "False")

#: Insertion, millimetres. Home, and the limit every insertion property is held to
#: (ZaberActuator.h: m_atmHomePosMM, ATM_MAX_EXT_POSITION_MM; Grabber.cpp:1904-1911).
HOME_MM = 0.0
EXTENDED_LIMIT_MM = 191.0
#: The farthest the actuator itself goes (ATM_MAX_EXT_POSITION_UNIT / the calibration factor,
#: ZaberActuator.h): a Step In may pass ``EXTENDED_LIMIT_MM``, and then reads "Unknown".
TRAVEL_LIMIT_MM = 1933312 / 10078.74
#: What an insertion axis that has not been homed reads (ATM_MAX_POSITION_MM).
NOT_HOMED_MM = 201.0
#: Defaults (Grabber.cpp:1904-1911): at or inside the boundary the camera reads "Retracted",
#: and "Middle" moves to it.
BOUNDARY_MM = 80.0
EXTEND_LOCATION_MM = 100.0
STEP_MM = 1.0
MOVE_TO_MM = 0.0
#: How close counts as there (ZaberActuator.cpp:258-271, 474-482).
POSITION_TOLERANCE_MM = 0.1

#: Tilt, degrees. 0 is the sensor upright; the safe maximum is ConvertUnitsToAngle of
#: VAC_SAFE_POSITION_UNIT (ZaberActuator.h, ZaberActuator.cpp:1318-1374).
MINIMUM_TILT_DEG = 0.0
MAXIMUM_TILT_DEG = 89.6998
TILT_STEP_DEG = 1.0
TILT_STEP_LIMITS_DEG = (0.1, 5.0)
TILT_TOLERANCE_DEG = 0.1

#: ``Electron Beam Axis Calibration EBSD (mm)``: the beam axis with the sensor upright
#: (Grabber.h:1226, m_electronBeamAxisCalibrationEBSD).
BEAM_AXIS_CALIBRATION_MM = 150.44
BEAM_AXIS_CALIBRATION_LIMITS_MM = (0.0, 250.0)

#: A Step In or Out runs at ATM_SPEED_LOW, half of ATM_SPEED_NORMAL (ZaberActuator.h).
STEP_SPEED_FRACTION = 0.5
#: DE-Server waits this long for an insertion under way before it sends the next command
#: (Grabber.cpp:4514).
QUEUE_WAIT_S = 8.0

#: ``Simulator Actuator Fault``: a fault a client can inject. A real DE-Server has no such property.
FAULTS = ("None", "Position Not Homed", "Tilt Not Homed", "Not Vertically Aligned")


def tilt_insertion_mm(tilt_deg: float) -> float:
    """How much further the sensor's centre reaches towards the beam when it is tilted from
    upright to ``tilt_deg`` (Grabber::ComputeTiltInsertion, Grabber.cpp:2916-2949)."""
    a, b, de, f, g = 9.0, 5.0, 21.05, 38.0, 12.0
    theta = math.radians(tilt_deg)
    inner = f * f - ((a + b) * math.sin(theta) + g) ** 2
    if inner < 0.0:
        return 0.0
    return de * math.sin(theta) - math.sqrt(f * f - g * g) - b * (1.0 - math.cos(theta)) + math.sqrt(inner)


class _Axis:
    """One axis on the clock: a resting value and the moves queued after it, each
    ``(begins, start, target, speed)``."""

    def __init__(self, value: float):
        self._rest = float(value)
        self._moves: list[tuple[float, float, float, float]] = []

    def value(self, now: float) -> float:
        value = self._rest
        for begins, start, target, speed in self._moves:
            if now < begins:
                break
            travelled = speed * (now - begins)
            value = (
                target
                if travelled >= abs(target - start)
                else start + math.copysign(travelled, target - start)
            )
        return value

    def arrives(self) -> float:
        if not self._moves:
            return -math.inf
        begins, start, target, speed = self._moves[-1]
        return begins + abs(target - start) / speed

    def busy(self, now: float) -> bool:
        return now < self.arrives()

    def move(self, target: float, speed: float, begins: float, now: float) -> None:
        if not self.busy(now):
            self.stop(now)
        start = self.value(begins)
        if abs(target - start) > 1e-6:
            self._moves.append((begins, start, float(target), float(speed)))

    def stop(self, now: float) -> None:
        self._rest = self.value(now)
        self._moves = []


class MeridianActuator:
    """The Meridian's two axes, the faults a client can inject, and the readings DE-Server
    derives from them, on an injected clock.

    ``clock`` is a callable returning seconds (``time.monotonic`` by default; a test passes its
    own). The camera starts homed, extended to the extend location, upright and vertically
    aligned, so a fresh twin acquires at once.
    """

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        *,
        position_mm: float = EXTEND_LOCATION_MM,
        tilt_deg: float = MINIMUM_TILT_DEG,
        speed_mm_per_s: float = 50.0,
        tilt_speed_deg_per_s: float = 20.0,
    ):
        self.clock = clock
        self.speed_mm_per_s = float(speed_mm_per_s)
        self.tilt_speed_deg_per_s = float(tilt_speed_deg_per_s)
        self.boundary_mm = BOUNDARY_MM
        self.extend_location_mm = EXTEND_LOCATION_MM
        self.step_mm = STEP_MM
        self.move_to_mm = MOVE_TO_MM
        self.tilt_step_deg = TILT_STEP_DEG
        self.tilt_to_deg = MINIMUM_TILT_DEG
        self.beam_axis_calibration_mm = BEAM_AXIS_CALIBRATION_MM
        self.fault = "None"
        self._insertion = _Axis(position_mm)
        self._tilt = _Axis(tilt_deg)
        self._position_control = (
            "Extend" if abs(position_mm - EXTEND_LOCATION_MM) < POSITION_TOLERANCE_MM else ""
        )
        self._tilt_command = ""
        self._lock = threading.RLock()

    # ------------------------------------------------------------ readings
    @property
    def position_homed(self) -> bool:
        return self.fault != "Position Not Homed"

    @property
    def tilt_homed(self) -> bool:
        return self.fault != "Tilt Not Homed"

    @property
    def vertically_aligned(self) -> bool:
        return self.fault != "Not Vertically Aligned"

    def position_mm(self) -> float:
        """``Camera Position (mm)``: where the insertion axis is, read as it moves."""
        with self._lock:
            return self._insertion.value(self.clock()) if self.position_homed else NOT_HOMED_MM

    def tilt_deg(self) -> float:
        """``Sensor Tilt (deg)``. An axis that has not been homed reads past its safe maximum,
        which DE-Server clamps to it (ZaberActuator.cpp:1324-1335)."""
        with self._lock:
            return self._tilt.value(self.clock()) if self.tilt_homed else MAXIMUM_TILT_DEG

    def position_status(self) -> str:
        """``Camera Position Status`` (ZaberActuator::GetPositionStatus, then
        Grabber::AdjustCameraPosStr): "Extended Far" is reported as "Extended"."""
        with self._lock:
            if not self.position_homed:
                return "Not Homed"
            if self._insertion.busy(self.clock()):
                return "In Progress"
            position = self.position_mm()
            if position - self.boundary_mm < POSITION_TOLERANCE_MM:
                return "Retracted"
            if position <= EXTENDED_LIMIT_MM:
                return "Extended"
            return "Unknown"

    def position_control(self) -> str:
        """What DE-Server reads back from ``Camera Position Control`` (Grabber.cpp:4692-4718):
        the resting position as a command where it has one, and otherwise the last value,
        which is the command under way while the camera moves."""
        with self._lock:
            status = self.position_status()
            position = self.position_mm()
            if status == "Extended":
                if abs(position - self.boundary_mm) < POSITION_TOLERANCE_MM:
                    self._position_control = "Middle"
                elif abs(position - self.extend_location_mm) < POSITION_TOLERANCE_MM:
                    self._position_control = "Extend"
            elif status == "Retracted":
                self._position_control = "Retract" if abs(position - HOME_MM) < POSITION_TOLERANCE_MM else ""
            elif status != "In Progress":
                self._position_control = ""
            return self._position_control

    def tilt_control(self) -> str:
        """``Sensor Tilt Control`` reads back only "Minimum" and "Maximum" (Grabber.cpp:2823-2828)."""
        return self._tilt_command if self._tilt_command in ("Minimum", "Maximum") else ""

    def tilt_control_status(self) -> str:
        """``Sensor Tilt Control Status`` (Grabber::GetSensorTiltControlStatus)."""
        with self._lock:
            if self._tilt.busy(self.clock()):
                return "In Progress"
            return "Stopped" if self._tilt_command == "Stop" else "Completed"

    def beam_axis_mm(self) -> float:
        """``Electron Beam Axis (mm)``: the calibration less the tilt's extra insertion
        (Grabber::ComputeElectronBeamAxis)."""
        return self.beam_axis_calibration_mm - tilt_insertion_mm(self.tilt_deg())

    def detector_distance_mm(self) -> float:
        """``Detector Distance (mm)``: from the sensor's centre to the beam axis
        (Grabber::GetDetectorDistanceMM)."""
        return self.beam_axis_mm() - self.position_mm()

    # ------------------------------------------------------------ insertion
    def _insertion_begins(self, now: float, *, queue: bool = True) -> float:
        """DE-Server waits up to 8 s for an insertion under way, then for the tilt to finish,
        before it sends an insertion command (Grabber.cpp:4508-4518, ZaberActuator.cpp:276)."""
        begins = now
        if queue and self._insertion.busy(now):
            begins = min(self._insertion.arrives(), now + QUEUE_WAIT_S)
        return max(begins, self._tilt.arrives())

    def command_position(self, command: str) -> bool:
        """A ``Camera Position Control`` command. False for one DE-Server does not offer or does
        not carry out (an axis not homed, or a move towards the wall while not aligned)."""
        command = str(command).strip()
        if command not in POSITION_CONTROLS:
            return False
        with self._lock:
            now = self.clock()
            if command == "":
                return True
            if command == "Stop":
                self._insertion.stop(now)
                self._tilt.stop(now)
                self._position_control = command
                return True
            if command == "Rehome":
                if not self.vertically_aligned:
                    return False
                if not self.position_homed:
                    self.fault = "None"
                begins = self._insertion_begins(now)
                self._insertion.move(HOME_MM, self.speed_mm_per_s, begins, now)
                self._position_control = command
                return True
            if not self.position_homed:
                return False
            begins = self._insertion_begins(now)
            position = self._insertion.value(begins)
            target, speed = self._insertion_target(command, position)
            if target is None:
                return False
            if command in ("Extend", "Retract") and abs(position - target) < POSITION_TOLERANCE_MM:
                return True
            self._insertion.move(target, speed, begins, now)
            self._position_control = command
            return True

    def _insertion_target(self, command: str, position: float) -> tuple[float | None, float]:
        """Where a command sends the insertion axis, and how fast; None where DE-Server asks
        about the wall and the twin answers Cancel (ZaberActuator.cpp:273-433, 855-910)."""
        speed = self.speed_mm_per_s
        if command == "Extend":
            return self.extend_location_mm, speed
        if command == "Middle":
            return self.boundary_mm, speed
        if command == "Retract":
            return (HOME_MM if self.vertically_aligned else None), speed
        if command == "Move To":
            target = self.move_to_mm
            if not self.vertically_aligned and target < self.boundary_mm:
                return None, speed
            return target, speed
        step_speed = speed * STEP_SPEED_FRACTION
        if command == "Step In":
            return min(position + self.step_mm, TRAVEL_LIMIT_MM), step_speed
        # Step Out
        target = max(position - self.step_mm, HOME_MM)
        if not self.vertically_aligned and target < self.boundary_mm:
            return None, step_speed
        return target, step_speed

    # ------------------------------------------------------------ tilt
    def command_tilt(self, command: str) -> bool:
        """A ``Sensor Tilt Control`` command; False as :meth:`command_position`."""
        command = str(command).strip()
        if command not in TILT_CONTROLS:
            return False
        with self._lock:
            now = self.clock()
            if command == "":
                return True
            if command == "Stop":
                self._insertion.stop(now)
                self._tilt.stop(now)
                self._tilt_command = command
                return True
            begins = max(now, self._insertion.arrives())
            if command == "Rehome":
                if not self.vertically_aligned:
                    return False
                if not self.tilt_homed:
                    self.fault = "None"
                self._tilt.move(MINIMUM_TILT_DEG, self.tilt_speed_deg_per_s, begins, now)
                self._tilt_command = command
                return True
            if not self.tilt_homed:
                return False
            tilt = self._tilt.value(begins)
            target = {
                "Minimum": MINIMUM_TILT_DEG,
                "Maximum": MAXIMUM_TILT_DEG,
                "Tilt Up": max(tilt - self.tilt_step_deg, MINIMUM_TILT_DEG),
                "Tilt Down": min(tilt + self.tilt_step_deg, MAXIMUM_TILT_DEG),
                "Tilt To": self.tilt_to_deg,
            }[command]
            if abs(target - tilt) > TILT_TOLERANCE_DEG or command in ("Tilt Up", "Tilt Down"):
                self._tilt.move(target, self.tilt_speed_deg_per_s, begins, now)
            self._tilt_command = command
            return True

    # ------------------------------------------------------------ settings
    def set_fault(self, fault: str) -> bool:
        """Inject a fault, or clear it with "None": an axis that was not homed is homed again
        where it was."""
        fault = str(fault).strip()
        if fault not in FAULTS:
            return False
        with self._lock:
            self.fault = fault
            return True
