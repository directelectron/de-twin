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

Where the twin differs from DE-Server, on purpose:

* A command returns at once. DE-Server's property write blocks while it waits, up to 8 s for
  an insertion under way (Grabber.cpp:4508-4518) and as long as it takes for the other axis
  to go idle (ZaberActuator.cpp:276, 743); the twin queues the move to begin when DE-Server
  would have sent it.
* So a command waiting its turn already reads "In Progress": the tilt status of a tilt queued
  behind an insertion, for example, where DE-Server's client would still be inside its write.
* The twin moves in seconds, not at the Zaber's 3 mm/s: a client exercising its
  wait-for-ready path should not wait for real hardware.
* It starts homed and extended at the extend location, where DE-Server's simulated actuator
  starts at home (ZaberActuator::InitSim): a fresh twin acquires at once.
* Only the Engineering properties the model needs are served (the boundary, the beam-axis
  calibration and reading, the tilt limits); speeds, calibration factors, the redefine and
  safe-position properties are not.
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
#: DE-Server holds them as "True"/"False" (Grabber.cpp:1902, 1909, 1925) but serves every value
#: through Property::ToOnOff to a client at command version 2 or later, as deapi is
#: (Camera.cpp:1464-1465, 2589, 2641-2646; Property.cpp:23-31): on the wire they are On/Off.
ON_OFF = ("On", "Off")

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
#: Where Tilt Down stops (MAX_TILT_DEG, ZaberActuator.cpp:847-849): past the safe maximum, which
#: is as far as a reading goes.
TILT_DOWN_LIMIT_DEG = 90.0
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
    """One axis on the clock: a resting value and the moves after it, each
    ``(begins, start, target, speed)``; a later move takes over from an earlier one."""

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

    def began(self, now: float) -> float:
        """When the latest move that has begun began (-inf for none)."""
        return max((move[0] for move in self._moves if move[0] <= now), default=-math.inf)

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

    def drop_waiting(self, now: float) -> None:
        """Forget the moves that have not begun."""
        self._moves = [move for move in self._moves if move[0] <= now]


#: A move's plan: from the axis's value when it begins, its target and speed, or None to refuse.
Plan = Callable[[float], "tuple[float, float] | None"]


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
        self._axes = {"insertion": _Axis(position_mm), "tilt": _Axis(tilt_deg)}
        #: Moves waiting their turn, ``(begins, axis, plan)``, re-planned when a Stop frees them.
        self._waiting: list[tuple[float, str, Plan]] = []
        self._lock = threading.RLock()
        #: DE-Server's m_cameraPosition, which the control's read-back is made from, and the
        #: control property's own value (Grabber.cpp:4555-4583, 4692-4718, 4743-4751).
        self._camera_position = ""
        self._position_control = ""
        self.position_status()
        self._tilt_command = ""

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

    def _position(self, now: float) -> float:
        return self._axes["insertion"].value(now)

    def _tilt(self, now: float) -> float:
        """The tilt as DE-Server reads it: past the safe maximum reads the maximum
        (ZaberActuator.cpp:1324-1335)."""
        return min(self._axes["tilt"].value(now), MAXIMUM_TILT_DEG)

    def position_mm(self) -> float:
        """``Camera Position (mm)``: where the insertion axis is, read as it moves."""
        with self._lock:
            return self._position(self.clock()) if self.position_homed else NOT_HOMED_MM

    def tilt_deg(self) -> float:
        """``Sensor Tilt (deg)``. An axis that has not been homed reads past its safe maximum,
        so it reads the maximum."""
        with self._lock:
            return self._tilt(self.clock()) if self.tilt_homed else MAXIMUM_TILT_DEG

    def moving(self) -> bool:
        """Whether either axis is moving or has a move waiting."""
        with self._lock:
            now = self.clock()
            return any(axis.busy(now) for axis in self._axes.values())

    def _raw_status(self) -> str:
        """ZaberActuator::GetPositionStatus (ZaberActuator.cpp:467-488)."""
        if not self.position_homed:
            return "Not Homed"
        now = self.clock()
        if self._axes["insertion"].busy(now):
            return "In Progress"
        position = self._position(now)
        if position - self.boundary_mm < POSITION_TOLERANCE_MM:
            return "Retracted"
        if position <= EXTENDED_LIMIT_MM:
            return "Extended Far"
        return "Unknown"

    def position_status(self) -> str:
        """``Camera Position Status``: a read also refreshes what the control reads back
        (Grabber.cpp:4743-4751), and "Extended Far" is reported as "Extended"
        (Grabber::AdjustCameraPosStr)."""
        with self._lock:
            self._camera_position = self._raw_status()
            return "Extended" if self._camera_position == "Extended Far" else self._camera_position

    def grabbing_status(self) -> str:
        """The position DE-Server would cache for a grab: m_currCameraPos is the last position
        read while idle (Grabber.cpp:4407-4415)."""
        with self._lock:
            return self._raw_status()

    def position_status_while_grabbing(self, cached: str) -> str:
        """``Camera Position Status`` while the camera grabs: DE-Server answers the cached
        position, not the actuator (Grabber.cpp:4272-4275), and the control reads back from it."""
        with self._lock:
            self._camera_position = cached
            return "Extended" if cached == "Extended Far" else cached

    def position_control(self) -> str:
        """What DE-Server reads back from ``Camera Position Control`` (Grabber.cpp:4692-4718),
        from m_cameraPosition as the last command or Status read left it: "Extend" at the
        extend location, "Retract" at home, the value as written while extended elsewhere or
        under way, and otherwise nothing."""
        with self._lock:
            position = self._position(self.clock())
            current = self._camera_position
            if "Extended" in current:
                if abs(position - self.boundary_mm) < POSITION_TOLERANCE_MM:
                    self._position_control = "Middle"
                elif abs(position - self.extend_location_mm) < POSITION_TOLERANCE_MM:
                    self._position_control = "Extend"
            elif current == "Retracted":
                self._position_control = "Retract" if abs(position - HOME_MM) < POSITION_TOLERANCE_MM else ""
            elif current != "In Progress":
                self._position_control = ""
            return self._position_control

    def tilt_control(self) -> str:
        """``Sensor Tilt Control`` reads back only "Minimum" and "Maximum" (Grabber.cpp:2823-2828)."""
        return self._tilt_command if self._tilt_command in ("Minimum", "Maximum") else ""

    def tilt_control_status(self) -> str:
        """``Sensor Tilt Control Status`` (Grabber::GetSensorTiltControlStatus)."""
        with self._lock:
            if self._axes["tilt"].busy(self.clock()):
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

    # ------------------------------------------------------------ moves
    def _schedule(self, axis: str, plan: Plan, now: float) -> bool:
        """Begin a move when DE-Server would send it: an insertion after one under way (at
        most 8 s) and after the tilt; a tilt after the insertion, taking over from a tilt under
        way (Grabber.cpp:4508-4518; ZaberActuator.cpp:276, 743)."""
        insertion, tilt = self._axes["insertion"], self._axes["tilt"]
        if axis == "insertion":
            begins = min(insertion.arrives(), now + QUEUE_WAIT_S) if insertion.busy(now) else now
            begins = max(begins, tilt.arrives())
        else:
            begins = max(now, insertion.arrives())
        mover = self._axes[axis]
        planned = plan(mover.value(begins))
        if planned is None:
            return False
        mover.move(*planned, begins, now)
        if begins > now:
            self._waiting.append((begins, axis, plan))
        return True

    def stop(self) -> None:
        """Stop the axis in use, as ZaberActuator::Stop stops the activated axis
        (ZaberActuator.cpp:188-194); a move waiting its turn goes ahead from where things
        stopped."""
        now = self.clock()
        active = max(self._axes, key=lambda name: self._axes[name].began(now))
        if self._axes[active].began(now) == -math.inf:
            return
        waiting = [job for job in self._waiting if job[0] > now]
        for axis in self._axes.values():
            axis.drop_waiting(now)
        self._axes[active].stop(now)
        self._waiting = []
        for _, axis, plan in waiting:
            self._schedule(axis, plan, now)

    def command_position(self, command: str) -> bool:
        """A ``Camera Position Control`` command. False for one DE-Server does not offer or does
        not carry out (an axis not homed, or a move towards the wall while not aligned)."""
        command = str(command).strip()
        if command not in POSITION_CONTROLS:
            return False
        with self._lock:
            now = self.clock()
            self._waiting = [job for job in self._waiting if job[0] > now]
            self._position_control = command
            if command == "":
                return True
            # What SetCameraPosition leaves in m_cameraPosition (Grabber.cpp:4496-4583):
            # Extend and Retract name their position, every other command nothing.
            named = {"Extend": "Extended Far", "Retract": "Retracted"}.get(command, "")
            if named and self._raw_status() == named:
                position = self._position(now)
                there = self.extend_location_mm if command == "Extend" else HOME_MM
                if abs(position - there) < POSITION_TOLERANCE_MM:
                    return True
            self._camera_position = named
            if command == "Stop":
                self.stop()
                return True
            if command == "Rehome":
                if not self.vertically_aligned:
                    return False
                if not self.position_homed:
                    self.fault = "None"
                return self._schedule("insertion", lambda _: (HOME_MM, self.speed_mm_per_s), now)
            if not self.position_homed:
                return False
            return self._schedule(
                "insertion", lambda position: self._insertion_target(command, position), now
            )

    def _insertion_target(self, command: str, position: float) -> tuple[float, float] | None:
        """Where a command sends the insertion axis, and how fast; None where DE-Server asks
        about the wall and the twin answers Cancel (ZaberActuator.cpp:273-433, 855-910)."""
        speed = self.speed_mm_per_s
        if command == "Extend":
            return self.extend_location_mm, speed
        if command == "Middle":
            return self.boundary_mm, speed
        if command == "Retract":
            return (HOME_MM, speed) if self.vertically_aligned else None
        if command == "Move To":
            target = self.move_to_mm
            if not self.vertically_aligned and target < self.boundary_mm:
                return None
            return target, speed
        step_speed = speed * STEP_SPEED_FRACTION
        if command == "Step In":
            return min(position + self.step_mm, TRAVEL_LIMIT_MM), step_speed
        # Step Out
        target = max(position - self.step_mm, HOME_MM)
        if not self.vertically_aligned and target < self.boundary_mm:
            return None
        return target, step_speed

    def command_tilt(self, command: str) -> bool:
        """A ``Sensor Tilt Control`` command; False as :meth:`command_position`. DE-Server keeps
        the command whether or not it was carried out (Grabber.cpp:2792-2815)."""
        command = str(command).strip()
        if command not in TILT_CONTROLS:
            return False
        with self._lock:
            now = self.clock()
            self._waiting = [job for job in self._waiting if job[0] > now]
            if command == "":
                return True
            self._tilt_command = command
            if command == "Stop":
                self.stop()
                return True
            speed = self.tilt_speed_deg_per_s
            if command == "Rehome":
                if not self.vertically_aligned:
                    return False
                if not self.tilt_homed:
                    self.fault = "None"
                return self._schedule("tilt", lambda _: (MINIMUM_TILT_DEG, speed), now)
            if not self.tilt_homed:
                return False

            def plan(raw: float) -> tuple[float, float]:
                tilt = min(raw, MAXIMUM_TILT_DEG)  # what GetTilt reads
                target = {
                    "Minimum": MINIMUM_TILT_DEG,
                    "Maximum": MAXIMUM_TILT_DEG,
                    "Tilt Up": max(tilt - self.tilt_step_deg, MINIMUM_TILT_DEG),
                    "Tilt Down": min(tilt + self.tilt_step_deg, TILT_DOWN_LIMIT_DEG),
                    "Tilt To": self.tilt_to_deg,
                }[command]
                if command not in ("Tilt Up", "Tilt Down") and abs(target - tilt) <= TILT_TOLERANCE_DEG:
                    return raw, speed  # within tolerance: TiltTo does not move (ZaberActuator.cpp:758-770)
                return target, speed

            return self._schedule("tilt", plan, now)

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
