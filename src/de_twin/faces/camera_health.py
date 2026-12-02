"""The camera's health as DE-Server reports it: where the camera is, how cold, and what the
System Status says about that.

A pure model, with DE-Server's vocabulary (Grabber.cpp, Constants/Definitions.h) and no deapi:
the deapi face installs it as properties (:mod:`de_twin.faces.deapi_camera_health`). Every
reading is a function of the state and the clock, as DE-Server's getters are, so a client that
polls sees a move or a cool-down progress without anything ticking in the background.

The twin moves and cools in seconds, not the minutes a camera takes: a client exercising its
wait-for-ready path should not wait for real hardware.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

#: ``Camera Position Status`` (Grabber.cpp, PROP_CAMERA_POSITION_STATUS).
POSITION_STATUSES = (
    "Unknown",
    "Retracted",
    "Extended",
    "In Progress",
    "Not Homed",
    "Interlocked",
    "Argument Error",
    "Command Sequence Error",
    "Error",
)
#: ``Camera Position Control`` for a camera without a Zaber actuator, outside engineering mode.
POSITION_CONTROLS = ("", "Retract", "Extend")
#: ``Temperature - Detector Status`` and ``Temperature - Control``.
TEMPERATURE_STATUSES = ("Offline", "Unknown", "Cooled", "Cooling", "Warmed", "Warming", "Heated", "Heating")
TEMPERATURE_CONTROLS = ("Warm Up", "Cool Down", "Heat")
#: ``Temperature - Chilled Water Status`` and ``Vacuum State``.
CHILLED_WATER_STATUSES = ("Unknown", "OK", "Too High", "Invalid")
VACUUM_STATES = ("Offline", "Unknown", "Atmosphere", "Vacuum")

#: DE-Server's setpoint defaults and limits, degrees Celsius (Grabber.h).
COOL_DOWN_SETPOINT_C = -30
COOL_DOWN_LIMITS_C = (-65, 20)
WARM_UP_SETPOINT_C = 25
WARM_UP_LIMITS_C = (21, 25)
HEAT_SETPOINT_C = 25
HEAT_LIMITS_C = (25, 49)
#: How close to a setpoint counts as there (``Temperature - Value Tolerance``).
TEMPERATURE_TOLERANCE_C = 3.0
#: Chilled water above this is too warm to cool the sensor
#: (``Temperature - Chilled Water Threshold``).
CHILLED_WATER_THRESHOLD_C = 34.0

#: ``System Status`` messages (Constants/Definitions.h) for the states the twin models.
STATUS_OK = "OK"
STATUS_CHILLED_WATER_TOO_HIGH = "203 - Chilled water temperature is too high"
STATUS_WAIT_FOR_COOL_DOWN = "204 - Please wait for the camera to cool down"
STATUS_HEATING = "206 - Acquisitions are not allowed when heating"
STATUS_WAIT_FOR_STABILIZE = "210 - Please wait for the temperature to stabilize"
STATUS_DARK_REFERENCE_MISSED = "701 - Please acquire dark reference first."
STATUS_GAIN_REFERENCE_MISSED = "702 - Please acquire gain reference first."

#: ``Simulator Camera Fault``: a fault a client can inject to exercise its fault paths. A real
#: DE-Server has no such property.
FAULTS = ("None", "Interlocked", "Chilled Water Too High", "Atmosphere")
#: The chilled water the twin reports with the "Chilled Water Too High" fault.
HOT_CHILLED_WATER_C = 40.0


class CameraHealth:
    """Position, temperature and the faults a client can inject, on an injected clock.

    ``clock`` is a callable returning seconds (``time.monotonic`` by default; a test passes
    its own). The camera starts extended and cooled unless told otherwise, so a fresh twin
    reads "OK" and acquires at once.
    """

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        *,
        extended: bool = True,
        cooled: bool = True,
        move_s: float = 2.0,
        temperature_rate_c_per_s: float = 30.0,
        ambient_c: float = float(WARM_UP_SETPOINT_C),
        chilled_water_c: float = 20.0,
        humidity_percent: float = 10.0,
    ):
        self.clock = clock
        self.move_s = float(move_s)
        self.temperature_rate_c_per_s = float(temperature_rate_c_per_s)
        self.chilled_water_c = float(chilled_water_c)
        self.humidity_percent = float(humidity_percent)
        self.fault = "None"
        self._lock = threading.RLock()
        self._setpoints = {
            "Cool Down": float(COOL_DOWN_SETPOINT_C),
            "Warm Up": float(WARM_UP_SETPOINT_C),
            "Heat": float(HEAT_SETPOINT_C),
        }
        now = clock()
        # A move: where the camera is headed, the command that sent it there, and when it arrives.
        self._position = "Extended" if extended else "Retracted"
        self._command = "Extend" if extended else "Retract"
        self._arrives_at = now
        # The temperature ramps linearly from (_start_c at _ramp_at) toward the setpoint.
        self._control = "Cool Down" if cooled else "Warm Up"
        self._start_c = self._setpoints["Cool Down"] if cooled else float(ambient_c)
        self._ramp_at = now

    # ------------------------------------------------------------ position
    def position_status(self) -> str:
        with self._lock:
            if self.fault == "Interlocked":
                return "Interlocked"
            if self.clock() < self._arrives_at:
                return "In Progress"
            return self._position

    def position_control(self) -> str:
        """What DE-Server reads back: the resting position as a command, the command under
        way while the camera moves, and nothing while it is in any other state."""
        status = self.position_status()
        if status == "In Progress":
            return self._command
        return {"Retracted": "Retract", "Extended": "Extend"}.get(status, "")

    def move(self, command: str) -> bool:
        """Start an ``Extend`` or ``Retract``. False for a command DE-Server does not offer, or
        while the camera is interlocked; a command for where the camera already is does nothing."""
        command = str(command).strip()
        if command not in POSITION_CONTROLS:
            return False
        with self._lock:
            if self.fault == "Interlocked":
                return False
            if not command:
                return True
            target = "Extended" if command == "Extend" else "Retracted"
            if target == self._position:
                return True
            self._position, self._command = target, command
            self._arrives_at = self.clock() + self.move_s
            return True

    # ------------------------------------------------------------ temperature
    @property
    def temperature_control(self) -> str:
        return self._control

    def setpoint(self, control: str) -> float:
        return self._setpoints[control]

    def temperature_c(self) -> float:
        with self._lock:
            target = self._setpoints[self._control]
            travelled = self.temperature_rate_c_per_s * max(0.0, self.clock() - self._ramp_at)
            if abs(target - self._start_c) <= travelled:
                return target
            return self._start_c + travelled * (1.0 if target > self._start_c else -1.0)

    def _retarget(self, change: Callable[[], None]) -> None:
        with self._lock:
            self._start_c = self.temperature_c()
            self._ramp_at = self.clock()
            change()

    def control_temperature(self, control: str) -> bool:
        """``Warm Up``, ``Cool Down`` or ``Heat``; False for anything else."""
        control = str(control).strip()
        if control not in TEMPERATURE_CONTROLS:
            return False
        self._retarget(lambda: setattr(self, "_control", control))
        return True

    def set_setpoint(self, control: str, value) -> bool:
        """A setpoint within DE-Server's limits for it; False (and unchanged) otherwise."""
        low, high = {"Cool Down": COOL_DOWN_LIMITS_C, "Warm Up": WARM_UP_LIMITS_C, "Heat": HEAT_LIMITS_C}[
            control
        ]
        try:
            value = float(value)
        except (TypeError, ValueError):
            return False
        if not low <= value <= high:
            return False
        self._retarget(lambda: self._setpoints.__setitem__(control, float(round(value))))
        return True

    def temperature_status(self) -> str:
        """DE-Server's reading of the sensor against the control in force: there once within
        tolerance (cooled once the reading has settled at the setpoint)."""
        with self._lock:
            temperature = self.temperature_c()
            setpoint = self._setpoints[self._control]
            if self._control == "Cool Down":
                return "Cooled" if temperature == setpoint else "Cooling"
            if self._control == "Warm Up":
                return "Warmed" if abs(temperature - setpoint) <= TEMPERATURE_TOLERANCE_C else "Warming"
            return "Heated" if temperature >= setpoint - TEMPERATURE_TOLERANCE_C else "Heating"

    # ------------------------------------------------------------ environment
    def chilled_water_temperature_c(self) -> float:
        return HOT_CHILLED_WATER_C if self.fault == "Chilled Water Too High" else self.chilled_water_c

    def chilled_water_status(self) -> str:
        return "Too High" if self.chilled_water_temperature_c() > CHILLED_WATER_THRESHOLD_C else "OK"

    def vacuum_state(self) -> str:
        return "Atmosphere" if self.fault == "Atmosphere" else "Vacuum"

    def humidity(self) -> str:
        """``Humidity (%RH)``: DE-Server formats it with ``std::to_string``."""
        return f"{self.humidity_percent:.6f}"

    def set_fault(self, fault: str) -> bool:
        fault = str(fault).strip()
        if fault not in FAULTS:
            return False
        self.fault = fault
        return True

    # ------------------------------------------------------------ status
    def status(self) -> str:
        """The camera's part of ``System Status`` (``Grabber::GetSystemStatus``): the
        temperature, then OK. The position is not part of it, on DE-Server either."""
        with self._lock:
            temperature = self.temperature_status()
            if temperature == "Cooling":
                if self.chilled_water_status() == "Too High":
                    return STATUS_CHILLED_WATER_TOO_HIGH
                return STATUS_WAIT_FOR_COOL_DOWN
            if temperature in ("Heating", "Heated"):
                return STATUS_HEATING
            if (
                temperature == "Warming"
                and self.temperature_c() > TEMPERATURE_TOLERANCE_C + self._setpoints["Warm Up"]
            ):
                return STATUS_WAIT_FOR_STABILIZE
            return STATUS_OK
