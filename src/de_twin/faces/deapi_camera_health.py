"""The camera-health properties a deapi client reads: position, temperature, vacuum, licenses and
``System Status``, answered the way DE-Server answers them (:mod:`de_twin.faces.camera_health`)."""

from __future__ import annotations

import logging

from ..state import ExposureMode
from .camera_health import (
    CHILLED_WATER_STATUSES,
    COOL_DOWN_LIMITS_C,
    COOL_DOWN_SETPOINT_C,
    FAULTS,
    HEAT_LIMITS_C,
    HEAT_SETPOINT_C,
    POSITION_CONTROLS,
    POSITION_STATUSES,
    STATUS_DARK_REFERENCE_MISSED,
    STATUS_GAIN_REFERENCE_MISSED,
    STATUS_OK,
    TEMPERATURE_CONTROLS,
    TEMPERATURE_STATUSES,
    VACUUM_STATES,
    WARM_UP_LIMITS_C,
    WARM_UP_SETPOINT_C,
    CameraHealth,
)
from .deapi_compat import DynamicProperty
from .deapi_request import camera_in_scan

log = logging.getLogger(__name__)

#: The licenses DE-Server reports, all valid on the twin.
LICENSE_PROPERTIES = (
    "License - 4D STEM Workflow",
    "License - Event Counting",
    "License - HDR Readout Modes",
    "License - In Situ Workflow",
)
LICENSE_VALID = "Valid (Perpetual)"
#: The exposure modes that need a dark reference, and those that also need a gain reference,
#: with DE-Server's default ``Image Processing - Flatfield Correction`` of "Dark and Gain"
#: (``Params::NeedDarkRef`` / ``NeedGainRef``).
NEEDS_DARK = (ExposureMode.TRIAL, ExposureMode.GAIN, ExposureMode.NORMAL, ExposureMode.VACUUM)
NEEDS_GAIN = (ExposureMode.NORMAL, ExposureMode.VACUUM)


def _set_options(values, default: str = "") -> str:
    return ", ".join(f"'{value}{'*' if value == default and value else ''}'" for value in values)


def _range_options(limits) -> str:
    low, high = limits
    return f"{float(low)}, {float(high)}, '{low} - {high}'"


class CameraHealthMixin:
    """``Camera Position ...``, ``Temperature - ...``, ``Vacuum State``, ``Humidity (%RH)``,
    ``License - ...``, ``System Status`` and the twin's ``Simulator Camera Fault``."""

    def _install_camera_health(self) -> None:
        self.camera_health = CameraHealth()

        def refusing(name, apply):
            def setter(value):
                if not apply(value):
                    log.warning("%s: %r refused", name, value)

            return setter

        def health():
            return self.camera_health

        settable = [
            (
                "Camera Position Control",
                lambda: health().position_control(),
                lambda value: health().move(value),
                "String",
                "Set",
                _set_options(POSITION_CONTROLS),
                "",
                "Basic",
            ),
            (
                "Temperature - Control",
                lambda: health().temperature_control,
                lambda value: health().control_temperature(value),
                "String",
                "Set",
                _set_options(TEMPERATURE_CONTROLS),
                "",
                "Advanced",
            ),
            (
                "Temperature - Cool Down Setpoint (Celsius)",
                lambda: health().setpoint("Cool Down"),
                lambda value: health().set_setpoint("Cool Down", value),
                "Integer",
                "Range",
                _range_options(COOL_DOWN_LIMITS_C),
                str(COOL_DOWN_SETPOINT_C),
                "Engineering",
            ),
            (
                "Temperature - Warm Up Setpoint (Celsius)",
                lambda: health().setpoint("Warm Up"),
                lambda value: health().set_setpoint("Warm Up", value),
                "Integer",
                "Range",
                _range_options(WARM_UP_LIMITS_C),
                str(WARM_UP_SETPOINT_C),
                "Engineering",
            ),
            (
                "Temperature - Heat Setpoint (Celsius)",
                lambda: health().setpoint("Heat"),
                lambda value: health().set_setpoint("Heat", value),
                "Integer",
                "Range",
                _range_options(HEAT_LIMITS_C),
                str(HEAT_SETPOINT_C),
                "Advanced",
            ),
            (
                "Simulator Camera Fault",
                lambda: health().fault,
                lambda value: health().set_fault(value),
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
        read_only = [
            (
                "Camera Position Status",
                lambda: health().position_status(),
                "String",
                POSITION_STATUSES,
                "Basic",
            ),
            (
                "Temperature - Detector Status",
                lambda: health().temperature_status(),
                "String",
                TEMPERATURE_STATUSES,
                "Advanced",
            ),
            ("Temperature - Detector (Celsius)", lambda: health().temperature_c(), "Integer", (), "Advanced"),
            (
                "Temperature - Chilled Water (Celsius)",
                lambda: health().chilled_water_temperature_c(),
                "Float",
                (),
                "Advanced",
            ),
            (
                "Temperature - Chilled Water Status",
                lambda: health().chilled_water_status(),
                "String",
                CHILLED_WATER_STATUSES,
                "Advanced",
            ),
            ("Vacuum State", lambda: health().vacuum_state(), "String", VACUUM_STATES, "Advanced"),
            ("Humidity (%RH)", lambda: health().humidity(), "String", (), "Engineering"),
            ("System Status", self.system_status, "String", (), "Basic"),
        ]
        read_only += [(name, lambda: LICENSE_VALID, "String", (), "Basic") for name in LICENSE_PROPERTIES]
        for name, getter, data_type, options, category in read_only:
            self._put(
                DynamicProperty(
                    name,
                    getter,
                    data_type=data_type,
                    # DE-Server lists a read-only property's options and flags it read only;
                    # deapi's client knows no "ReadOnly" allowable type.
                    value_type="Set" if options else "AllowAll",
                    options=_set_options(options),
                    category=category,
                )
            )

    def system_status(self) -> str:
        """DE-Server's ``System Status`` for what the twin models: the camera's own status
        (its temperature), then a reference the current settings need and do not have, else OK."""
        status = self.camera_health.status()
        return status if status != STATUS_OK else self._reference_status()

    def _reference_status(self) -> str:
        """701/702 as ``Processor::GetSystemStatus`` composes them, against the references the
        face corrects with. With ``Simulator Auto References`` On a missing one is measured on
        first use, so none is ever missing."""
        processor = getattr(self.twin, "processor", None)
        if processor is None or self.auto_references or not camera_in_scan(self.__getitem__):
            return STATUS_OK
        request = self.request()
        if request.exposure_mode not in NEEDS_DARK:
            return STATUS_OK
        references = processor.lookup(request)
        if references is None:
            return STATUS_DARK_REFERENCE_MISSED
        if request.exposure_mode in NEEDS_GAIN and references.gain is None:
            return STATUS_GAIN_REFERENCE_MISSED
        return STATUS_OK
