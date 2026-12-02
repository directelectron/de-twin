"""The camera's health model: position moves, temperature ramps and DE-Server's System Status."""

import pytest

from de_twin.clock import ManualClock
from de_twin.faces.camera_health import (
    STATUS_CHILLED_WATER_TOO_HIGH,
    STATUS_HEATING,
    STATUS_OK,
    STATUS_WAIT_FOR_COOL_DOWN,
    STATUS_WAIT_FOR_STABILIZE,
    CameraHealth,
)


@pytest.fixture
def clock():
    return ManualClock()


def test_a_fresh_camera_is_extended_cooled_and_ok(clock):
    health = CameraHealth(clock)
    assert health.position_status() == "Extended" and health.position_control() == "Extend"
    assert health.temperature_status() == "Cooled" and health.temperature_c() == -30
    assert health.vacuum_state() == "Vacuum" and health.chilled_water_status() == "OK"
    assert health.status() == STATUS_OK


def test_extend_passes_through_in_progress(clock):
    health = CameraHealth(clock, extended=False, move_s=2.0)
    assert health.position_status() == "Retracted" and health.position_control() == "Retract"
    assert health.move("Extend")
    assert health.position_status() == "In Progress" and health.position_control() == "Extend"
    clock.advance(1.9)
    assert health.position_status() == "In Progress"
    clock.advance(0.2)
    assert health.position_status() == "Extended"
    assert health.move("Retract")
    assert health.position_status() == "In Progress" and health.position_control() == "Retract"
    clock.advance(2.0)
    assert health.position_status() == "Retracted"


def test_a_move_to_where_the_camera_is_does_nothing_and_others_are_refused(clock):
    health = CameraHealth(clock)
    assert health.move("Extend") and health.position_status() == "Extended"
    assert health.move("") and health.position_status() == "Extended"
    assert not health.move("Middle")
    assert health.position_status() == "Extended"


def test_cool_down_ramps_to_the_setpoint(clock):
    health = CameraHealth(clock, cooled=False, temperature_rate_c_per_s=10.0)
    assert health.temperature_status() == "Warmed" and health.temperature_c() == 25
    assert health.status() == STATUS_OK
    assert health.control_temperature("Cool Down")
    assert health.temperature_status() == "Cooling"
    assert health.status() == STATUS_WAIT_FOR_COOL_DOWN
    clock.advance(3.0)
    assert health.temperature_c() == pytest.approx(-5.0)
    clock.advance(2.4)
    assert health.temperature_status() == "Cooling"  # within tolerance, not yet settled
    clock.advance(0.2)
    assert health.temperature_status() == "Cooled" and health.temperature_c() == -30
    assert health.status() == STATUS_OK


def test_a_new_setpoint_ramps_on_from_where_the_sensor_is(clock):
    health = CameraHealth(clock, temperature_rate_c_per_s=10.0)
    assert health.set_setpoint("Cool Down", -40)
    assert health.temperature_status() == "Cooling"
    clock.advance(1.0)
    assert health.temperature_status() == "Cooled" and health.temperature_c() == -40
    assert not health.set_setpoint("Cool Down", -80)  # below DE-Server's limit
    assert not health.set_setpoint("Heat", 60)
    assert health.setpoint("Cool Down") == -40 and health.setpoint("Heat") == 25


def test_heat_then_warm_up_reports_heating_and_stabilize(clock):
    health = CameraHealth(clock, temperature_rate_c_per_s=10.0)
    assert health.set_setpoint("Heat", 45)
    assert health.control_temperature("Heat")
    assert health.temperature_status() == "Heating" and health.status() == STATUS_HEATING
    clock.advance(10.0)
    assert health.temperature_status() == "Heated" and health.status() == STATUS_HEATING
    assert health.control_temperature("Warm Up")
    assert health.temperature_status() == "Warming" and health.status() == STATUS_WAIT_FOR_STABILIZE
    clock.advance(2.0)
    assert health.temperature_status() == "Warmed" and health.status() == STATUS_OK
    assert not health.control_temperature("Freeze")
    assert health.temperature_control == "Warm Up"


def test_faults(clock):
    health = CameraHealth(clock, extended=False, cooled=False)
    assert health.set_fault("Interlocked")
    assert health.position_status() == "Interlocked" and health.position_control() == ""
    assert not health.move("Extend")
    assert health.set_fault("None")
    assert health.position_status() == "Retracted"
    assert health.set_fault("Chilled Water Too High")
    assert health.chilled_water_status() == "Too High"
    health.control_temperature("Cool Down")
    assert health.status() == STATUS_CHILLED_WATER_TOO_HIGH
    assert health.set_fault("Atmosphere") and health.vacuum_state() == "Atmosphere"
    assert not health.set_fault("Meltdown") and health.fault == "Atmosphere"
