"""The Meridian's actuator model: insertion and tilt moves, the faults, and the detector distance."""

import pytest

from de_twin.clock import ManualClock
from de_twin.faces.meridian import (
    BEAM_AXIS_CALIBRATION_MM,
    MAXIMUM_TILT_DEG,
    NOT_HOMED_MM,
    MeridianActuator,
    tilt_insertion_mm,
)


@pytest.fixture
def clock():
    return ManualClock()


@pytest.fixture
def meridian(clock):
    return MeridianActuator(clock, speed_mm_per_s=10.0, tilt_speed_deg_per_s=4.0)


def test_a_fresh_meridian_is_extended_upright_aligned_and_homed(meridian):
    assert meridian.position_status() == "Extended" and meridian.position_control() == "Extend"
    assert meridian.position_mm() == 100.0 and meridian.tilt_deg() == 0.0
    assert meridian.position_homed and meridian.tilt_homed and meridian.vertically_aligned
    assert meridian.tilt_control() == "" and meridian.tilt_control_status() == "Completed"
    assert meridian.beam_axis_mm() == pytest.approx(BEAM_AXIS_CALIBRATION_MM)
    assert meridian.detector_distance_mm() == pytest.approx(BEAM_AXIS_CALIBRATION_MM - 100.0)


def test_a_move_to_passes_through_in_progress_and_the_distance_follows(meridian, clock):
    meridian.move_to_mm = 120.0
    assert meridian.command_position("Move To")
    assert meridian.position_status() == "In Progress" and meridian.position_control() == "Move To"
    clock.advance(1.0)
    assert meridian.position_mm() == pytest.approx(110.0)
    assert meridian.detector_distance_mm() == pytest.approx(BEAM_AXIS_CALIBRATION_MM - 110.0)
    clock.advance(1.0)
    assert meridian.position_status() == "Extended" and meridian.position_mm() == 120.0
    assert meridian.position_control() == "Move To"  # not a resting position: the last value stays


def test_middle_and_retract_read_retracted(meridian, clock):
    assert meridian.command_position("Middle")
    clock.advance(2.0)
    # the boundary is "Retracted", and only home reads back as Retract
    assert meridian.position_mm() == 80.0 and meridian.position_status() == "Retracted"
    assert meridian.position_control() == ""
    assert meridian.command_position("Retract")
    clock.advance(8.0)
    assert meridian.position_status() == "Retracted" and meridian.position_control() == "Retract"
    assert meridian.position_mm() == 0.0


def test_steps_move_by_the_step_size_at_half_speed(meridian, clock):
    meridian.step_mm = 2.0
    assert meridian.command_position("Step In")
    clock.advance(0.2)
    assert meridian.position_mm() == pytest.approx(101.0)
    clock.advance(0.2)
    assert meridian.position_mm() == pytest.approx(102.0) and meridian.position_status() == "Extended"
    assert meridian.command_position("Step Out")
    clock.advance(0.4)
    assert meridian.position_mm() == pytest.approx(100.0)


def test_a_second_move_waits_for_the_first(meridian, clock):
    meridian.move_to_mm = 110.0
    assert meridian.command_position("Move To")
    assert meridian.command_position("Extend")  # queued: DE-Server waits for In Progress to end
    clock.advance(1.0)
    assert meridian.position_mm() == pytest.approx(110.0)
    assert meridian.position_status() == "In Progress"
    clock.advance(1.0)
    assert meridian.position_mm() == pytest.approx(100.0) and meridian.position_control() == "Extend"


def test_stop_freezes_both_axes_where_they_are(meridian, clock):
    assert meridian.command_position("Retract")
    clock.advance(1.0)
    assert meridian.command_position("Stop")
    clock.advance(5.0)
    assert meridian.position_mm() == pytest.approx(90.0) and meridian.position_status() == "Extended"
    meridian.tilt_to_deg = 8.0
    assert meridian.command_tilt("Tilt To")
    clock.advance(1.0)
    assert meridian.command_tilt("Stop")
    assert meridian.tilt_control_status() == "Stopped"
    clock.advance(5.0)
    assert meridian.tilt_deg() == pytest.approx(4.0)


def test_a_tilt_passes_through_in_progress_and_moves_the_beam_axis(meridian, clock):
    meridian.tilt_to_deg = 8.0
    assert meridian.command_tilt("Tilt To")
    assert meridian.tilt_control_status() == "In Progress" and meridian.tilt_control() == ""
    clock.advance(2.0)
    assert meridian.tilt_control_status() == "Completed" and meridian.tilt_deg() == pytest.approx(8.0)
    assert tilt_insertion_mm(8.0) == pytest.approx(2.1729, abs=1e-4)
    assert meridian.beam_axis_mm() == pytest.approx(BEAM_AXIS_CALIBRATION_MM - tilt_insertion_mm(8.0))
    assert meridian.detector_distance_mm() == pytest.approx(meridian.beam_axis_mm() - 100.0)
    assert meridian.command_tilt("Tilt Up")  # up is towards upright
    clock.advance(1.0)
    assert meridian.tilt_deg() == pytest.approx(7.0)
    assert meridian.command_tilt("Tilt Down")
    clock.advance(1.0)
    assert meridian.tilt_deg() == pytest.approx(8.0)
    assert meridian.command_tilt("Maximum") and meridian.tilt_control() == "Maximum"
    clock.advance(30.0)
    assert meridian.tilt_deg() == pytest.approx(MAXIMUM_TILT_DEG)
    # Tilt Down past the safe maximum goes on to 90 deg (MAX_TILT_DEG): it moves, while the
    # reading stays at the safe maximum
    assert meridian.command_tilt("Tilt Down")
    assert meridian.tilt_control_status() == "In Progress"
    assert meridian.tilt_deg() == pytest.approx(MAXIMUM_TILT_DEG)
    clock.advance(1.0)
    assert meridian.tilt_control_status() == "Completed"
    assert meridian.tilt_deg() == pytest.approx(MAXIMUM_TILT_DEG)
    assert meridian.command_tilt("Tilt Up")  # from the reading, not from 90
    clock.advance(1.0)
    assert meridian.tilt_deg() == pytest.approx(MAXIMUM_TILT_DEG - 1.0)
    assert not meridian.command_tilt("Tilt Sideways")


def test_a_tilt_waits_for_the_insertion(meridian, clock):
    assert meridian.command_position("Middle")
    meridian.tilt_to_deg = 4.0
    assert meridian.command_tilt("Tilt To")
    clock.advance(2.0)
    assert meridian.tilt_deg() == 0.0 and meridian.tilt_control_status() == "In Progress"
    clock.advance(1.0)
    assert meridian.tilt_deg() == pytest.approx(4.0)


def test_an_axis_not_homed_refuses_moves_until_rehomed(meridian, clock):
    assert meridian.set_fault("Position Not Homed")
    assert meridian.position_status() == "Not Homed" and meridian.position_control() == ""
    assert meridian.position_mm() == NOT_HOMED_MM
    for command in ("Extend", "Retract", "Middle", "Move To", "Step In", "Step Out"):
        assert not meridian.command_position(command)
    assert meridian.command_position("Rehome")
    assert meridian.fault == "None" and meridian.position_status() == "In Progress"
    clock.advance(10.0)
    assert meridian.position_status() == "Retracted" and meridian.position_mm() == 0.0

    assert meridian.set_fault("Tilt Not Homed")
    assert meridian.tilt_deg() == pytest.approx(MAXIMUM_TILT_DEG)
    for command in ("Minimum", "Maximum", "Tilt Up", "Tilt Down", "Tilt To"):
        assert not meridian.command_tilt(command)
    assert meridian.command_tilt("Rehome") and meridian.tilt_homed
    clock.advance(1.0)
    assert meridian.tilt_deg() == 0.0


def test_a_port_not_aligned_refuses_moves_towards_the_wall(meridian, clock):
    assert meridian.set_fault("Not Vertically Aligned") and not meridian.vertically_aligned
    assert not meridian.command_position("Retract")
    meridian.move_to_mm = 50.0
    assert not meridian.command_position("Move To")  # inside the boundary
    assert not meridian.command_position("Rehome") and not meridian.command_tilt("Rehome")
    meridian.move_to_mm = 150.0
    assert meridian.command_position("Move To")  # outside it
    clock.advance(10.0)
    assert meridian.command_position("Middle")  # DE-Server does not ask for Middle
    clock.advance(10.0)
    assert meridian.position_mm() == 80.0
    assert not meridian.command_position("Step Out")
    assert meridian.set_fault("None") and meridian.command_position("Step Out")
    assert not meridian.set_fault("Meltdown") and meridian.fault == "None"


def test_the_control_reads_back_as_the_last_command_and_status_read_left_it(meridian, clock):
    meridian.move_to_mm = 120.0
    assert meridian.command_position("Move To")
    assert meridian.position_control() == ""  # m_cameraPosition is "" after Move To
    assert meridian.position_status() == "In Progress"
    assert meridian.position_control() == ""  # the written value was already cleared
    clock.advance(5.0)
    assert meridian.command_position("Extend")
    assert meridian.position_control() == "Extend"  # "Extended Far": the written value stays
    clock.advance(5.0)
    assert meridian.position_control() == "Extend"
    assert meridian.command_position("Middle")
    assert meridian.position_control() == ""


def test_stop_stops_the_axis_in_use_and_a_waiting_tilt_goes_ahead(meridian, clock):
    meridian.move_to_mm = 150.0
    assert meridian.command_position("Move To")
    meridian.tilt_to_deg = 4.0
    assert meridian.command_tilt("Tilt To")  # waits for the insertion
    clock.advance(1.0)
    assert meridian.command_position("Stop")
    assert meridian.position_mm() == pytest.approx(110.0)
    clock.advance(1.0)
    assert meridian.tilt_deg() == pytest.approx(4.0)  # went ahead once the insertion stopped
    assert meridian.position_mm() == pytest.approx(110.0)
    meridian.tilt_to_deg = 0.0
    assert meridian.command_tilt("Tilt To")
    clock.advance(0.5)
    assert meridian.command_tilt("Stop")  # the tilt is the axis in use now
    clock.advance(5.0)
    assert meridian.tilt_deg() == pytest.approx(2.0)
    assert meridian.tilt_control_status() == "Stopped"
