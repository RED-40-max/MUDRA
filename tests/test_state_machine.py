"""Tests for gesture confirmation, hysteresis, and lost-hand recovery."""

import pytest

from mudra.gestures.recognizer import (
    GESTURE_NONE,
    GESTURE_OPEN_HAND,
    GESTURE_PINCH,
    GestureRecognition,
)
from mudra.gestures.state_machine import (
    EVENT_OPEN_HAND_DETECTED,
    EVENT_PINCH_ENDED,
    EVENT_PINCH_STARTED,
    GestureStateMachine,
)


def _frame(gesture: str, distance: float | None, present: bool = True) -> GestureRecognition:
    return GestureRecognition(
        gesture=gesture,
        pinch_distance=distance,
        index_tip=None,
        finger_extensions={},
        hand_present=present,
    )


def _pinch(distance: float = 0.1) -> GestureRecognition:
    # The label is intentionally not PINCH. Activation must follow the distance.
    return _frame(GESTURE_NONE, distance)


def _feed(machine: GestureStateMachine, sample: GestureRecognition, count: int):
    events = []
    for _ in range(count):
        events = machine.update(sample)
    return events


def test_gesture_confirms_only_after_consecutive_frames():
    machine = GestureStateMachine(3, 0.25, 0.35)
    assert machine.update(_pinch()) == []
    assert machine.update(_pinch()) == []
    events = machine.update(_pinch())
    assert [event.name for event in events] == [EVENT_PINCH_STARTED]
    assert machine.confirmed_gesture == GESTURE_PINCH


def test_a_broken_streak_does_not_confirm():
    machine = GestureStateMachine(3, 0.25, 0.35)
    assert machine.update(_pinch()) == []
    assert machine.update(_pinch()) == []
    assert machine.update(_frame(GESTURE_NONE, 0.8)) == []
    assert machine.update(_pinch()) == []
    assert machine.update(_pinch()) == []
    events = machine.update(_pinch())
    assert [event.name for event in events] == [EVENT_PINCH_STARTED]


def test_activation_and_release_thresholds():
    machine = GestureStateMachine(1, 0.25, 0.35)

    assert machine.update(_pinch(0.25))[0].name == EVENT_PINCH_STARTED
    assert machine.update(_frame(GESTURE_OPEN_HAND, 0.30)) == []
    assert machine.confirmed_gesture == GESTURE_PINCH

    assert machine.update(_pinch(0.35)) == []
    events = machine.update(_frame(GESTURE_NONE, 0.350001))
    assert [event.name for event in events] == [EVENT_PINCH_ENDED]
    assert machine.confirmed_gesture == GESTURE_NONE

    fresh = GestureStateMachine(2, 0.25, 0.35)
    assert _feed(fresh, _pinch(0.30), 4) == []
    assert fresh.confirmed_gesture == GESTURE_NONE


def test_held_pinch_does_not_emit_start_again():
    machine = GestureStateMachine(2, 0.25, 0.35)
    assert [event.name for event in _feed(machine, _pinch(), 2)] == [EVENT_PINCH_STARTED]
    for _ in range(20):
        assert machine.update(_pinch()) == []
    assert machine.confirmed_gesture == GESTURE_PINCH


def test_open_hand_event_fires_once():
    machine = GestureStateMachine(2, 0.25, 0.35)
    sample = _frame(GESTURE_OPEN_HAND, 1.2)
    assert machine.update(sample) == []
    events = machine.update(sample)
    assert [event.name for event in events] == [EVENT_OPEN_HAND_DETECTED]
    assert machine.update(sample) == []
    assert machine.update(sample) == []


def test_leaving_pinch_for_an_open_hand_releases_before_the_open_event():
    machine = GestureStateMachine(2, 0.25, 0.35)
    _feed(machine, _pinch(), 2)
    events = _feed(machine, _frame(GESTURE_OPEN_HAND, 0.9), 2)
    assert [event.name for event in events] == [EVENT_PINCH_ENDED, EVENT_OPEN_HAND_DETECTED]


def test_missing_hand_resets_immediately_and_does_not_repeat():
    machine = GestureStateMachine(5, 0.25, 0.35, lost_hand_grace_frames=1)
    _feed(machine, _pinch(), 5)
    events = machine.update(GestureRecognition.absent())
    assert [event.name for event in events] == [EVENT_PINCH_ENDED]
    assert machine.confirmed_gesture == GESTURE_NONE
    assert machine.update(GestureRecognition.absent()) == []


def test_lost_hand_grace_keeps_pinch_alive_through_flicker():
    machine = GestureStateMachine(2, 0.25, 0.35, lost_hand_grace_frames=3)
    _feed(machine, _pinch(), 2)
    assert machine.confirmed_gesture == GESTURE_PINCH
    assert machine.update(GestureRecognition.absent()) == []
    assert machine.update(GestureRecognition.absent()) == []
    assert machine.confirmed_gesture == GESTURE_PINCH
    events = machine.update(GestureRecognition.absent())
    assert [event.name for event in events] == [EVENT_PINCH_ENDED]


def test_release_confirmation_is_stickier_than_activation():
    machine = GestureStateMachine(
        2,
        0.25,
        0.35,
        release_confirmation_frames=4,
    )
    _feed(machine, _pinch(0.1), 2)
    assert machine.confirmed_gesture == GESTURE_PINCH
    opened = _frame(GESTURE_NONE, 0.9)
    assert machine.update(opened) == []
    assert machine.update(opened) == []
    assert machine.update(opened) == []
    events = machine.update(opened)
    assert [event.name for event in events] == [EVENT_PINCH_ENDED]


def test_missing_hand_before_confirmation_does_not_emit_start():
    machine = GestureStateMachine(4, 0.25, 0.35, lost_hand_grace_frames=1)
    assert machine.update(_pinch()) == []
    assert machine.update(GestureRecognition.absent()) == []
    assert machine.confirmed_gesture == GESTURE_NONE


def test_reset_ends_an_active_pinch_once():
    machine = GestureStateMachine(1, 0.25, 0.35)
    machine.update(_pinch())
    assert [event.name for event in machine.reset()] == [EVENT_PINCH_ENDED]
    assert machine.reset() == []
    assert machine.confirmed_gesture == GESTURE_NONE


def test_invalid_thresholds_are_rejected():
    with pytest.raises(ValueError):
        GestureStateMachine(0, 0.25, 0.35)
    with pytest.raises(ValueError):
        GestureStateMachine(True, 0.25, 0.35)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        GestureStateMachine(2, 0.4, 0.35)
    with pytest.raises(ValueError):
        GestureStateMachine(2, 0.0, 0.35)
