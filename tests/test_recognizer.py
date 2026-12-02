"""Tests for single-frame gesture labels. Landmarks are synthetic."""

import pytest

from mudra.gestures.features import Landmark
from mudra.gestures.recognizer import (
    GESTURE_NONE,
    GESTURE_OPEN_HAND,
    GESTURE_PINCH,
    GestureRecognizer,
)


def _hand() -> list[Landmark]:
    return [Landmark(0.0, 0.0, 0.0) for _ in range(21)]


def _recognizer(**overrides) -> GestureRecognizer:
    settings = {"pinch_threshold": 0.25, "open_hand_extension_threshold": 0.8}
    settings.update(overrides)
    return GestureRecognizer(**settings)


def _open_palm(pinch_gap: float) -> list[Landmark]:
    """Palm width is 1. Four fingers are extended. Thumb-index gap is configurable."""
    hand = _hand()
    knuckles = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
    tips = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}
    for offset, name in enumerate(("index", "middle", "ring", "pinky")):
        x = offset / 3
        hand[knuckles[name]] = Landmark(x, 0.0, 0.0)
        hand[tips[name]] = Landmark(x, 1.0, 0.0)
    hand[4] = Landmark(0.0, 1.0 - pinch_gap, 0.0)
    return hand


def test_normalized_pinch_is_detected_at_the_threshold():
    result = _recognizer().recognize(_open_palm(pinch_gap=0.25))
    assert result.hand_present is True
    assert result.pinch_distance == pytest.approx(0.25)
    assert result.gesture == GESTURE_PINCH


def test_pinch_above_threshold_is_not_a_pinch():
    result = _recognizer().recognize(_open_palm(pinch_gap=0.26))
    assert result.pinch_distance == pytest.approx(0.26)
    assert result.gesture == GESTURE_OPEN_HAND


def test_open_hand_requires_extended_fingers():
    result = _recognizer().recognize(_open_palm(pinch_gap=1.0))
    assert result.gesture == GESTURE_OPEN_HAND
    assert result.finger_extensions["index"] == pytest.approx(1.0)
    assert result.index_tip == Landmark(0.0, 1.0, 0.0)


def test_pinch_wins_when_the_other_fingers_are_extended():
    result = _recognizer().recognize(_open_palm(pinch_gap=0.1))
    assert result.gesture == GESTURE_PINCH


def test_partial_pose_is_none():
    hand = _hand()
    hand[5] = Landmark(0.0, 0.0, 0.0)
    hand[17] = Landmark(1.0, 0.0, 0.0)
    hand[4] = Landmark(-1.0, 0.0, 0.0)
    hand[8] = Landmark(0.0, 0.2, 0.0)
    result = _recognizer().recognize(hand)
    assert result.hand_present is True
    assert result.gesture == GESTURE_NONE


def test_missing_landmarks_report_an_absent_hand():
    recognizer = _recognizer()
    for landmarks in (None, [], _hand()[:5]):
        result = recognizer.recognize(landmarks)
        assert result.hand_present is False
        assert result.gesture == GESTURE_NONE
        assert result.pinch_distance is None
        assert result.index_tip is None


def test_degenerate_hand_is_present_but_unclassified():
    result = _recognizer().recognize(_hand())
    assert result.hand_present is True
    assert result.gesture == GESTURE_NONE
    assert result.pinch_distance is None
