"""Tests for control-hand selection and mirrored handedness labels."""

from mudra.gestures.hand_select import select_control_hand, user_handedness
from mudra.tracking.hand_tracker import Landmark, TrackedHand, TrackingResult


def _hand(label: str, confidence: float, x: float = 0.5) -> TrackedHand:
    landmarks = tuple(Landmark(x, 0.5, 0.0) for _ in range(21))
    return TrackedHand(landmarks=landmarks, handedness=label, confidence=confidence)


def test_mirror_swaps_mediapipe_labels_to_user_hands():
    assert user_handedness("Left", mirrored=True) == "Right"
    assert user_handedness("Right", mirrored=True) == "Left"
    assert user_handedness("Left", mirrored=False) == "Left"


def test_prefers_physical_right_after_mirror():
    # After a selfie flip, MediaPipe labels the user's right hand as Left.
    tracking = TrackingResult(
        (
            _hand("Right", 0.99, x=0.2),  # user's left
            _hand("Left", 0.80, x=0.8),  # user's right
        )
    )
    chosen = select_control_hand(tracking, preference="right", mirrored=True)
    assert chosen is not None
    assert chosen.handedness == "Left"
    assert user_handedness(chosen.handedness, mirrored=True) == "Right"


def test_falls_back_when_preferred_hand_is_missing():
    tracking = TrackingResult((_hand("Right", 0.9),))
    chosen = select_control_hand(tracking, preference="right", mirrored=True)
    assert chosen is not None
    assert user_handedness(chosen.handedness, mirrored=True) == "Left"


def test_any_prefers_higher_confidence():
    tracking = TrackingResult((_hand("Left", 0.4), _hand("Right", 0.95)))
    chosen = select_control_hand(tracking, preference="any", mirrored=True)
    assert chosen is not None
    assert chosen.confidence == 0.95
