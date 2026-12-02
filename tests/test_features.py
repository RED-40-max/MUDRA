"""Tests for landmark geometry. No camera and no operating-system input."""

import pytest

from mudra.gestures.features import (
    Landmark,
    distance_between,
    finger_extensions,
    hand_scale,
    index_fingertip,
    landmark_distance,
    landmark_distance_2d,
    normalized_thumb_index_distance,
    palm_width,
)


def _hand() -> list[Landmark]:
    return [Landmark(0.0, 0.0, 0.0) for _ in range(21)]


def test_landmark_distance_uses_three_dimensions():
    assert landmark_distance((0, 0, 0), (3, 4, 0)) == pytest.approx(5.0)
    assert landmark_distance((0, 0, 0), (0, 0, 2)) == pytest.approx(2.0)
    assert landmark_distance(Landmark(1, 2, 2), Landmark(1, 2, -2)) == pytest.approx(4.0)


def test_planar_distance_ignores_depth():
    assert landmark_distance_2d((0, 0, 9), (3, 4, -9)) == pytest.approx(5.0)


def test_distance_between_landmark_indexes():
    hand = _hand()
    hand[4] = Landmark(0, 0, 0)
    hand[8] = Landmark(0, 3, 4)
    assert distance_between(hand, 4, 8) == pytest.approx(5.0)
    assert distance_between(hand, 4, 8, planar=True) == pytest.approx(3.0)


def test_palm_width_uses_index_and_pinky_knuckles():
    hand = _hand()
    hand[0] = Landmark(10, 10, 0)
    hand[5] = Landmark(0, 0, 0)
    hand[17] = Landmark(3, 4, 0)
    assert palm_width(hand) == pytest.approx(5.0)


def test_hand_scale_falls_back_when_palm_collapses():
    hand = _hand()
    # Edge-on palm: index and pinky knuckles nearly overlap.
    hand[5] = Landmark(0.50, 0.40, 0.0)
    hand[17] = Landmark(0.51, 0.40, 0.0)
    hand[0] = Landmark(0.50, 0.70, 0.0)
    hand[9] = Landmark(0.50, 0.30, 0.0)
    assert palm_width(hand) == pytest.approx(0.01)
    assert hand_scale(hand) == pytest.approx(0.40)


def test_normalized_thumb_index_distance_and_scale_invariance():
    hand = _hand()
    hand[4] = Landmark(0.0, 0.0, 0.0)
    hand[5] = Landmark(0.0, 0.0, 0.0)
    hand[8] = Landmark(0.2, 0.0, 0.0)
    hand[17] = Landmark(1.0, 0.0, 0.0)

    near = normalized_thumb_index_distance(hand)
    far = [Landmark(point.x * 4, point.y * 4, point.z * 4) for point in hand]

    assert near == pytest.approx(0.2)
    assert normalized_thumb_index_distance(far) == pytest.approx(near)


def test_pinch_ratio_ignores_depth_jitter():
    hand = _hand()
    hand[4] = Landmark(0.0, 0.0, 0.0)
    hand[5] = Landmark(0.0, 0.0, 0.0)
    hand[8] = Landmark(0.2, 0.0, 0.8)
    hand[17] = Landmark(1.0, 0.0, 0.0)
    assert normalized_thumb_index_distance(hand) == pytest.approx(0.2)


def test_index_fingertip_is_landmark_eight():
    hand = _hand()
    hand[8] = Landmark(0.2, 0.4, -0.1)
    assert index_fingertip(hand) == Landmark(0.2, 0.4, -0.1)


def test_finger_extension_is_relative_to_hand_scale():
    hand = _hand()
    hand[5] = Landmark(0.0, 0.0, 0.0)
    hand[8] = Landmark(0.0, 1.5, 0.0)
    hand[17] = Landmark(1.0, 0.0, 0.0)
    extensions = finger_extensions(hand)
    assert extensions["index"] == pytest.approx(1.5)
    assert extensions["thumb"] == pytest.approx(0.0)


def test_missing_landmarks_are_safe():
    assert landmark_distance(None, (1, 0, 0)) is None
    assert distance_between(None, 4, 8) is None
    assert distance_between([Landmark(0, 0, 0)], 4, 8) is None
    assert palm_width(None) is None
    assert hand_scale(None) is None
    assert normalized_thumb_index_distance(None) is None
    assert index_fingertip(None) is None
    assert index_fingertip([]) is None
    assert finger_extensions(None)["index"] is None
    assert finger_extensions([])["pinky"] is None


def test_zero_hand_scale_does_not_divide_by_zero():
    flat = [Landmark(0.0, 0.0, 0.0) for _ in range(21)]
    assert palm_width(flat) == pytest.approx(0.0)
    assert hand_scale(flat) == pytest.approx(0.0)
    assert normalized_thumb_index_distance(flat) is None
    assert finger_extensions(flat)["middle"] is None
