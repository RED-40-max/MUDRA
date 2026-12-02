"""Tests for camera-to-screen cursor mapping. No real mouse motion."""

import pytest

from mudra.commands.cursor import CursorSmoother, map_camera_to_screen


def test_camera_center_maps_near_screen_center():
    x, y = map_camera_to_screen(0.5, 0.5, 1000, 1000, margin=0.1)
    assert x == 500
    assert y == 500


def test_margin_lets_inset_edges_reach_screen_edges():
    left, _ = map_camera_to_screen(0.1, 0.5, 1001, 1001, margin=0.1)
    right, _ = map_camera_to_screen(0.9, 0.5, 1001, 1001, margin=0.1)
    assert left == 0
    assert right == 1000


def test_values_outside_frame_clamp():
    x, y = map_camera_to_screen(-1.0, 2.0, 800, 600, margin=0.0)
    assert x == 0
    assert y == 599


def test_cursor_smoother_blends_toward_new_targets():
    smoother = CursorSmoother(0.5)
    assert smoother.update(0, 0) == (0, 0)
    mid = smoother.update(100, 100)
    assert mid == (50, 50)
    smoother.reset()
    assert smoother.update(10, 20) == (10, 20)


def test_invalid_margin_rejected():
    with pytest.raises(ValueError):
        map_camera_to_screen(0.5, 0.5, 100, 100, margin=0.5)
