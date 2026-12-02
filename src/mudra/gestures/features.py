"""Geometric measurements from 21 hand landmarks.

Distances used for pinch are measured in the camera plane (x/y only) and
normalized by a robust hand-size estimate so a pinch looks similar when the
hand moves closer to or farther from the camera. Every function returns
``None`` when the landmarks needed for that measurement are missing.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping, NamedTuple

import numpy as np

LANDMARK_COUNT = 21

WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

# Tip and knuckle used to estimate how far each finger is extended.
FINGER_JOINTS: dict[str, tuple[int, int]] = {
    "thumb": (THUMB_MCP, THUMB_TIP),
    "index": (INDEX_MCP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_TIP),
}

_MIN_HAND_SCALE = 1e-6


class Landmark(NamedTuple):
    """One hand landmark in normalized image coordinates, plus relative depth."""

    x: float
    y: float
    z: float = 0.0


def landmark_distance(first, second) -> float | None:
    """Euclidean distance between two landmarks, including depth."""
    start = _as_point(first)
    end = _as_point(second)
    if start is None or end is None:
        return None
    return float(np.linalg.norm(np.subtract(start, end)))


def landmark_distance_2d(first, second) -> float | None:
    """Camera-plane distance between two landmarks (ignores depth noise)."""
    start = _as_point(first)
    end = _as_point(second)
    if start is None or end is None:
        return None
    return float(np.hypot(start[0] - end[0], start[1] - end[1]))


def distance_between(landmarks, start: int, end: int, *, planar: bool = False) -> float | None:
    """Distance between two landmarks addressed by MediaPipe index."""
    first = _point_at(landmarks, start)
    second = _point_at(landmarks, end)
    if planar:
        return landmark_distance_2d(first, second)
    return landmark_distance(first, second)


def palm_width(landmarks) -> float | None:
    """Estimate hand size as the distance from the index knuckle to the pinky knuckle.

    Those are landmarks 5 and 17. The result is in the same coordinate space as
    the landmarks. A missing hand returns ``None``. A closed or edge-on palm
    can legitimately return ``0.0``; callers that divide by palm width should
    treat that as unusable.
    """
    return distance_between(landmarks, INDEX_MCP, PINKY_MCP, planar=True)


def hand_scale(landmarks) -> float | None:
    """Robust hand-size estimate for normalizing pinch and finger extension.

    Uses the larger of palm width (index–pinky MCP) and wrist–middle MCP. When
    the palm is turned edge-on, palm width alone collapses and makes pinch
    ratios explode; the wrist–middle span usually remains usable.
    """
    palm = palm_width(landmarks)
    wrist_span = distance_between(landmarks, WRIST, MIDDLE_MCP, planar=True)
    candidates = [value for value in (palm, wrist_span) if value is not None]
    if not candidates:
        return None
    return float(max(candidates))


def normalized_distance(landmarks, start: int, end: int) -> float | None:
    """Planar distance between two landmarks divided by hand scale."""
    scale = hand_scale(landmarks)
    if scale is None or scale <= _MIN_HAND_SCALE:
        return None
    span = distance_between(landmarks, start, end, planar=True)
    if span is None:
        return None
    return span / scale


def normalized_thumb_index_distance(landmarks) -> float | None:
    """Thumb-tip to index-tip planar distance divided by hand scale.

    A small value is a pinch. Depth is ignored because MediaPipe ``z`` jitter
    often makes the same pinch look open, especially on one side of the frame.
    """
    return normalized_distance(landmarks, THUMB_TIP, INDEX_TIP)


def index_fingertip(landmarks) -> Landmark | None:
    """Return the index fingertip, landmark 8."""
    coords = _as_point(_point_at(landmarks, INDEX_TIP))
    if coords is None:
        return None
    return Landmark(*coords)


def finger_extensions(landmarks) -> Mapping[str, float | None]:
    """Fingertip-to-knuckle planar distance for each finger, divided by hand scale.

    Larger values mean the finger is stretched away from its knuckle. Missing
    landmarks produce ``None`` for every finger that cannot be measured.
    """
    scale = hand_scale(landmarks)
    usable = scale is not None and scale > _MIN_HAND_SCALE
    values: dict[str, float | None] = {}
    for name, (knuckle, tip) in FINGER_JOINTS.items():
        if not usable:
            values[name] = None
            continue
        span = distance_between(landmarks, knuckle, tip, planar=True)
        values[name] = None if span is None else span / scale
    return MappingProxyType(values)


def _point_at(landmarks, index: int):
    if landmarks is None or isinstance(index, bool) or not isinstance(index, int):
        return None
    if index < 0:
        return None
    try:
        if index >= len(landmarks):
            return None
        return landmarks[index]
    except TypeError:
        return None


def _as_point(landmark) -> tuple[float, float, float] | None:
    if landmark is None:
        return None
    if isinstance(landmark, (tuple, list)):
        if len(landmark) < 2:
            return None
        try:
            depth = 0.0 if len(landmark) < 3 or landmark[2] is None else float(landmark[2])
            return (float(landmark[0]), float(landmark[1]), depth)
        except (TypeError, ValueError):
            return None
    try:
        raw_depth = getattr(landmark, "z", 0.0)
        depth = 0.0 if raw_depth is None else float(raw_depth)
        return (float(landmark.x), float(landmark.y), depth)
    except (AttributeError, TypeError, ValueError):
        return None
