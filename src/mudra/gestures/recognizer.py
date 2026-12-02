"""Rule-based labels for a single frame.

The recognizer reports what the current landmarks look like. It does not
smooth that decision across frames and it does not click, type, or move the
pointer. Temporal stability lives in the state machine, and operating-system
actions live in the command layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from mudra.gestures.features import (
    LANDMARK_COUNT,
    Landmark,
    finger_extensions,
    index_fingertip,
    normalized_thumb_index_distance,
)

GESTURE_PINCH = "PINCH"
GESTURE_OPEN_HAND = "OPEN_HAND"
GESTURE_NONE = "NONE"

_OPEN_FINGERS = ("index", "middle", "ring", "pinky")


@dataclass(frozen=True)
class GestureRecognition:
    """One frame of gesture interpretation.

    ``pinch_distance`` is kept even when the label is not ``PINCH`` so the
    state machine can apply separate press and release thresholds.
    """

    gesture: str
    pinch_distance: float | None
    index_tip: Landmark | None
    finger_extensions: Mapping[str, float | None]
    hand_present: bool

    @classmethod
    def absent(cls) -> GestureRecognition:
        empty = {name: None for name in ("thumb", "index", "middle", "ring", "pinky")}
        return cls(
            gesture=GESTURE_NONE,
            pinch_distance=None,
            index_tip=None,
            finger_extensions=MappingProxyType(empty),
            hand_present=False,
        )


class GestureRecognizer:
    """Classify PINCH, OPEN_HAND, or NONE from one hand."""

    def __init__(self, pinch_threshold: float, open_hand_extension_threshold: float) -> None:
        pinch = float(pinch_threshold)
        extension = float(open_hand_extension_threshold)
        if pinch <= 0:
            raise ValueError("pinch_threshold must be positive.")
        if extension <= 0:
            raise ValueError("open_hand_extension_threshold must be positive.")
        self.pinch_threshold = pinch
        self.open_hand_extension_threshold = extension

    def recognize(self, landmarks) -> GestureRecognition:
        """Return a structured label. Missing landmarks become an absent hand."""
        if landmarks is None or _length(landmarks) < LANDMARK_COUNT:
            return GestureRecognition.absent()

        pinch_distance = normalized_thumb_index_distance(landmarks)
        extensions = finger_extensions(landmarks)
        if pinch_distance is not None and pinch_distance <= self.pinch_threshold:
            gesture = GESTURE_PINCH
        elif _is_open_hand(extensions, self.open_hand_extension_threshold):
            gesture = GESTURE_OPEN_HAND
        else:
            gesture = GESTURE_NONE

        return GestureRecognition(
            gesture=gesture,
            pinch_distance=pinch_distance,
            index_tip=index_fingertip(landmarks),
            finger_extensions=extensions,
            hand_present=True,
        )


def _is_open_hand(extensions: Mapping[str, float | None], threshold: float) -> bool:
    for finger in _OPEN_FINGERS:
        amount = extensions.get(finger)
        if amount is None or amount < threshold:
            return False
    return True


def _length(landmarks) -> int:
    try:
        return len(landmarks)
    except TypeError:
        return 0
