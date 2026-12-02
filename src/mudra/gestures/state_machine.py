"""Confirm gestures across frames and emit one-shot events.

A label must repeat for ``confirmation_frames`` before it becomes the stable
gesture. Pinch uses a lower threshold to start than to finish, so a small
amount of noise does not release the button. Brief tracking dropouts are
tolerated for ``lost_hand_grace_frames`` so a flicker does not end a pinch.
The same start event is not emitted again while that gesture is held.
"""

from __future__ import annotations

from dataclasses import dataclass

from mudra.gestures.recognizer import (
    GESTURE_NONE,
    GESTURE_OPEN_HAND,
    GESTURE_PINCH,
    GestureRecognition,
)

EVENT_PINCH_STARTED = "PINCH_STARTED"
EVENT_PINCH_ENDED = "PINCH_ENDED"
EVENT_OPEN_HAND_DETECTED = "OPEN_HAND_DETECTED"


@dataclass(frozen=True)
class GestureEvent:
    """A confirmed transition.

    ``gesture`` is the stable gesture after the transition. ``PINCH_ENDED`` can
    share a frame with ``OPEN_HAND_DETECTED``; the end event is listed first so
    a held mouse button is released before any later action.
    """

    name: str
    gesture: str


class GestureStateMachine:
    """Turn per-frame labels into stable gesture events."""

    def __init__(
        self,
        confirmation_frames: int,
        pinch_activation_threshold: float,
        pinch_release_threshold: float,
        *,
        lost_hand_grace_frames: int = 1,
        release_confirmation_frames: int | None = None,
    ) -> None:
        if isinstance(confirmation_frames, bool) or not isinstance(confirmation_frames, int):
            raise ValueError("confirmation_frames must be an integer.")
        if confirmation_frames < 1:
            raise ValueError("confirmation_frames must be at least 1.")
        if isinstance(lost_hand_grace_frames, bool) or not isinstance(lost_hand_grace_frames, int):
            raise ValueError("lost_hand_grace_frames must be an integer.")
        if lost_hand_grace_frames < 1:
            raise ValueError("lost_hand_grace_frames must be at least 1.")
        activation = float(pinch_activation_threshold)
        release = float(pinch_release_threshold)
        if activation <= 0 or release <= 0:
            raise ValueError("Pinch thresholds must be positive.")
        if activation >= release:
            raise ValueError(
                "pinch_activation_threshold must be lower than pinch_release_threshold."
            )
        if release_confirmation_frames is None:
            release_frames = confirmation_frames
        else:
            if isinstance(release_confirmation_frames, bool) or not isinstance(
                release_confirmation_frames, int
            ):
                raise ValueError("release_confirmation_frames must be an integer.")
            if release_confirmation_frames < 1:
                raise ValueError("release_confirmation_frames must be at least 1.")
            release_frames = release_confirmation_frames
        self.confirmation_frames = confirmation_frames
        self.release_confirmation_frames = release_frames
        self.lost_hand_grace_frames = lost_hand_grace_frames
        self.pinch_activation_threshold = activation
        self.pinch_release_threshold = release
        self._confirmed = GESTURE_NONE
        self._pending = GESTURE_NONE
        self._pending_count = 0
        self._absent_count = 0

    @property
    def confirmed_gesture(self) -> str:
        return self._confirmed

    def update(self, recognition: GestureRecognition) -> list[GestureEvent]:
        """Advance one frame. Brief absences keep the previous confirmed gesture."""
        if not recognition.hand_present:
            self._absent_count += 1
            if self._absent_count < self.lost_hand_grace_frames:
                return []
            return self._lose_hand()
        self._absent_count = 0

        candidate = self._candidate(recognition)
        needed = self._frames_needed(candidate)
        if candidate == self._pending:
            self._pending_count += 1
        else:
            self._pending = candidate
            self._pending_count = 1

        if candidate == self._confirmed or self._pending_count < needed:
            return []

        previous = self._confirmed
        self._confirmed = candidate
        return _transition_events(previous, candidate)

    def reset(self) -> list[GestureEvent]:
        """Clear confirmation state. An active pinch ends immediately."""
        previous = self._confirmed
        self._confirmed = GESTURE_NONE
        self._pending = GESTURE_NONE
        self._pending_count = 0
        self._absent_count = 0
        if previous == GESTURE_PINCH:
            return [GestureEvent(EVENT_PINCH_ENDED, GESTURE_NONE)]
        return []

    def _frames_needed(self, candidate: str) -> int:
        if self._confirmed == GESTURE_PINCH and candidate != GESTURE_PINCH:
            return self.release_confirmation_frames
        return self.confirmation_frames

    def _candidate(self, recognition: GestureRecognition) -> str:
        distance = recognition.pinch_distance
        if distance is not None and self._is_pinch(distance):
            return GESTURE_PINCH
        if recognition.gesture == GESTURE_OPEN_HAND:
            return GESTURE_OPEN_HAND
        return GESTURE_NONE

    def _is_pinch(self, distance: float) -> bool:
        if self._confirmed == GESTURE_PINCH:
            return distance <= self.pinch_release_threshold
        return distance <= self.pinch_activation_threshold

    def _lose_hand(self) -> list[GestureEvent]:
        previous = self._confirmed
        self._confirmed = GESTURE_NONE
        self._pending = GESTURE_NONE
        self._pending_count = 0
        self._absent_count = 0
        if previous == GESTURE_PINCH:
            return [GestureEvent(EVENT_PINCH_ENDED, GESTURE_NONE)]
        return []


def _transition_events(previous: str, current: str) -> list[GestureEvent]:
    events: list[GestureEvent] = []
    if previous == GESTURE_PINCH and current != GESTURE_PINCH:
        events.append(GestureEvent(EVENT_PINCH_ENDED, current))
    if current == GESTURE_PINCH:
        events.append(GestureEvent(EVENT_PINCH_STARTED, GESTURE_PINCH))
    elif current == GESTURE_OPEN_HAND:
        events.append(GestureEvent(EVENT_OPEN_HAND_DETECTED, GESTURE_OPEN_HAND))
    return events
