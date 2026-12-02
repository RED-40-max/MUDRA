"""MediaPipe hand landmark tracking.

The model file is not downloaded at runtime. Install it once from the official
Hand Landmarker guide:

https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker

The guide links to the float16 model bundle:

https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

Save that file as ``models/hand_landmarker.task``. This module uses the Tasks
API (``HandLandmarker``) and does not use the retired ``mp.solutions.hands`` API.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.vision import HandLandmarker
from mediapipe.tasks.python.vision import HandLandmarkerOptions
from mediapipe.tasks.python.vision import RunningMode

LANDMARK_COUNT = 21

OFFICIAL_DOCS_URL = "https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker"
OFFICIAL_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

# Palm and finger bones published by MediaPipe's HandLandmarksConnections.
HAND_CONNECTIONS = (
    (0, 1),
    (1, 5),
    (5, 9),
    (9, 13),
    (13, 17),
    (0, 17),
    (1, 2),
    (2, 3),
    (3, 4),
    (5, 6),
    (6, 7),
    (7, 8),
    (9, 10),
    (10, 11),
    (11, 12),
    (13, 14),
    (14, 15),
    (15, 16),
    (17, 18),
    (18, 19),
    (19, 20),
)

_HAND_COLORS = ((0, 220, 0), (0, 165, 255))


@dataclass(frozen=True)
class Landmark:
    """Normalized landmark coordinates. ``z`` is MediaPipe's relative depth."""

    x: float
    y: float
    z: float


@dataclass(frozen=True)
class TrackedHand:
    """One detected hand, independent of gesture names and OS commands."""

    landmarks: tuple[Landmark, ...]
    handedness: str | None
    confidence: float | None
    world_landmarks: tuple[Landmark, ...] | None = None


@dataclass(frozen=True)
class TrackingResult:
    """Hands found in a single frame. The tuple is empty when nobody is visible."""

    hands: tuple[TrackedHand, ...]

    @property
    def primary_hand(self) -> TrackedHand | None:
        """The hand V0.1 uses for gestures. MediaPipe's first result wins."""
        if not self.hands:
            return None
        return self.hands[0]


class HandTracker:
    """Detect up to two hands with the MediaPipe Hand Landmarker task.

    Video mode is synchronous: each camera frame produces the landmarks for
    that frame. Live-stream mode delivers results on a callback and may drop
    frames, which would make the debug overlay and the gesture decision disagree.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        num_hands: int = 2,
        min_hand_detection_confidence: float = 0.5,
        min_hand_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        if num_hands not in (1, 2):
            raise ValueError("num_hands must be 1 or 2.")
        for label, value in (
            ("min_hand_detection_confidence", min_hand_detection_confidence),
            ("min_hand_presence_confidence", min_hand_presence_confidence),
            ("min_tracking_confidence", min_tracking_confidence),
        ):
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{label} must be between 0 and 1.")

        resolved = _require_model(Path(model_path) if model_path is not None else default_model_path())
        options = HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(resolved)),
            running_mode=RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=float(min_hand_detection_confidence),
            min_hand_presence_confidence=float(min_hand_presence_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        self._timestamp_ms = 0
        self._closed = False

    def detect(self, frame_bgr: np.ndarray) -> TrackingResult:
        """Detect hands in one BGR frame and return normalized landmarks."""
        if self._closed or self._landmarker is None:
            raise RuntimeError("Hand tracker is closed.")
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            raise RuntimeError("Hand tracker received an empty frame.")

        rgb = _bgr_to_rgb(frame_bgr)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, self._next_timestamp())
        return _normalize(result)

    def close(self) -> None:
        """Release the landmarker. Safe to call more than once."""
        landmarker = self._landmarker
        self._landmarker = None
        self._closed = True
        if landmarker is not None:
            landmarker.close()

    def _next_timestamp(self) -> int:
        now_ms = int(time.monotonic() * 1000)
        if now_ms <= self._timestamp_ms:
            now_ms = self._timestamp_ms + 1
        self._timestamp_ms = now_ms
        return now_ms

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.close()
        return False


def default_model_path() -> Path:
    """Prefer ``./models/hand_landmarker.task``, then the repository copy."""
    cwd_path = Path.cwd() / "models" / "hand_landmarker.task"
    if cwd_path.is_file():
        return cwd_path
    repository_path = Path(__file__).resolve().parents[3] / "models" / "hand_landmarker.task"
    return repository_path


def draw_landmarks(frame_bgr: np.ndarray, result: TrackingResult) -> np.ndarray:
    """Draw landmarks on a copy of ``frame_bgr`` for the debug window."""
    canvas = frame_bgr.copy()
    if canvas.ndim < 2:
        return canvas
    height, width = canvas.shape[:2]
    for index, hand in enumerate(result.hands):
        color = _HAND_COLORS[index % len(_HAND_COLORS)]
        points = [_pixel(landmark, width, height) for landmark in hand.landmarks]
        for start, end in HAND_CONNECTIONS:
            if start < len(points) and end < len(points):
                cv2.line(canvas, points[start], points[end], color, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(canvas, point, 3, (255, 255, 255), -1, cv2.LINE_AA)
        if points and hand.handedness:
            label = hand.handedness
            if hand.confidence is not None:
                label = f"{label} {hand.confidence:.2f}"
            origin = (points[0][0] + 8, max(16, points[0][1] - 8))
            cv2.putText(
                canvas,
                label,
                origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
    return canvas


def _require_model(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if resolved.is_file():
        return resolved
    raise FileNotFoundError(
        "MediaPipe hand landmarker model not found at "
        f"{resolved}. Download it from {OFFICIAL_MODEL_URL} "
        f"(published on {OFFICIAL_DOCS_URL}) and save it as models/hand_landmarker.task."
    )


def _bgr_to_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    if frame_bgr.ndim == 2:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2RGB)
    elif frame_bgr.shape[2] == 4:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2RGB)
    else:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if rgb.dtype != np.uint8:
        rgb = rgb.astype(np.uint8)
    return np.ascontiguousarray(rgb)


def _normalize(result) -> TrackingResult:
    landmark_groups = result.hand_landmarks or []
    world_groups = result.hand_world_landmarks or []
    handedness_groups = result.handedness or []
    hands: list[TrackedHand] = []
    for index, raw_landmarks in enumerate(landmark_groups):
        if len(raw_landmarks) != LANDMARK_COUNT:
            continue
        world = None
        if index < len(world_groups) and len(world_groups[index]) == LANDMARK_COUNT:
            world = _convert(world_groups[index])
        handedness, confidence = _category(handedness_groups, index)
        hands.append(
            TrackedHand(
                landmarks=_convert(raw_landmarks),
                handedness=handedness,
                confidence=confidence,
                world_landmarks=world,
            )
        )
    return TrackingResult(tuple(hands))


def _convert(raw_landmarks) -> tuple[Landmark, ...]:
    return tuple(
        Landmark(float(point.x), float(point.y), float(getattr(point, "z", 0.0)))
        for point in raw_landmarks
    )


def _category(groups, index: int) -> tuple[str | None, float | None]:
    if index >= len(groups) or not groups[index]:
        return None, None
    category = groups[index][0]
    name = getattr(category, "category_name", None) or getattr(category, "display_name", None)
    score = getattr(category, "score", None)
    confidence = None if score is None else float(score)
    return (str(name) if name else None), confidence


def _pixel(landmark: Landmark, width: int, height: int) -> tuple[int, int]:
    x = int(min(max(landmark.x, 0.0), 1.0) * max(width - 1, 0))
    y = int(min(max(landmark.y, 0.0), 1.0) * max(height - 1, 0))
    return x, y
