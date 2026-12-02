"""Choose which tracked hand drives gestures and the cursor.

The preview is mirrored for a selfie view. MediaPipe's Left/Right labels are
relative to the image it sees, so after a horizontal flip they are swapped
relative to the user's body. This module converts those labels back to the
user's physical hands before applying a control preference.
"""

from __future__ import annotations

from mudra.tracking.hand_tracker import TrackedHand, TrackingResult

CONTROL_RIGHT = "right"
CONTROL_LEFT = "left"
CONTROL_ANY = "any"
_VALID = frozenset({CONTROL_RIGHT, CONTROL_LEFT, CONTROL_ANY})


def user_handedness(label: str | None, *, mirrored: bool) -> str | None:
    """Return ``Left`` / ``Right`` from the user's point of view."""
    side = _side(label)
    if side is None:
        return None
    if mirrored:
        side = "Right" if side == "Left" else "Left"
    return side


def select_control_hand(
    tracking: TrackingResult | None,
    *,
    preference: str = CONTROL_RIGHT,
    mirrored: bool = True,
) -> TrackedHand | None:
    """Pick one hand for recognition and cursor control.

    Preference is physical (``right``, ``left``, or ``any``). When the preferred
    hand is missing, the other detected hand is used. When preference is
    ``any``, the hand with the clearer landmarks (higher confidence) wins.
    """
    pref = str(preference).strip().lower()
    if pref not in _VALID:
        raise ValueError(f"control_hand must be one of: {', '.join(sorted(_VALID))}.")
    if tracking is None or not tracking.hands:
        return None
    hands = tracking.hands
    if pref == CONTROL_ANY or len(hands) == 1:
        return _best_confidence(hands)

    wanted = "Right" if pref == CONTROL_RIGHT else "Left"
    matches = [
        hand
        for hand in hands
        if user_handedness(hand.handedness, mirrored=mirrored) == wanted
    ]
    if matches:
        return _best_confidence(matches)
    return _best_confidence(hands)


def _best_confidence(hands: tuple[TrackedHand, ...] | list[TrackedHand]) -> TrackedHand:
    return max(hands, key=lambda hand: hand.confidence if hand.confidence is not None else -1.0)


def _side(label: str | None) -> str | None:
    if not isinstance(label, str):
        return None
    lowered = label.strip().lower()
    if lowered.startswith("r"):
        return "Right"
    if lowered.startswith("l"):
        return "Left"
    return None
