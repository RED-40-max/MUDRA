"""Load gesture mappings and turn stable events into command requests.

This module does not talk to the operating system. Unknown actions are rejected
when the file is loaded. An event that has no mapping still produces a
``NO_ACTION`` request so a missing entry cannot accidentally run something else.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import yaml

ACTION_LEFT_MOUSE_DOWN = "LEFT_MOUSE_DOWN"
ACTION_LEFT_MOUSE_UP = "LEFT_MOUSE_UP"
ACTION_LEFT_CLICK = "LEFT_CLICK"
ACTION_MOVE_CURSOR = "MOVE_CURSOR"
ACTION_SCROLL = "SCROLL"
ACTION_KEY_PRESS = "KEY_PRESS"
ACTION_NO_ACTION = "NO_ACTION"

KNOWN_ACTIONS = (
    ACTION_LEFT_MOUSE_DOWN,
    ACTION_LEFT_MOUSE_UP,
    ACTION_LEFT_CLICK,
    ACTION_MOVE_CURSOR,
    ACTION_SCROLL,
    ACTION_KEY_PRESS,
    ACTION_NO_ACTION,
)
_KNOWN_ACTION_SET = frozenset(KNOWN_ACTIONS)

_REQUIRED_SETTINGS = (
    "confirmation_frames",
    "pinch_activation_threshold",
    "pinch_release_threshold",
)
_OPTIONAL_SETTINGS = (
    "open_hand_extension_threshold",
    "lost_hand_grace_frames",
    "release_confirmation_frames",
    "control_hand",
    "move_cursor",
    "cursor_smoothing",
    "cursor_margin",
)
_ALLOWED_SETTINGS = frozenset(_REQUIRED_SETTINGS + _OPTIONAL_SETTINGS)
_ALLOWED_SECTIONS = frozenset({"gestures", "settings"})
_DEFAULT_OPEN_HAND_EXTENSION = 0.85
_DEFAULT_LOST_HAND_GRACE = 10
_DEFAULT_CONTROL_HAND = "right"
_DEFAULT_MOVE_CURSOR = True
_DEFAULT_CURSOR_SMOOTHING = 0.35
_DEFAULT_CURSOR_MARGIN = 0.12
_VALID_CONTROL_HANDS = frozenset({"right", "left", "any"})


@dataclass(frozen=True)
class GestureSettings:
    """Thresholds shared by recognition, the state machine, and cursor mapping."""

    confirmation_frames: int
    pinch_activation_threshold: float
    pinch_release_threshold: float
    open_hand_extension_threshold: float
    lost_hand_grace_frames: int
    release_confirmation_frames: int
    control_hand: str
    move_cursor: bool
    cursor_smoothing: float
    cursor_margin: float


@dataclass(frozen=True)
class MudraConfig:
    """Validated contents of ``gestures.yaml``."""

    gestures: Mapping[str, str]
    settings: GestureSettings


@dataclass(frozen=True)
class CommandRequest:
    """One operating-system action requested by a gesture event.

    Cursor motion supplies ``x`` and ``y`` for ``MOVE_CURSOR``. Later actions
    can supply ``dx`` / ``dy`` for ``SCROLL`` or ``key`` for ``KEY_PRESS``.
    """

    action: str
    source_event: str
    payload: Mapping[str, object] | None = None


class CommandMapper:
    """Look up the command configured for a stable gesture event."""

    def __init__(self, config: MudraConfig) -> None:
        self._gestures = config.gestures

    def map_event(self, event: str | object) -> CommandRequest:
        name = _event_name(event)
        action = self._gestures.get(name, ACTION_NO_ACTION)
        if action not in _KNOWN_ACTION_SET:
            action = ACTION_NO_ACTION
        return CommandRequest(action=action, source_event=name)


def load_config(path: Path) -> MudraConfig:
    """Read and validate a gesture YAML file."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Gesture config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    if not isinstance(document, dict):
        raise ValueError("Gesture config must be a mapping.")

    unknown_sections = set(document) - _ALLOWED_SECTIONS
    if unknown_sections:
        names = ", ".join(sorted(str(name) for name in unknown_sections))
        raise ValueError(f"Unknown config section(s): {names}.")
    if "gestures" not in document or "settings" not in document:
        raise ValueError("Gesture config requires 'gestures' and 'settings'.")

    gestures = _gesture_map(document["gestures"])
    settings = _settings(document["settings"])
    return MudraConfig(gestures=MappingProxyType(gestures), settings=settings)


def _gesture_map(raw: object) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise ValueError("'gestures' must be a mapping of event names to actions.")
    mapping: dict[str, str] = {}
    for event_name, action in raw.items():
        if not isinstance(event_name, str) or not event_name.strip():
            raise ValueError(f"Invalid gesture event name: {event_name!r}.")
        if not isinstance(action, str) or action not in _KNOWN_ACTION_SET:
            known = ", ".join(KNOWN_ACTIONS)
            raise ValueError(
                f"Unknown action {action!r} for {event_name}. Known actions: {known}."
            )
        mapping[event_name] = action
    return mapping


def _settings(raw: object) -> GestureSettings:
    if not isinstance(raw, dict):
        raise ValueError("'settings' must be a mapping.")
    unknown = set(raw) - _ALLOWED_SETTINGS
    if unknown:
        names = ", ".join(sorted(str(name) for name in unknown))
        raise ValueError(f"Unknown setting(s): {names}.")
    for name in _REQUIRED_SETTINGS:
        if name not in raw:
            raise ValueError(f"settings.{name} is required.")

    confirmation_frames = _positive_int(raw["confirmation_frames"], "settings.confirmation_frames")
    activation = _positive_float(
        raw["pinch_activation_threshold"],
        "settings.pinch_activation_threshold",
    )
    release = _positive_float(
        raw["pinch_release_threshold"],
        "settings.pinch_release_threshold",
    )
    if activation >= release:
        raise ValueError(
            "settings.pinch_activation_threshold must be lower than "
            "settings.pinch_release_threshold."
        )

    open_hand = _optional_positive_float(
        raw,
        "open_hand_extension_threshold",
        _DEFAULT_OPEN_HAND_EXTENSION,
    )
    lost_hand = _optional_positive_int(
        raw,
        "lost_hand_grace_frames",
        _DEFAULT_LOST_HAND_GRACE,
    )
    if "release_confirmation_frames" in raw:
        release_frames = _positive_int(
            raw["release_confirmation_frames"],
            "settings.release_confirmation_frames",
        )
    else:
        # Slightly stickier release than activation by default.
        release_frames = max(confirmation_frames, confirmation_frames + 1)

    control_hand = _optional_control_hand(raw)
    move_cursor = _optional_bool(raw, "move_cursor", _DEFAULT_MOVE_CURSOR)
    cursor_smoothing = _optional_unit_float(
        raw,
        "cursor_smoothing",
        _DEFAULT_CURSOR_SMOOTHING,
        allow_one=True,
    )
    cursor_margin = _optional_unit_float(
        raw,
        "cursor_margin",
        _DEFAULT_CURSOR_MARGIN,
        allow_one=False,
        max_exclusive=0.5,
    )

    return GestureSettings(
        confirmation_frames=confirmation_frames,
        pinch_activation_threshold=activation,
        pinch_release_threshold=release,
        open_hand_extension_threshold=open_hand,
        lost_hand_grace_frames=lost_hand,
        release_confirmation_frames=release_frames,
        control_hand=control_hand,
        move_cursor=move_cursor,
        cursor_smoothing=cursor_smoothing,
        cursor_margin=cursor_margin,
    )


def _optional_positive_int(raw: dict, key: str, default: int) -> int:
    if key not in raw:
        return default
    return _positive_int(raw[key], f"settings.{key}")


def _optional_positive_float(raw: dict, key: str, default: float) -> float:
    if key not in raw:
        return default
    return _positive_float(raw[key], f"settings.{key}")


def _optional_bool(raw: dict, key: str, default: bool) -> bool:
    if key not in raw:
        return default
    value = raw[key]
    if not isinstance(value, bool):
        raise ValueError(f"settings.{key} must be a boolean.")
    return value


def _optional_control_hand(raw: dict) -> str:
    if "control_hand" not in raw:
        return _DEFAULT_CONTROL_HAND
    value = raw["control_hand"]
    if not isinstance(value, str):
        raise ValueError("settings.control_hand must be a string.")
    lowered = value.strip().lower()
    if lowered not in _VALID_CONTROL_HANDS:
        allowed = ", ".join(sorted(_VALID_CONTROL_HANDS))
        raise ValueError(f"settings.control_hand must be one of: {allowed}.")
    return lowered


def _optional_unit_float(
    raw: dict,
    key: str,
    default: float,
    *,
    allow_one: bool,
    max_exclusive: float | None = None,
) -> float:
    if key not in raw:
        return default
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"settings.{key} must be a number.")
    number = float(value)
    upper = 1.0 if max_exclusive is None else max_exclusive
    if number <= 0:
        raise ValueError(f"settings.{key} must be positive.")
    if allow_one and max_exclusive is None:
        if number > 1.0:
            raise ValueError(f"settings.{key} must be <= 1.")
    elif number >= upper:
        raise ValueError(f"settings.{key} must be < {upper}.")
    return number


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer.")
    if value < 1:
        raise ValueError(f"{label} must be at least 1.")
    return value


def _positive_float(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number.")
    number = float(value)
    if number <= 0:
        raise ValueError(f"{label} must be positive.")
    return number


def _event_name(event: str | object) -> str:
    if isinstance(event, str):
        return event
    name = getattr(event, "name", "")
    return name if isinstance(name, str) else ""
