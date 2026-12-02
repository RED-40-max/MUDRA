"""Tests for command mapping and the disabled-by-default OS controller.

The mouse and keyboard are fakes. These tests do not move the real pointer.
"""

import textwrap

import pytest

from mudra.commands.macos import MacOSController, accessibility_trusted
from mudra.commands.mapper import (
    ACTION_LEFT_MOUSE_DOWN,
    ACTION_LEFT_MOUSE_UP,
    ACTION_NO_ACTION,
    CommandMapper,
    CommandRequest,
    load_config,
)
from mudra.config import CONFIG_PATH
from mudra.gestures.recognizer import GESTURE_NONE, GESTURE_OPEN_HAND, GestureRecognition
from mudra.gestures.state_machine import (
    EVENT_PINCH_ENDED,
    EVENT_PINCH_STARTED,
    GestureStateMachine,
)


class FakeMouse:
    def __init__(self) -> None:
        self.presses = []
        self.releases = []
        self.clicks = []
        self.moves = []
        self.scrolls = []
        self._position = (0, 0)

    @property
    def position(self):
        return self._position

    @position.setter
    def position(self, value) -> None:
        self._position = value
        self.moves.append(value)

    def press(self, button) -> None:
        self.presses.append(button)

    def release(self, button) -> None:
        self.releases.append(button)

    def click(self, button, count=1) -> None:
        self.clicks.append((button, count))

    def scroll(self, horizontal, vertical) -> None:
        self.scrolls.append((horizontal, vertical))


class FakeKeyboard:
    def __init__(self) -> None:
        self.pressed = []
        self.released = []

    def press(self, key) -> None:
        self.pressed.append(key)

    def release(self, key) -> None:
        self.released.append(key)


def _controller():
    mouse = FakeMouse()
    keyboard = FakeKeyboard()
    return MacOSController(mouse=mouse, keyboard=keyboard), mouse, keyboard


def _write(tmp_path, text: str):
    path = tmp_path / "gestures.yaml"
    path.write_text(textwrap.dedent(text).strip() + "\n", encoding="utf-8")
    return path


def test_shipped_config_maps_v01_events():
    config = load_config(CONFIG_PATH)
    mapper = CommandMapper(config)

    assert mapper.map_event(EVENT_PINCH_STARTED).action == ACTION_LEFT_MOUSE_DOWN
    assert mapper.map_event(EVENT_PINCH_ENDED).action == ACTION_LEFT_MOUSE_UP
    assert mapper.map_event("OPEN_HAND_DETECTED").action == ACTION_NO_ACTION
    assert config.settings.confirmation_frames == 2
    assert config.settings.release_confirmation_frames == 4
    assert config.settings.pinch_activation_threshold == pytest.approx(0.32)
    assert config.settings.pinch_release_threshold == pytest.approx(0.50)
    assert config.settings.control_hand == "right"
    assert config.settings.move_cursor is True
    assert config.settings.lost_hand_grace_frames == 10


def test_unknown_event_maps_to_no_action():
    mapper = CommandMapper(load_config(CONFIG_PATH))
    command = mapper.map_event("NOT_A_REAL_EVENT")
    assert command.action == ACTION_NO_ACTION
    assert command.source_event == "NOT_A_REAL_EVENT"


def test_unknown_action_and_bad_settings_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown action"):
        load_config(
            _write(
                tmp_path,
                """
                gestures:
                  PINCH_STARTED: DELETE_FILES
                settings:
                  confirmation_frames: 5
                  pinch_activation_threshold: 0.25
                  pinch_release_threshold: 0.35
                """,
            )
        )

    with pytest.raises(ValueError, match="lower than"):
        load_config(
            _write(
                tmp_path,
                """
                gestures: {}
                settings:
                  confirmation_frames: 5
                  pinch_activation_threshold: 0.5
                  pinch_release_threshold: 0.35
                """,
            )
        )

    with pytest.raises(ValueError, match="integer"):
        load_config(
            _write(
                tmp_path,
                """
                gestures: {}
                settings:
                  confirmation_frames: true
                  pinch_activation_threshold: 0.25
                  pinch_release_threshold: 0.35
                """,
            )
        )


def test_os_control_is_off_until_enabled():
    controller, mouse, _keyboard = _controller()
    command = CommandRequest(ACTION_LEFT_MOUSE_DOWN, EVENT_PINCH_STARTED)
    assert controller.enabled is False
    assert controller.execute(command) is False
    assert mouse.presses == []

    controller.enable()
    assert controller.execute(command) is True
    assert controller.execute(command) is True
    assert len(mouse.presses) == 1

    assert controller.execute(CommandRequest(ACTION_LEFT_MOUSE_UP, EVENT_PINCH_ENDED)) is True
    assert len(mouse.releases) == 1
    controller.release_pointer()
    assert len(mouse.releases) == 1


def test_accessibility_check_returns_bool_or_none():
    # The value depends on the host machine. The important part is that the
    # helper never raises and stays inside {True, False, None}.
    assert accessibility_trusted() in (True, False, None)


def test_disable_and_stop_release_a_held_button():
    controller, mouse, _keyboard = _controller()
    controller.enable()
    controller.disable()
    assert mouse.releases == []

    controller.enable()
    controller.execute(CommandRequest(ACTION_LEFT_MOUSE_DOWN, EVENT_PINCH_STARTED))
    controller.stop()
    assert controller.enabled is False
    assert len(mouse.releases) == 1
    assert controller.execute(CommandRequest(ACTION_LEFT_MOUSE_DOWN, EVENT_PINCH_STARTED)) is False
    assert len(mouse.presses) == 1


def test_other_actions_are_callable_and_unknown_actions_are_ignored():
    controller, mouse, keyboard = _controller()
    controller.enable()

    assert controller.execute(CommandRequest("LEFT_CLICK", "manual")) is True
    assert len(mouse.clicks) == 1
    assert controller.execute(CommandRequest("MOVE_CURSOR", "manual", {"x": 12, "y": 40})) is True
    assert mouse.position == (12, 40)
    assert controller.execute(CommandRequest("SCROLL", "manual", {"dx": 1, "dy": -2})) is True
    assert mouse.scrolls == [(1, -2)]
    assert controller.execute(CommandRequest("KEY_PRESS", "manual", {"key": "a"})) is True
    assert keyboard.pressed == ["a"]
    assert keyboard.released == ["a"]

    assert controller.execute(CommandRequest("KEY_PRESS", "manual", {"key": "not-a-key"})) is False
    assert controller.execute(CommandRequest("MOVE_CURSOR", "manual", {})) is False
    assert controller.execute(CommandRequest("RM_RF", "manual")) is False
    assert len(mouse.presses) == 0


def test_confirmed_pinch_presses_and_a_lost_hand_releases():
    controller, mouse, _keyboard = _controller()
    controller.enable()
    mapper = CommandMapper(load_config(CONFIG_PATH))
    machine = GestureStateMachine(
        confirmation_frames=1,
        pinch_activation_threshold=0.25,
        pinch_release_threshold=0.35,
    )

    started = machine.update(
        GestureRecognition(GESTURE_NONE, 0.1, None, {}, True)
    )
    assert [event.name for event in started] == [EVENT_PINCH_STARTED]
    for event in started:
        controller.execute(mapper.map_event(event))
    assert len(mouse.presses) == 1
    assert machine.update(GestureRecognition(GESTURE_NONE, 0.1, None, {}, True)) == []
    assert len(mouse.presses) == 1

    ended = machine.update(GestureRecognition.absent())
    assert [event.name for event in ended] == [EVENT_PINCH_ENDED]
    for event in ended:
        assert mapper.map_event(event).action == ACTION_LEFT_MOUSE_UP
        controller.execute(mapper.map_event(event))
    assert len(mouse.releases) == 1

    opened = GestureStateMachine(1, 0.25, 0.35).update(
        GestureRecognition(GESTURE_OPEN_HAND, 1.2, None, {}, True)
    )
    command = mapper.map_event(opened[0])
    assert command.action == ACTION_NO_ACTION
    assert controller.execute(command) is True
    assert len(mouse.presses) == 1
