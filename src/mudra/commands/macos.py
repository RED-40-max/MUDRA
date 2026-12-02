"""macOS pointer and keyboard actions.

Nothing is sent until :meth:`MacOSController.enable` is called. The controller
only performs the fixed actions listed in the gesture config. It never runs a
shell command from a gesture name.

macOS drops synthesized mouse and keyboard events unless the app that launched
Python is allowed in System Settings → Privacy & Security → Accessibility.
Camera access is a separate permission and does not grant input control. Grant
Accessibility to the launcher app (Terminal, iTerm, or Cursor), not to the
``python`` binary itself, then quit and relaunch that app.
"""

from __future__ import annotations

import logging
from typing import Mapping

from pynput.keyboard import Controller as KeyboardController
from pynput.keyboard import Key
from pynput.mouse import Button
from pynput.mouse import Controller as MouseController

from mudra.commands.mapper import (
    ACTION_KEY_PRESS,
    ACTION_LEFT_CLICK,
    ACTION_LEFT_MOUSE_DOWN,
    ACTION_LEFT_MOUSE_UP,
    ACTION_MOVE_CURSOR,
    ACTION_NO_ACTION,
    ACTION_SCROLL,
    CommandRequest,
)

LOGGER = logging.getLogger(__name__)

_SPECIAL_KEYS = {
    "space": Key.space,
    "enter": Key.enter,
    "return": Key.enter,
    "esc": Key.esc,
    "escape": Key.esc,
    "tab": Key.tab,
    "backspace": Key.backspace,
}


def accessibility_trusted() -> bool | None:
    """Return whether macOS trusts this process for Accessibility.

    ``True`` means synthetic input should be allowed. ``False`` means macOS
    will silently ignore clicks. ``None`` means the check could not run (for
    example, PyObjC is missing), so trust is unknown.
    """
    try:
        from ApplicationServices import AXIsProcessTrusted
    except Exception:
        return None
    try:
        return bool(AXIsProcessTrusted())
    except Exception:
        return None


def prompt_accessibility_trust() -> bool | None:
    """Ask macOS to show the Accessibility prompt if trust is missing.

    Returns the trust state after the call, or ``None`` when the check is
    unavailable. The dialog may only appear once per app until the user
    changes System Settings.
    """
    try:
        from ApplicationServices import AXIsProcessTrustedWithOptions
        from Foundation import NSDictionary
    except Exception:
        return accessibility_trusted()
    try:
        options = NSDictionary.dictionaryWithObject_forKey_(True, "AXTrustedCheckOptionPrompt")
        return bool(AXIsProcessTrustedWithOptions(options))
    except Exception:
        return accessibility_trusted()


class MacOSController:
    """Send a small set of pointer and keyboard actions on macOS.

    Pass ``mouse`` and ``keyboard`` only from tests. Production code leaves
    them empty so pynput devices are created at the moment control is enabled.
    """

    def __init__(self, mouse=None, keyboard=None) -> None:
        self._mouse = mouse
        self._keyboard = keyboard
        self._enabled = False
        self._left_down = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    def enable(self) -> None:
        """Allow command execution. This is the explicit runtime opt-in."""
        if self._mouse is None:
            self._mouse = MouseController()
        if self._keyboard is None:
            self._keyboard = KeyboardController()
        self._enabled = True
        trust = prompt_accessibility_trust()
        if trust is False:
            LOGGER.error(
                "OS control is ON inside MUDRA, but macOS Accessibility is NOT "
                "granted to the app that launched Python. Clicks will be ignored. "
                "Open System Settings → Privacy & Security → Accessibility, enable "
                "Terminal, iTerm, or Cursor (whichever you used), then quit and "
                "relaunch that app before trying again."
            )
        elif trust is True:
            LOGGER.warning("OS control enabled. Accessibility is granted.")
        else:
            LOGGER.warning(
                "OS control enabled. Could not verify Accessibility; if clicks "
                "do nothing, grant it to the launcher app and relaunch."
            )

    def disable(self) -> None:
        """Stop sending input and release the left button if MUDRA is holding it."""
        self._enabled = False
        self.release_pointer()

    def stop(self) -> None:
        """Shutdown alias for :meth:`disable`."""
        self.disable()

    def release_pointer(self) -> None:
        """Release the left button if this controller pressed it.

        A button that is already up is left alone, so a lost hand does not
        generate an extra mouse event.
        """
        if not self._left_down or self._mouse is None:
            return
        self._mouse.release(Button.left)
        self._left_down = False

    def execute(self, command: CommandRequest) -> bool:
        """Perform ``command`` when OS control is enabled.

        Returns False when control is off, the action is unknown, or the
        payload is incomplete. Unknown actions are ignored.
        """
        if not self._enabled:
            return False
        action = command.action
        payload = command.payload or {}
        if action == ACTION_NO_ACTION:
            return True
        if action == ACTION_LEFT_MOUSE_DOWN:
            return self._left_down_action()
        if action == ACTION_LEFT_MOUSE_UP:
            self.release_pointer()
            return True
        if action == ACTION_LEFT_CLICK:
            return self._left_click()
        if action == ACTION_MOVE_CURSOR:
            return self._move_cursor(payload)
        if action == ACTION_SCROLL:
            return self._scroll(payload)
        if action == ACTION_KEY_PRESS:
            return self._key_press(payload)
        LOGGER.warning("Ignoring unknown action %s.", action)
        return False

    def _left_down_action(self) -> bool:
        if self._mouse is None:
            return False
        if self._left_down:
            return True
        self._mouse.press(Button.left)
        self._left_down = True
        return True

    def _left_click(self) -> bool:
        if self._mouse is None:
            return False
        self.release_pointer()
        self._mouse.click(Button.left, 1)
        return True

    def _move_cursor(self, payload: Mapping[str, object]) -> bool:
        if self._mouse is None:
            return False
        point = _pair(payload, "x", "y")
        if point is None:
            return False
        self._mouse.position = point
        return True

    def _scroll(self, payload: Mapping[str, object]) -> bool:
        if self._mouse is None:
            return False
        horizontal = _as_int(payload.get("dx", 0))
        vertical = _as_int(payload.get("dy", 0))
        if horizontal is None or vertical is None:
            return False
        self._mouse.scroll(horizontal, vertical)
        return True

    def _key_press(self, payload: Mapping[str, object]) -> bool:
        if self._keyboard is None:
            return False
        key = _resolve_key(payload.get("key"))
        if key is None:
            return False
        self._keyboard.press(key)
        self._keyboard.release(key)
        return True


def _pair(payload: Mapping[str, object], first: str, second: str) -> tuple[int, int] | None:
    if first not in payload or second not in payload:
        return None
    x = _as_int(payload[first])
    y = _as_int(payload[second])
    if x is None or y is None:
        return None
    return (x, y)


def _as_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _resolve_key(value: object):
    if not isinstance(value, str) or not value:
        return None
    lowered = value.lower()
    if lowered in _SPECIAL_KEYS:
        return _SPECIAL_KEYS[lowered]
    if len(value) == 1:
        return value
    return None
