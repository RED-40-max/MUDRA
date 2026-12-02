"""MUDRA V0.1 application loop.

The preview window is the control surface. OS commands stay off until E is
pressed while that window is focused. Q exits, and R clears gesture memory.
When OS control is on, the index fingertip maps onto the screen cursor and a
stable pinch holds the left mouse button.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2

from mudra import __version__
from mudra.capture.camera import Camera
from mudra.commands.cursor import CursorSmoother, map_camera_to_screen, screen_size
from mudra.commands.macos import MacOSController, accessibility_trusted
from mudra.commands.mapper import (
    ACTION_MOVE_CURSOR,
    CommandMapper,
    CommandRequest,
    load_config,
)
from mudra.config import CONFIG_PATH
from mudra.gestures.hand_select import select_control_hand, user_handedness
from mudra.gestures.recognizer import GestureRecognizer
from mudra.gestures.state_machine import GestureStateMachine
from mudra.tracking.hand_tracker import HandTracker, TrackingResult, draw_landmarks

LOGGER = logging.getLogger("mudra")
WINDOW_NAME = "MUDRA"
FAILED_FRAME_LIMIT = 30
MIRROR_PREVIEW = True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="mudra",
        description=(
            "MUDRA V0.1 webcam gesture prototype. "
            "OS control stays disabled until you press E in the preview window."
        ),
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index. Default: 0.")
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH,
        help="Path to the gesture mapping YAML.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to hand_landmarker.task. Defaults to models/hand_landmarker.task.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    if args.camera < 0:
        LOGGER.error("Camera index must be zero or greater.")
        return 2

    try:
        config = load_config(args.config)
    except (OSError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 2

    camera = Camera(args.camera)
    tracker: HandTracker | None = None
    controller = MacOSController()
    exit_code = 0
    try:
        if not camera.open():
            LOGGER.error(
                "Could not open camera index %s. Allow camera access for the "
                "application running Python, and check that another app is not using it.",
                args.camera,
            )
            return 1
        try:
            tracker = HandTracker(model_path=args.model)
        except (OSError, ValueError) as exc:
            LOGGER.error("%s", exc)
            return 2

        settings = config.settings
        recognizer = GestureRecognizer(
            pinch_threshold=settings.pinch_activation_threshold,
            open_hand_extension_threshold=settings.open_hand_extension_threshold,
        )
        machine = GestureStateMachine(
            confirmation_frames=settings.confirmation_frames,
            pinch_activation_threshold=settings.pinch_activation_threshold,
            pinch_release_threshold=settings.pinch_release_threshold,
            lost_hand_grace_frames=settings.lost_hand_grace_frames,
            release_confirmation_frames=settings.release_confirmation_frames,
        )
        mapper = CommandMapper(config)
        trust = accessibility_trusted()
        if trust is False:
            LOGGER.warning(
                "macOS Accessibility is not granted yet. Gesture detection still works, "
                "but clicks will be ignored after you press E until you enable "
                "Terminal, iTerm, or Cursor under Privacy & Security → Accessibility "
                "and relaunch that app."
            )
        LOGGER.info(
            "OS control is OFF. Click the preview window, then press E to enable it. "
            "Index fingertip moves the cursor; a stable pinch holds the left button. "
            "Control hand preference: %s.",
            settings.control_hand,
        )
        exit_code = _loop(
            camera,
            tracker,
            recognizer,
            machine,
            mapper,
            controller,
            settings,
        )
    except KeyboardInterrupt:
        exit_code = 0
    except Exception:
        LOGGER.exception("MUDRA stopped because of an unexpected error.")
        exit_code = 1
    finally:
        controller.stop()
        if tracker is not None:
            tracker.close()
        camera.release()
        cv2.destroyAllWindows()
    return exit_code


def _loop(
    camera: Camera,
    tracker: HandTracker,
    recognizer: GestureRecognizer,
    machine: GestureStateMachine,
    mapper: CommandMapper,
    controller: MacOSController,
    settings,
) -> int:
    previous = time.perf_counter()
    fps = 0.0
    failed_reads = 0
    failed_detects = 0
    last_event = "-"
    display_width, display_height = screen_size()
    smoother = CursorSmoother(settings.cursor_smoothing)

    while True:
        frame = camera.read()
        if frame is None:
            failed_reads += 1
            produced = _pause_output(machine, mapper, controller, smoother)
            if produced is not None:
                last_event = produced
            if failed_reads == 1:
                LOGGER.error("Camera read failed. Output is paused.")
            if failed_reads >= FAILED_FRAME_LIMIT:
                LOGGER.error("Camera stopped producing frames. Output disabled.")
                return 1
            time.sleep(0.01)
            continue
        failed_reads = 0

        if MIRROR_PREVIEW:
            frame = cv2.flip(frame, 1)

        try:
            tracking = tracker.detect(frame)
        except Exception as exc:
            failed_detects += 1
            produced = _pause_output(machine, mapper, controller, smoother)
            if produced is not None:
                last_event = produced
            if failed_detects == 1:
                LOGGER.error("Hand tracker error: %s", exc)
            if failed_detects >= FAILED_FRAME_LIMIT:
                LOGGER.error("Hand tracker stopped receiving frames. Output disabled.")
                return 1
            time.sleep(0.01)
            continue
        failed_detects = 0

        hand = select_control_hand(
            tracking,
            preference=settings.control_hand,
            mirrored=MIRROR_PREVIEW,
        )
        if hand is None:
            recognition = recognizer.recognize(None)
            smoother.reset()
        else:
            recognition = recognizer.recognize(hand.landmarks)

        produced = _dispatch(machine.update(recognition), mapper, controller)
        if produced is not None:
            last_event = produced

        if (
            settings.move_cursor
            and controller.enabled
            and recognition.hand_present
            and recognition.index_tip is not None
        ):
            target = map_camera_to_screen(
                recognition.index_tip.x,
                recognition.index_tip.y,
                display_width,
                display_height,
                margin=settings.cursor_margin,
            )
            smoothed = smoother.update(*target)
            controller.execute(
                CommandRequest(
                    ACTION_MOVE_CURSOR,
                    "CURSOR_TRACK",
                    {"x": smoothed[0], "y": smoothed[1]},
                )
            )

        now = time.perf_counter()
        elapsed = now - previous
        previous = now
        if elapsed > 0:
            instant = 1.0 / elapsed
            fps = instant if fps == 0.0 else (0.9 * fps + 0.1 * instant)

        canvas = draw_landmarks(frame, tracking)
        if recognition.index_tip is not None and frame.size:
            _draw_pointer_target(canvas, recognition.index_tip.x, recognition.index_tip.y)
        _draw_hud(
            canvas,
            hand_label=_hand_label(tracking, hand),
            raw_gesture=recognition.gesture,
            stable_gesture=machine.confirmed_gesture,
            event_name=last_event,
            pinch_distance=recognition.pinch_distance,
            fps=fps,
            os_enabled=controller.enabled,
            accessibility=accessibility_trusted(),
            control_hand=settings.control_hand,
        )
        cv2.imshow(WINDOW_NAME, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            return 0
        if key in (ord("e"), ord("E")):
            _toggle_control(controller, smoother)
        elif key in (ord("r"), ord("R")):
            last_event = _reset(machine, mapper, controller, smoother)

    return 0


def _dispatch(events, mapper: CommandMapper, controller: MacOSController) -> str | None:
    last_name = None
    for event in events:
        command = mapper.map_event(event)
        if not controller.enabled:
            LOGGER.info("%s -> %s (not sent; OS control is off)", event.name, command.action)
        elif controller.execute(command):
            LOGGER.info("%s -> %s", event.name, command.action)
        else:
            LOGGER.info("%s -> %s (not sent)", event.name, command.action)
        last_name = event.name
    return last_name


def _pause_output(
    machine: GestureStateMachine,
    mapper: CommandMapper,
    controller: MacOSController,
    smoother: CursorSmoother,
) -> str | None:
    """Release any held button and forget a pinch while frames are failing."""
    produced = _dispatch(machine.reset(), mapper, controller)
    controller.release_pointer()
    smoother.reset()
    return produced


def _toggle_control(controller: MacOSController, smoother: CursorSmoother) -> None:
    if controller.enabled:
        controller.disable()
        smoother.reset()
        LOGGER.info("OS control disabled.")
        return
    controller.enable()


def _reset(
    machine: GestureStateMachine,
    mapper: CommandMapper,
    controller: MacOSController,
    smoother: CursorSmoother,
) -> str:
    produced = _dispatch(machine.reset(), mapper, controller)
    controller.release_pointer()
    smoother.reset()
    LOGGER.info("Gesture recognition reset.")
    return produced or "-"


def _hand_label(tracking: TrackingResult, selected) -> str:
    count = len(tracking.hands)
    if selected is None:
        return "none"
    physical = user_handedness(selected.handedness, mirrored=MIRROR_PREVIEW)
    name = physical or selected.handedness or "unknown"
    if selected.confidence is None:
        label = f"{name} (ctrl)"
    else:
        label = f"{name} {selected.confidence:.2f} (ctrl)"
    if count > 1:
        return f"{label} (+{count - 1})"
    return label


def _draw_pointer_target(frame, x: float, y: float) -> None:
    height, width = frame.shape[:2]
    px = int(min(max(x, 0.0), 1.0) * max(width - 1, 0))
    py = int(min(max(y, 0.0), 1.0) * max(height - 1, 0))
    cv2.circle(frame, (px, py), 10, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.drawMarker(frame, (px, py), (0, 255, 255), cv2.MARKER_CROSS, 16, 1, cv2.LINE_AA)


def _draw_hud(
    frame,
    *,
    hand_label: str,
    raw_gesture: str,
    stable_gesture: str,
    event_name: str,
    pinch_distance: float | None,
    fps: float,
    os_enabled: bool,
    accessibility: bool | None,
    control_hand: str,
) -> None:
    pinch_text = "-" if pinch_distance is None else f"{pinch_distance:.2f}"
    os_text = "ON" if os_enabled else "OFF"
    if accessibility is True:
        ax_text = "granted"
    elif accessibility is False:
        ax_text = "DENIED"
    else:
        ax_text = "unknown"
    lines = [
        f"MUDRA {__version__}",
        f"FPS: {fps:4.1f}",
        f"Hand: {hand_label}",
        f"Prefer: {control_hand}",
        f"Raw: {raw_gesture}",
        f"Stable: {stable_gesture}",
        f"Event: {event_name}",
        f"Pinch: {pinch_text}",
        f"OS control: {os_text}",
        f"Accessibility: {ax_text}",
        "Keys: Q quit, E OS control, R reset",
    ]
    panel_height = 16 + 22 * len(lines)
    cv2.rectangle(frame, (8, 8), (470, 8 + panel_height), (24, 24, 24), -1)
    y = 30
    for line in lines:
        if line.startswith("OS control: ON") or line.startswith("Accessibility: DENIED"):
            color = (40, 40, 230)
        elif line.startswith("OS control: OFF") or line.startswith("Accessibility: granted"):
            color = (40, 200, 40)
        else:
            color = (240, 240, 240)
        cv2.putText(frame, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        y += 22


if __name__ == "__main__":
    raise SystemExit(main())
