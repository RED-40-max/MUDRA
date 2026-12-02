# MUDRA V0.1 architecture

V0.1 is one pipeline. Each stage owns one kind of data and returns it to the next stage. Nothing past gesture recognition is allowed to read camera pixels, and nothing before the command executor is allowed to touch the pointer.

```text
Camera
  -> Hand tracking
  -> Feature extraction
  -> Gesture recognition
  -> State machine
  -> Command mapping
  -> OS execution
```

```mermaid
flowchart LR
    Camera[Camera frames] --> Tracker[HandTracker]
    Tracker --> Features[Feature functions]
    Features --> Recognizer[GestureRecognizer]
    Recognizer --> State[GestureStateMachine]
    State --> Mapper[CommandMapper]
    Mapper --> OS[MacOSController]
```

The debug window reads the same objects the pipeline just produced. It does not make a second gesture decision.

## What crosses each boundary

| Stage | Module | Produces | Does not know about |
| --- | --- | --- | --- |
| Capture | `capture/camera.py` | BGR frames, or `None` when the device fails | Hands, gestures, the pointer |
| Tracking | `tracking/hand_tracker.py` | `TrackingResult`: up to two hands, 21 landmarks each, handedness and confidence when MediaPipe provides them | Pinch rules, YAML, mouse buttons |
| Features | `gestures/features.py` | Distances, palm width, normalized thumb-index distance, index-tip position, per-finger extension | Labels and commands |
| Recognition | `gestures/recognizer.py` | `GestureRecognition` for one frame: `PINCH`, `OPEN_HAND`, or `NONE`, plus the pinch distance | Frame history and OS input |
| State machine | `gestures/state_machine.py` | Stable gesture plus events: `PINCH_STARTED`, `PINCH_ENDED`, `OPEN_HAND_DETECTED` | Which command an event runs |
| Mapping | `commands/mapper.py` | `CommandRequest` looked up from `config/gestures.yaml` | How a click is sent |
| Execution | `commands/macos.py` | A fixed pointer or keyboard action, and only after `enable()` | Landmarks and cameras |

`main.py` is the only place that constructs all of these and orders the calls.

## Runtime behavior that matters

The Hand Landmarker is created in **video** mode. Each webcam frame is passed to `detect_for_video` and the landmarks for that frame come back before recognition runs. Live-stream mode would deliver results on a callback and may skip frames, so the overlay and the click could describe different moments.

The preview is flipped horizontally before tracking. Landmark drawing then matches the image the user sees. MediaPipe's Left/Right labels are swapped back to the user's physical hands for selection and the HUD. By default the physical right hand drives recognition and cursor motion; the other hand is drawn only.

While OS control is enabled, the index fingertip is mapped from normalized camera coordinates onto the main display each frame (`MOVE_CURSOR`), with margin inset and exponential smoothing. Pinch events still press and release the left button independently of that motion.

Pinch hysteresis lives in the state machine, not in the YAML action. The recognizer's `PINCH` label uses the activation threshold so the overlay can show the raw frame. The state machine keeps a confirmed pinch until the distance passes the higher release threshold, and it waits for `confirmation_frames` before changing the stable gesture. `PINCH_STARTED` is emitted on the transition into a pinch and is not repeated while the pinch is held. `PINCH_ENDED` is first in the list when the next gesture is an open hand, so the button is released before anything else.

A hand that disappears resets the state machine on that frame. A camera read failure or a tracker exception does the same and releases the left button if MUDRA pressed it. Recovery has to confirm the pinch again. That favors a dropped drag over a stuck button.

`MacOSController` starts disabled. `execute` returns without touching pynput until `enable()`. Disabling, stopping, resetting with `R`, losing the hand, or failing to read frames all release the left button when this process is the one holding it. There is no path that turns a gesture name into a shell command. Action names that are not in the fixed set are rejected while the YAML is loaded, and they are ignored if one still reaches `execute`.

## Where a later version plugs in

The command side should stay stable while the sensors and the recognizer change.

- **Another camera or a recorded video.** Replace `Camera` with something that yields frames. `HandTracker.detect` does not care which device produced the frame.
- **Another tracker, or a glove.** Replace `HandTracker` as long as the replacement returns 21 landmarks in this order, or skip tracking and feed `GestureRecognition` values straight into the state machine.
- **A learned classifier.** Replace the body of `GestureRecognizer.recognize`. Keep the returned `GestureRecognition`, including `pinch_distance` if hysteresis should still apply. The state machine, YAML, and executor stay as they are.
- **A new gesture.** Emit a new event name from the state machine and add one line under `gestures:` in the YAML. No change to `MacOSController` is required when the action already exists.
- **A new OS action.** Add the name to `KNOWN_ACTIONS` and handle it in `MacOSController.execute`. The recognizer still should not import that module.
- **Cursor motion, scrolling, or a key tap.** The executor already accepts `MOVE_CURSOR` (`x`, `y`), `SCROLL` (`dx`, `dy`), and `KEY_PRESS` (`key`). A future mapper can attach a payload to a `CommandRequest`. V0.1's pinch map does not.

Avoid importing `commands` from `gestures`, or `gestures` from `tracking`. The dependency direction is capture and tracking toward gestures, then gestures toward commands, with `main` wiring them together.
