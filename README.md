# MUDRA

Motion-based User-driven Desktop Recognition and Actuation. A webcam tracks your hand, and stable gestures can stand in for mouse or keyboard actions.

## Inspiration

The name MUDRA is inspired by Bharatanatyam, a classical South Indian dance form originating in Tamil Nadu. In Bharatanatyam, dancers use symbolic hand gestures called *mudras* to communicate stories, emotions, objects, and ideas.

![Bharatanatyam Mudras](docs/kataMEX.jpeg)

I've always found the idea of communicating through hand gestures interesting. With MUDRA, I wanted to explore a similar concept in technology. Instead of communicating a story to an audience, what if we could communicate our intentions directly to a computer using our hands?

Another inspiration for this project is Marvel's Iron Man, particularly the scenes where Tony Stark interacts with floating holographic interfaces using hand gestures.

![Iron Man Holographic Interface](docs/ironMan.gif)

While I'm nowhere near creating actual holographic interfaces, I wanted to see how much of that interaction could be recreated using a regular webcam and computer vision.

This is a personal project where I'm experimenting with gesture recognition, computer vision, and different ways humans can interact with computers.

## V0.1

Version 0.1 is a local proof of concept. It opens the webcam, draws the detected hand, recognizes a pinch and an open palm, moves the cursor using the index fingertip, and can hold the left mouse button while a pinch stays confirmed.

It is not yet a replacement for a mouse or keyboard.

<!-- INSERT PROJECT DEMO HERE -->
<!-- ![MUDRA V0.1 Demo](docs/images/demo.gif) -->

## V0.1 scope

Included:

- Webcam capture with OpenCV
- Hand landmarks from the MediaPipe Hand Landmarker task (up to two hands)
- Palm-size-normalized pinch and finger-extension measurements
- Three frame labels: `PINCH`, `OPEN_HAND`, and `NONE`
- A confirmation counter and separate pinch press/release thresholds
- A YAML map from stable events to a fixed set of commands
- Optional macOS pointer and keyboard actions through `pynput`
- Index-fingertip cursor mapping from the mirrored camera frame onto the screen
- Basic clicking and dragging
- Physical right-hand preference with mirrored Left/Right labels corrected
- A debug window with landmarks, the current decision, and an FPS counter

Not included:

- Machine-learning training or a learned gesture classifier
- Advanced cursor acceleration or precision controls
- Voice, custom profiles, extra sensors, or control of other devices
- A graphical settings app or any network service
- Actual holograms (unfortunately)

The default map moves the cursor from the index fingertip while OS control is on, presses the left button when a pinch is confirmed, and releases it when the pinch ends. An open hand is recognized and shown, and the default map gives it `NO_ACTION`.

Earlier experiments in `initalWork/` and reference notes in `IntrestingDocs/` are separate from this package and are left as they were.

## Current gestures

| Gesture | Action |
| --- | --- |
| Index fingertip movement | Move the cursor |
| Thumb-index pinch | Press the left mouse button |
| Hold pinch and move | Drag |
| Release pinch | Release the left mouse button |
| Open palm | Recognized, but no action |

<!-- INSERT SCREENSHOT OF GESTURE TRACKING HERE -->
<!-- ![Gesture Tracking](docs/images/gesture-tracking.png) -->

## Stack

- Python 3.11 or newer
- OpenCV
- MediaPipe Tasks
- NumPy
- pynput
- PyYAML
- pytest for automated tests
- macOS, including Apple Silicon

Dependencies are installed with a virtual environment and pip.

## Install

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

`requirements.txt` lists the same runtime packages plus pytest, if you prefer:

```bash
python -m pip install -r requirements.txt
```

The editable install above is what puts the `mudra` package on the command path.

## Hand Landmarker model

MUDRA does not download the model by itself. Google publishes it from the [Hand Landmarker guide](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker).

That page links to the float16 task bundle:

```text
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

Save it as `models/hand_landmarker.task`:

```bash
mkdir -p models

curl -L -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

The task file is intentionally not committed. Tracking loads whatever file is at that path and refuses to start when it is missing.

## Run

```bash
python -m mudra.main
```

Useful options:

```bash
python -m mudra.main --camera 0
python -m mudra.main --config src/mudra/config/gestures.yaml
python -m mudra.main --model models/hand_landmarker.task
```

OS control is off when the window opens.

The preview is mirrored horizontally so the skeleton lines up with a selfie view. Gesture decisions use that mirrored frame. Handedness labels on the HUD are corrected back to your physical Left/Right.

By default, the physical right hand drives control (`settings.control_hand`); the other hand is drawn only.

## Keyboard controls

Click the preview window first. OpenCV reads these keys from that window, not from the terminal.

| Key | Action |
| --- | --- |
| `Q` | Quit, release the webcam, and release a held left button |
| `E` | Enable or disable OS control |
| `R` | Reset gesture memory. An active pinch ends, so a held button is released |

`Ctrl+C` in the terminal also shuts down and releases a held button.

## macOS permissions

Two separate permissions matter:

1. **Camera.** System Settings → Privacy & Security → Camera. Enable the app that launched Python (Terminal, iTerm, VS Code, or Cursor). macOS usually prompts the first time the webcam opens.

2. **Accessibility.** System Settings → Privacy & Security → Accessibility. Enable that same app before expecting clicks. Camera access does not grant this. `pynput` can report success while macOS silently drops the events until Accessibility is allowed. Quit and relaunch the terminal after changing it.

MUDRA never runs a shell command from a gesture. The executor only implements:

- `LEFT_MOUSE_DOWN`
- `LEFT_MOUSE_UP`
- `LEFT_CLICK`
- `MOVE_CURSOR`
- `SCROLL`
- `KEY_PRESS`
- `NO_ACTION`

In V0.1 the YAML file binds the pinch events to the left mouse button. Cursor movement is handled separately. The remaining actions are available for later mappings.

## Configuration

`src/mudra/config/gestures.yaml` is the gesture map:

```yaml
gestures:
  PINCH_STARTED: LEFT_MOUSE_DOWN
  PINCH_ENDED: LEFT_MOUSE_UP
  OPEN_HAND_DETECTED: NO_ACTION

settings:
  confirmation_frames: 2
  release_confirmation_frames: 4
  pinch_activation_threshold: 0.32
  pinch_release_threshold: 0.50
  open_hand_extension_threshold: 0.85
  lost_hand_grace_frames: 10
  control_hand: right
  move_cursor: true
  cursor_smoothing: 0.35
  cursor_margin: 0.12
```

Pinch distance is the thumb-tip to index-tip length in the camera plane, divided by a hand-size estimate (the larger of palm width and wrist–middle knuckle).

A value at or below `0.32` can begin a pinch. After the pinch is confirmed, it continues until the value rises above `0.50` for `release_confirmation_frames`.

Using separate activation and release thresholds helps prevent the mouse button from rapidly switching between pressed and released.

Brief tracking dropouts up to `lost_hand_grace_frames` do not end the pinch. Cursor motion maps the index tip through an inset camera region onto the screen with exponential smoothing.

An unknown action name is rejected when the file is loaded. An event with no entry becomes `NO_ACTION`.

`MOVE_CURSOR` expects payload fields `x` and `y`.

`SCROLL` expects `dx` and `dy`.

`KEY_PRESS` expects `key` and taps one character or `space`, `enter`, `esc`, `tab`, or `backspace`.

V0.1's discrete gesture recognizer does not send these payloads. Cursor movement is handled separately.

## Tests

```bash
pytest
```

The tests use synthetic landmarks and fake pointer devices. They do not open a camera and they do not move the real mouse.

## Troubleshooting

- **The camera does not open.** Grant Camera permission to the app running Python, close other apps that are using the webcam, and try `--camera 1` if the default device is a phone or virtual camera.

- **The terminal prints MediaPipe `INFO` lines at startup.** Those come from the Hand Landmarker runtime while the model loads. MUDRA is still starting. A line that begins with `ERROR` from MUDRA itself is the one to act on.

- **The model error names `hand_landmarker.task`.** Download the official file into `models/` using the command above. A path from an older script will not be picked up automatically.

- **No hand appears.** Keep the full hand in frame, improve the light, and avoid a busy background. The overlay stays on `Hand: none` until MediaPipe reports 21 landmarks.

- **Pinch never confirms.** Watch `Raw`, `Stable`, and `Pinch` in the overlay. Try increasing `pinch_activation_threshold` or lowering `confirmation_frames` in the YAML, then restart. A pinch that only lasts a frame or two may be ignored depending on the confirmation settings.

- **The button chatters.** Raise `confirmation_frames` or widen the gap between the activation and release thresholds.

- **E is on, but nothing clicks.** Check macOS Accessibility permissions. The overlay shows `Accessibility: DENIED` when the process is not trusted. Enable the app that launched Python under System Settings → Privacy & Security → Accessibility, quit that app completely, relaunch it, then run MUDRA again. Camera permission alone is not enough.

- **The pinch releases on its own.** The hand may have been lost for longer than `lost_hand_grace_frames`. Move back into view and pinch again.

- **The cursor is shaky.** Experiment with `cursor_smoothing`, camera positioning, and lighting.

## Limitations

- Proof of concept only.
- The pointer follows the index fingertip, and pinch holds the left button for a basic drag, but there is no fine pointer acceleration curve yet.
- Gesture recognition uses rules based on thumb-index distance and finger extension. There is no trained gesture classifier.
- One preferred physical hand controls input (`control_hand`). The other is visual only.
- A long tracking dropout releases the button after the configured grace period.
- The preview is mirrored; HUD handedness is corrected to your physical Left/Right.
- `OPEN_HAND` is displayed and, with the default map, does nothing.
- macOS only for real input. The gesture math itself is platform-neutral.
- No profiles, voice, extra hardware, or multi-device control.

## Later versions

Some things I want to experiment with in later versions:

- [x] Hand tracking
- [x] Pinch recognition
- [x] Open-palm recognition
- [x] Cursor movement
- [x] Basic clicking and dragging
- [ ] More gestures
- [ ] Scrolling and right-clicking
- [ ] Keyboard shortcuts
- [ ] Better cursor precision
- [ ] Two-handed controls
- [ ] Custom gesture mappings
- [ ] Per-user profiles
- [ ] Machine-learning-based gesture recognition
- [ ] Voice and gesture integration
- [ ] Additional sensors
- [ ] Multi-device control
- [ ] 3D hand tracking and spatial interaction
- [ ] Augmented reality and holographic-style interfaces

These are ideas I want to explore as I continue working on this project, rather than a fixed development plan.

New capabilities should arrive as new recognizer outputs or new YAML actions. The command executor should keep receiving event names rather than camera frames.

See [docs/architecture.md](docs/architecture.md) for more information.

---

Still learning, experimenting, and figuring things out as I go. :)