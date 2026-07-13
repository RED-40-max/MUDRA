# MUDRA-V1

**MUDRA** stands for **Multi-modal User-directed Desktop Runtime Actuation**.

The name is inspired by mudras in Indian dance, where hand gestures are used to communicate meaning. MUDRA applies that same idea to computers: using hand gestures to control what happens on a laptop.

## Project Goal

MUDRA is an experimental hands-free computer control system using a camera, hand tracking, and eventually voice input.

The long-term goal is to let users interact with their computer without relying on a traditional keyboard or mouse.

| Version | Focus                                             |
| ------- | ------------------------------------------------- |
| V1      | Camera-based controls using MediaPipe             |
| V2      | Thin sensor gloves for more accurate tracking     |
| V3      | Native OS integration and custom Linux interfaces |

## Current Prototype

MUDRA-V1 focuses on building a simple one-handed gesture keyboard.

Planned controls include:

* wrist rotation to select characters
* thumb movement for key down and key up
* fist gesture to finish typing
* visual overlays showing detected landmarks, selected keys, and confidence
* future cursor, click, drag, resize, and push-to-talk controls

## Basic Workflow

```text
Camera Input
    ↓
MediaPipe Hand Landmarks
    ↓
Gesture Detection / Classification
    ↓
Keyboard or Desktop Action
```

Gesture recognition may use normalized hand coordinates with simple models such as KNN or Random Forest. To prevent accidental inputs, actions may only trigger after the same gesture is detected across several consecutive frames.

## Status

MUDRA-V1 is currently an early prototype. The controls, models, and interface will change as the project is tested and developed.
