"""Webcam capture for the MUDRA input pipeline."""

from __future__ import annotations

import cv2
import numpy as np


class Camera:
    """Reads frames from a local webcam and releases it on shutdown.

    The camera index is configurable. Opening an unavailable device returns
    ``False`` instead of raising, so the application can stop without sending
    input.
    """

    def __init__(self, index: int = 0) -> None:
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("Camera index must be an integer.")
        if index < 0:
            raise ValueError("Camera index must be zero or greater.")
        self.index = index
        self._capture: cv2.VideoCapture | None = None

    @property
    def is_open(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    def open(self) -> bool:
        """Open the configured webcam. Returns False when it is unavailable."""
        self.release()
        try:
            capture = cv2.VideoCapture(self.index)
        except cv2.error:
            return False
        if capture is None or not capture.isOpened():
            if capture is not None:
                capture.release()
            return False
        try:
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except cv2.error:
            # The buffer-size hint is optional. Opening the camera still succeeded.
            pass
        self._capture = capture
        return True

    def read(self) -> np.ndarray | None:
        """Return the next BGR frame, or None when the camera cannot produce one."""
        if not self.is_open or self._capture is None:
            return None
        try:
            ok, frame = self._capture.read()
        except cv2.error:
            return None
        if not ok or frame is None or frame.size == 0:
            return None
        return frame

    def release(self) -> None:
        """Release the webcam. Safe to call more than once."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> Camera:
        if not self.open():
            raise RuntimeError(f"Unable to open camera index {self.index}.")
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.release()
        return False
