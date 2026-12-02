"""Map mirrored camera coordinates to screen cursor positions."""

from __future__ import annotations


def screen_size() -> tuple[int, int]:
    """Return the main display size in points (macOS) or a safe fallback."""
    try:
        from AppKit import NSScreen

        frame = NSScreen.mainScreen().frame()
        width = int(frame.size.width)
        height = int(frame.size.height)
        if width > 0 and height > 0:
            return width, height
    except Exception:
        pass
    return 1440, 900


def map_camera_to_screen(
    x: float,
    y: float,
    screen_width: int,
    screen_height: int,
    *,
    margin: float = 0.12,
) -> tuple[int, int]:
    """Map a normalized camera point onto the screen.

    ``margin`` insets the active camera region so the user does not need to
    reach the absolute frame edges. Values outside the inset clamp to the
    screen edge.
    """
    if screen_width < 1 or screen_height < 1:
        raise ValueError("Screen size must be positive.")
    inset = float(margin)
    if inset < 0 or inset >= 0.5:
        raise ValueError("margin must be in [0, 0.5).")

    left = inset
    right = 1.0 - inset
    top = inset
    bottom = 1.0 - inset
    span_x = max(right - left, 1e-6)
    span_y = max(bottom - top, 1e-6)

    nx = (float(x) - left) / span_x
    ny = (float(y) - top) / span_y
    nx = 0.0 if nx < 0.0 else 1.0 if nx > 1.0 else nx
    ny = 0.0 if ny < 0.0 else 1.0 if ny > 1.0 else ny

    pixel_x = int(round(nx * (screen_width - 1)))
    pixel_y = int(round(ny * (screen_height - 1)))
    return pixel_x, pixel_y


class CursorSmoother:
    """Exponential moving average for cursor targets."""

    def __init__(self, smoothing: float = 0.35) -> None:
        alpha = float(smoothing)
        if alpha <= 0.0 or alpha > 1.0:
            raise ValueError("cursor_smoothing must be in (0, 1].")
        self.smoothing = alpha
        self._x: float | None = None
        self._y: float | None = None

    def reset(self) -> None:
        self._x = None
        self._y = None

    def update(self, x: float, y: float) -> tuple[int, int]:
        fx = float(x)
        fy = float(y)
        if self._x is None or self._y is None:
            self._x = fx
            self._y = fy
        else:
            a = self.smoothing
            self._x = (a * fx) + ((1.0 - a) * self._x)
            self._y = (a * fy) + ((1.0 - a) * self._y)
        return int(round(self._x)), int(round(self._y))
