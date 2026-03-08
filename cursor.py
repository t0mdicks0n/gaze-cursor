"""Smoothed cursor movement and dwell-click logic."""

import time
import pyautogui

pyautogui.FAILSAFE = False  # Don't abort when cursor hits corner
pyautogui.PAUSE = 0         # No delay between pyautogui calls


class CursorController:
    def __init__(self, config: dict):
        self.smoothing_alpha = config["smoothing_alpha"]
        self.dwell_time_s = config["dwell_time_ms"] / 1000.0
        self.dwell_radius = config["dwell_radius_px"]
        self.speed_mult = config["cursor_speed_multiplier"]

        self.screen_w, self.screen_h = pyautogui.size()
        self.menu_bar_height = 25  # macOS menu bar

        # Smoothing state
        self._smooth_x = self.screen_w / 2
        self._smooth_y = self.screen_h / 2

        # Dwell state
        self._dwell_x = 0.0
        self._dwell_y = 0.0
        self._dwell_start = None

    def update(self, screen_x: float, screen_y: float) -> tuple[int, int, float]:
        """
        Given raw mapped screen coordinates, apply smoothing, move cursor,
        and compute dwell progress.

        Returns (final_x, final_y, dwell_progress 0.0-1.0).
        If dwell_progress >= 1.0, a click should fire.
        """
        # Apply speed multiplier (relative to screen center)
        cx, cy = self.screen_w / 2, self.screen_h / 2
        screen_x = cx + (screen_x - cx) * self.speed_mult
        screen_y = cy + (screen_y - cy) * self.speed_mult

        # Exponential moving average
        a = self.smoothing_alpha
        self._smooth_x = a * screen_x + (1 - a) * self._smooth_x
        self._smooth_y = a * screen_y + (1 - a) * self._smooth_y

        # Clamp to screen bounds
        fx = max(0, min(int(self._smooth_x), self.screen_w - 1))
        fy = max(0, min(int(self._smooth_y), self.screen_h - 1))

        # Move cursor
        pyautogui.moveTo(fx, fy, _pause=False)

        # Dwell click logic
        dwell_progress = 0.0

        # Skip dwell in menu bar area
        if fy <= self.menu_bar_height:
            self._dwell_start = None
            return (fx, fy, 0.0)

        dist = ((fx - self._dwell_x) ** 2 + (fy - self._dwell_y) ** 2) ** 0.5

        if dist > self.dwell_radius:
            # Cursor moved outside dwell zone — reset
            self._dwell_x = fx
            self._dwell_y = fy
            self._dwell_start = time.time()
            dwell_progress = 0.0
        else:
            if self._dwell_start is None:
                self._dwell_start = time.time()
            elapsed = time.time() - self._dwell_start
            dwell_progress = min(elapsed / self.dwell_time_s, 1.0)

        return (fx, fy, dwell_progress)

    def click(self, x: int, y: int):
        """Perform a left click and reset dwell state."""
        pyautogui.click(x, y, _pause=False)
        self._dwell_start = None
        # Set a cooldown by pushing dwell start into the future
        self._dwell_start = time.time() + 0.5  # 500ms cooldown before next dwell

    def reset_dwell(self):
        self._dwell_start = None
