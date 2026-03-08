"""Calibration UI (AppKit fullscreen) and affine mapping."""

import threading
import time

import numpy as np
from sklearn.linear_model import LinearRegression

import objc
from AppKit import (
    NSApplication,
    NSBezierPath,
    NSColor,
    NSFont,
    NSFontAttributeName,
    NSForegroundColorAttributeName,
    NSMakeRect,
    NSScreen,
    NSView,
    NSWindow,
    NSWindowStyleMaskBorderless,
    NSBackingStoreBuffered,
    NSFloatingWindowLevel,
    NSAttributedString,
)
from Foundation import NSTimer, NSRunLoop, NSDefaultRunLoopMode

from config import load_calibration, save_calibration
from tracker import EyeTracker

# Number of samples to collect per calibration point
SAMPLES_PER_POINT = 25
SAMPLE_DELAY_S = 0.05  # seconds between samples


class CalibrationMapping:
    """Maps 4 gaze features to screen coordinates using linear regression."""

    def __init__(self):
        self.model_x = None
        self.model_y = None

    def fit(self, feature_samples: list[np.ndarray], screen_points: list[tuple[float, float]]):
        """Fit regression: 4 gaze features -> screen x, y."""
        X = np.array(feature_samples)  # shape (N, 4)
        S = np.array(screen_points)    # shape (N, 2)

        self.model_x = LinearRegression().fit(X, S[:, 0])
        self.model_y = LinearRegression().fit(X, S[:, 1])

        # Print fit quality and model weights
        pred_x = self.model_x.predict(X)
        pred_y = self.model_y.predict(X)
        err_x = np.mean(np.abs(pred_x - S[:, 0]))
        err_y = np.mean(np.abs(pred_y - S[:, 1]))
        print(f"  Calibration fit error: x={err_x:.1f}px y={err_y:.1f}px")
        print(f"  X model weights: {self.model_x.coef_}")
        print(f"  Y model weights: {self.model_y.coef_}")

    def predict(self, features: np.ndarray) -> tuple[float, float]:
        """Map a 4-feature gaze vector to screen coordinates."""
        inp = features.reshape(1, -1)
        sx = float(self.model_x.predict(inp)[0])
        sy = float(self.model_y.predict(inp)[0])
        return (sx, sy)

    def to_dict(self) -> dict:
        return {
            "coef_x": self.model_x.coef_.tolist(),
            "intercept_x": float(self.model_x.intercept_),
            "coef_y": self.model_y.coef_.tolist(),
            "intercept_y": float(self.model_y.intercept_),
            "n_features": 2,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CalibrationMapping":
        m = cls()
        m.model_x = LinearRegression()
        m.model_x.coef_ = np.array(d["coef_x"])
        m.model_x.intercept_ = d["intercept_x"]
        m.model_y = LinearRegression()
        m.model_y.coef_ = np.array(d["coef_y"])
        m.model_y.intercept_ = d["intercept_y"]
        return m


def load_mapping() -> "CalibrationMapping | None":
    """Load a previously saved calibration mapping."""
    data = load_calibration()
    if data and "n_features" in data:
        return CalibrationMapping.from_dict(data)
    return None


class CalibrationView(NSView):
    """Custom NSView that draws calibration dots and status text."""

    def initWithFrame_(self, frame):
        self = objc.super(CalibrationView, self).initWithFrame_(frame)
        if self:
            self._dot_x = 0.0
            self._dot_y = 0.0
            self._show_dot = False
            self._status_text = "Look at each dot and hold your gaze. Press ESC to cancel."
        return self

    def setDot_y_(self, x, y):
        self._dot_x = x
        self._dot_y = self.frame().size.height - y
        self._show_dot = True
        self.setNeedsDisplay_(True)

    def setStatusText_(self, text):
        self._status_text = text
        self.setNeedsDisplay_(True)

    def hideDot(self):
        self._show_dot = False
        self.setNeedsDisplay_(True)

    def drawRect_(self, rect):
        NSColor.blackColor().set()
        NSBezierPath.fillRect_(rect)

        if self._show_dot:
            r = 18
            oval_rect = NSMakeRect(self._dot_x - r, self._dot_y - r, r * 2, r * 2)
            NSColor.whiteColor().set()
            NSBezierPath.bezierPathWithOvalInRect_(oval_rect).fill()

            ri = 4
            inner_rect = NSMakeRect(self._dot_x - ri, self._dot_y - ri, ri * 2, ri * 2)
            NSColor.redColor().set()
            NSBezierPath.bezierPathWithOvalInRect_(inner_rect).fill()

        if self._status_text:
            attrs = {
                NSFontAttributeName: NSFont.systemFontOfSize_(18),
                NSForegroundColorAttributeName: NSColor.whiteColor(),
            }
            attr_str = NSAttributedString.alloc().initWithString_attributes_(
                self._status_text, attrs
            )
            text_size = attr_str.size()
            text_x = (rect.size.width - text_size.width) / 2
            text_y = 40
            attr_str.drawAtPoint_((text_x, text_y))


class CalibrationUI:
    """Fullscreen AppKit calibration with 9-point grid."""

    def __init__(self, tracker: EyeTracker, on_complete):
        self.tracker = tracker
        self.on_complete = on_complete

        screen = NSScreen.mainScreen()
        screen_frame = screen.frame()
        self.screen_w = int(screen_frame.size.width)
        self.screen_h = int(screen_frame.size.height)

        self.window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            screen_frame,
            NSWindowStyleMaskBorderless,
            NSBackingStoreBuffered,
            False,
        )
        self.window.setLevel_(NSFloatingWindowLevel)
        self.window.setOpaque_(True)
        self.window.setBackgroundColor_(NSColor.blackColor())

        self.cal_view = CalibrationView.alloc().initWithFrame_(screen_frame)
        self.window.setContentView_(self.cal_view)

        # 9 calibration points (3x3 grid with margin) in top-left coords
        margin_x = self.screen_w * 0.1
        margin_y = self.screen_h * 0.1
        self.cal_points = []
        for row in range(3):
            for col in range(3):
                x = margin_x + col * (self.screen_w - 2 * margin_x) / 2
                y = margin_y + row * (self.screen_h - 2 * margin_y) / 2
                self.cal_points.append((x, y))

        self.current_point_idx = 0
        self.feature_samples = []
        self.screen_samples = []
        self.point_buffer = []

        self._timer = None

    def run(self):
        self.window.makeKeyAndOrderFront_(None)
        self._schedule(0.5, self._show_next_point)

    def _schedule(self, delay, callback):
        def timer_fired_(timer):
            callback()
        self._timer = NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
            delay, False, timer_fired_
        )

    def _show_next_point(self):
        if self.current_point_idx >= len(self.cal_points):
            self._finish()
            return

        x, y = self.cal_points[self.current_point_idx]
        self.cal_view.setDot_y_(x, y)
        self.cal_view.setStatusText_(
            f"Point {self.current_point_idx + 1} of {len(self.cal_points)} -- look at the dot"
        )

        self.point_buffer = []
        self._schedule(1.0, self._collect_sample)  # longer fixation time

    def _collect_sample(self):
        if len(self.point_buffer) >= SAMPLES_PER_POINT:
            avg_features = np.mean(self.point_buffer, axis=0)
            self.feature_samples.append(avg_features)
            screen_pt = self.cal_points[self.current_point_idx]
            self.screen_samples.append(screen_pt)
            feat_str = ", ".join(f"{f:.4f}" for f in avg_features)
            print(f"  Cal point {self.current_point_idx + 1}: "
                  f"features=[{feat_str}] "
                  f"-> screen=({screen_pt[0]:.0f}, {screen_pt[1]:.0f})")
            self.current_point_idx += 1
            self._schedule(0.3, self._show_next_point)
            return

        features = self.tracker.get_gaze_features()
        if features is not None:
            self.point_buffer.append(features)
        else:
            self._none_count = getattr(self, '_none_count', 0) + 1
            if self._none_count % 50 == 0:
                print(f"  WARNING: {self._none_count} frames with no gaze detected")

        self._schedule(SAMPLE_DELAY_S, self._collect_sample)

    def _finish(self):
        mapping = CalibrationMapping()
        mapping.fit(self.feature_samples, self.screen_samples)
        save_calibration(mapping.to_dict())
        self.window.orderOut_(None)
        self.window = None
        print("Calibration complete!")
        self.on_complete(mapping)

    def _cancel(self):
        self.window.orderOut_(None)
        self.window = None
        self.on_complete(None)
