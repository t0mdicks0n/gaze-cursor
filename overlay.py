"""Transparent overlay window showing a dwell-click countdown ring using AppKit."""

import math

import objc
from AppKit import (
    NSBezierPath,
    NSColor,
    NSMakeRect,
    NSScreen,
    NSView,
    NSWindow,
    NSWindowStyleMaskBorderless,
    NSBackingStoreBuffered,
    NSFloatingWindowLevel,
)


class RingView(NSView):
    """Custom NSView that draws an arc ring."""

    def initWithFrame_(self, frame):
        self = objc.super(RingView, self).initWithFrame_(frame)
        if self:
            self._progress = 0.0
        return self

    def setProgress_(self, progress):
        self._progress = progress
        self.setNeedsDisplay_(True)

    def drawRect_(self, rect):
        NSColor.clearColor().set()
        NSBezierPath.fillRect_(rect)

        if self._progress <= 0.01:
            return

        w = rect.size.width
        h = rect.size.height
        radius = min(w, h) / 2 - 4
        center_x = w / 2
        center_y = h / 2
        line_width = 4.0

        inset = line_width / 2
        arc_rect = NSMakeRect(
            center_x - radius + inset,
            center_y - radius + inset,
            (radius - inset) * 2,
            (radius - inset) * 2,
        )

        path = NSBezierPath.bezierPath()
        path.setLineWidth_(line_width)

        start_angle = 90.0
        end_angle = 90.0 - (360.0 * min(self._progress, 1.0))

        path.appendBezierPathWithArcWithCenter_radius_startAngle_endAngle_clockwise_(
            (center_x, center_y),
            radius - inset,
            start_angle,
            end_angle,
            True,
        )

        NSColor.colorWithCalibratedRed_green_blue_alpha_(0.0, 1.0, 0.53, 0.9).set()
        path.stroke()


class DwellOverlay:
    """A transparent AppKit window that shows a dwell-click countdown ring."""

    WINDOW_SIZE = 60

    def __init__(self):
        size = self.WINDOW_SIZE
        frame = NSMakeRect(0, 0, size, size)

        self.window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            frame,
            NSWindowStyleMaskBorderless,
            NSBackingStoreBuffered,
            False,
        )
        self.window.setOpaque_(False)
        self.window.setBackgroundColor_(NSColor.clearColor())
        self.window.setLevel_(NSFloatingWindowLevel)
        self.window.setIgnoresMouseEvents_(True)
        self.window.setHasShadow_(False)

        self.ring_view = RingView.alloc().initWithFrame_(frame)
        self.window.setContentView_(self.ring_view)

        self._visible = False

    def update(self, x: int, y: int, progress: float):
        """Update position and progress (0.0 to 1.0)."""
        if progress <= 0.01:
            self.hide()
            return

        # Convert from top-left screen coords to AppKit bottom-left coords
        screen = NSScreen.mainScreen()
        screen_h = int(screen.frame().size.height)
        half = self.WINDOW_SIZE // 2
        ns_x = x - half
        ns_y = screen_h - y - half

        self.window.setFrameOrigin_((ns_x, ns_y))
        self.ring_view.setProgress_(progress)

        if not self._visible:
            self.window.orderFront_(None)
            self._visible = True

    def hide(self):
        if self._visible:
            self.window.orderOut_(None)
            self._visible = False

    def destroy(self):
        self.hide()
        self.window = None
