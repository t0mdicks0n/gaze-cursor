"""
Eye Tracker — macOS menu bar app.
Controls cursor via webcam-based iris tracking.
"""

import signal
import sys
import threading
import time

import rumps
from AppKit import NSEvent, NSKeyDownMask, NSApplication

from calibration import CalibrationMapping, CalibrationUI, load_mapping
from config import load_config, save_config
from cursor import CursorController
from overlay import DwellOverlay
from tracker import EyeTracker


class EyeTrackApp(rumps.App):
    def __init__(self):
        super().__init__("EyeTrack", icon=None, title="👁")
        self.config = load_config()
        save_config(self.config)  # persist defaults on first run

        self.tracker = EyeTracker()
        self.mapping: CalibrationMapping | None = load_mapping()
        self.cursor_ctrl: CursorController | None = None
        self.overlay: DwellOverlay | None = None

        self._tracking = False
        self._thread: threading.Thread | None = None

        # Menu items
        self.toggle_item = rumps.MenuItem("Enable Tracking", callback=self._toggle_tracking)
        self.calibrate_item = rumps.MenuItem("Recalibrate", callback=self._recalibrate)
        self.status_item = rumps.MenuItem("Status: Idle", callback=None)
        self.status_item.set_callback(None)

        self.menu = [
            self.status_item,
            None,  # separator
            self.toggle_item,
            self.calibrate_item,
        ]

        # Register global hotkey: Cmd+Shift+E to toggle tracking
        self._register_global_hotkey()

        print("EyeTrack is running in the menu bar (look for 👁 at the top of your screen).")
        print("Click the 👁 icon to Recalibrate, then Enable Tracking.")
        print("Press Cmd+Shift+E at any time to toggle tracking on/off.")
        print("Press Ctrl+C in this terminal to quit.")

        # Handle Ctrl+C gracefully
        signal.signal(signal.SIGINT, self._signal_handler)

    def _signal_handler(self, sig, frame):
        print("\nShutting down...")
        if self._tracking:
            self._stop_tracking()
        rumps.quit_application()

    def _register_global_hotkey(self):
        """Register Cmd+Shift+E as a global hotkey to toggle tracking."""
        # NSEvent global monitor — works even when app is not focused
        def handler(event):
            # Check for Cmd+Shift+E (key code 14 = 'e')
            flags = event.modifierFlags()
            cmd = flags & (1 << 20)    # NSEventModifierFlagCommand
            shift = flags & (1 << 17)  # NSEventModifierFlagShift
            if cmd and shift and event.keyCode() == 14:
                self._toggle_tracking()
        NSEvent.addGlobalMonitorForEventsMatchingMask_handler_(NSKeyDownMask, handler)
        # Also monitor when app is focused
        NSEvent.addLocalMonitorForEventsMatchingMask_handler_(NSKeyDownMask,
            lambda event: (handler(event), event)[1])

    def _toggle_tracking(self, sender=None):
        if self._tracking:
            self._stop_tracking()
            print("Tracking DISABLED (Cmd+Shift+E to re-enable)")
        else:
            self._start_tracking()

    def _start_tracking(self):
        if self.mapping is None:
            rumps.alert(
                title="Calibration Required",
                message="Please calibrate first by clicking 'Recalibrate'.",
            )
            return

        if not self.tracker.start():
            rumps.alert(
                title="Camera Error",
                message="Could not open webcam. Check camera permissions.",
            )
            return

        self.cursor_ctrl = CursorController(self.config)
        self._tracking = True
        self.toggle_item.title = "Disable Tracking"
        self.status_item.title = "Status: Tracking"
        print("Tracking ENABLED (Cmd+Shift+E to disable)")

        self._thread = threading.Thread(target=self._tracking_loop, daemon=True)
        self._thread.start()

        self._start_overlay()

    def _stop_tracking(self):
        self._tracking = False
        self.tracker.stop()
        self.toggle_item.title = "Enable Tracking"
        self.status_item.title = "Status: Idle"
        if self.overlay:
            self.overlay.destroy()
            self.overlay = None

    def _start_overlay(self):
        """Initialize overlay state for the rumps timer to use."""
        self._overlay_x = 0
        self._overlay_y = 0
        self._overlay_progress = 0.0

    @rumps.timer(0.03)  # ~33fps overlay update
    def _update_overlay(self, _):
        if not self._tracking:
            return
        progress = self._overlay_progress
        if progress > 0.05:
            if self.overlay is None:
                try:
                    self.overlay = DwellOverlay()
                except Exception:
                    return
            try:
                self.overlay.update(self._overlay_x, self._overlay_y, progress)
            except Exception:
                pass
        elif self.overlay:
            try:
                self.overlay.hide()
            except Exception:
                pass

    def _tracking_loop(self):
        """Background thread: read gaze features, map to screen, move cursor."""
        while self._tracking:
            features = self.tracker.get_gaze_features()
            if features is None:
                time.sleep(0.01)
                continue

            screen_x, screen_y = self.mapping.predict(features)
            fx, fy, dwell = self.cursor_ctrl.update(screen_x, screen_y)

            # Update overlay state (read by main thread timer)
            self._overlay_x = fx
            self._overlay_y = fy
            self._overlay_progress = dwell

            if dwell >= 1.0:
                self.cursor_ctrl.click(fx, fy)
                self._overlay_progress = 0.0

            # Small sleep to cap at ~60 fps and reduce CPU
            time.sleep(0.016)

    def _recalibrate(self, sender=None):
        was_tracking = self._tracking
        if was_tracking:
            self._stop_tracking()

        # Start tracker for calibration
        if not self.tracker.start():
            rumps.alert(title="Camera Error", message="Could not open webcam.")
            return

        self.status_item.title = "Status: Calibrating..."

        def on_cal_complete(mapping):
            self.tracker.stop()
            if mapping is not None:
                self.mapping = mapping
                self.status_item.title = "Status: Calibrated"
                rumps.notification(
                    title="EyeTrack",
                    subtitle="Calibration Complete",
                    message="You can now enable tracking.",
                )
            else:
                self.status_item.title = "Status: Idle"

        # Run calibration UI on main thread (AppKit-based, uses timers)
        cal = CalibrationUI(self.tracker, on_cal_complete)
        cal.run()


def check_accessibility():
    """Check if accessibility permissions are granted (needed for pyautogui)."""
    try:
        import pyautogui
        pyautogui.position()
        return True
    except Exception:
        return False


def main():
    if not check_accessibility():
        print(
            "WARNING: Accessibility access may not be granted.\n"
            "Go to System Settings > Privacy & Security > Accessibility\n"
            "and add your terminal / Python to the list."
        )

    app = EyeTrackApp()
    app.run()


if __name__ == "__main__":
    main()
