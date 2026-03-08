# Gaze Cursor

Control your Mac's cursor with your eyes. No special hardware — just your built-in webcam.

Gaze Cursor turns your MacBook's FaceTime camera into an eye tracker. Calibrate in under 30 seconds, then browse hands-free: look where you want the cursor to go, hold your gaze to click. Built for the couch, the bed, or any time you'd rather not touch the trackpad.

## Quick Start

```bash
cd gaze-cursor
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python main.py
```

1. Look for the **eye icon** in your menu bar
2. Click **Recalibrate** — a fullscreen 9-dot grid appears
3. Look at each dot as it appears (the system auto-advances)
4. Click **Enable Tracking** — your cursor now follows your gaze
5. Hold your gaze on a target for 1 second to click

**Cmd+Shift+E** toggles tracking on/off at any time. **Ctrl+C** in the terminal quits.

### macOS Permissions

- **Camera**: macOS will prompt automatically on first run
- **Accessibility**: required for cursor control. Grant in System Settings > Privacy & Security > Accessibility (add your terminal app)

## How It Works

Gaze Cursor uses a three-stage pipeline: detect, extract, map.

### 1. Face and Iris Detection (MediaPipe)

Each webcam frame is passed through Google's [MediaPipe FaceLandmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker), a pre-trained neural network that runs locally on CPU. It outputs 478 facial landmarks per frame, including five points per iris (landmarks 468-477). We use the iris center points: **468** (left eye) and **473** (right eye).

This is the only deep learning component. The model was trained by Google on large-scale face datasets and ships as a 3.7MB TFLite file (`face_landmarker.task`).

### 2. Feature Extraction

Raw iris coordinates in the camera image move when you turn your head, lean closer, or shift in your seat — not just when your eyes move. To isolate actual gaze direction, we compute the **iris position relative to the eye corners**:

```
iris_ratio_x = (iris.x - inner_corner.x) / (outer_corner.x - inner_corner.x)
iris_ratio_y = (iris.y - eye_midpoint_y) / eye_width
```

This gives a value roughly in [0, 1] that represents where the iris sits within the eye opening, independent of head position or distance from the camera.

### 3. Calibration Mapping (Linear Regression)

During calibration, you look at 9 known screen positions arranged in a 3x3 grid. For each point, the system collects 25 iris ratio samples and averages them. This produces 9 (iris_ratio_x, iris_ratio_y) -> (screen_x, screen_y) pairs.

A simple `LinearRegression` (from scikit-learn) fits two models:
- `iris_ratio -> screen_x`
- `iris_ratio -> screen_y`

This is just solving **y = Ax + b** — two coefficients per axis. The calibration is saved to `~/.eyetrack/calibration.json` and persists between sessions.

### 4. Runtime Tracking

At ~60fps:
1. Capture webcam frame
2. Run MediaPipe to get iris landmarks
3. Compute iris ratios
4. Apply the linear regression to predict screen coordinates
5. Smooth the result with an exponential moving average: `smooth = alpha * raw + (1 - alpha) * prev`
6. Move cursor via `pyautogui.moveTo()`

### 5. Dwell Click

If the cursor stays within a 40px radius for 1 second, a left-click is triggered. A green ring overlay shows the countdown. The menu bar area is excluded to prevent accidental clicks on system UI.

## Configuration

Edit `~/.eyetrack/config.json`:

```json
{
  "dwell_time_ms": 1000,
  "smoothing_alpha": 0.4,
  "dwell_radius_px": 40,
  "cursor_speed_multiplier": 1.0
}
```

| Setting | What it does |
|---------|-------------|
| `smoothing_alpha` | 0.0 = very smooth but laggy, 1.0 = instant but jittery. Default 0.4. |
| `dwell_time_ms` | How long to hold gaze before clicking (ms). |
| `dwell_radius_px` | How much the cursor can wiggle and still count as "holding". |
| `cursor_speed_multiplier` | Scale factor for cursor movement range. |

## Limitations

### The fundamental problem: signal-to-noise ratio

When you look from one side of a 13" screen to the other, your iris moves roughly **0.5mm** within the eye socket. A 640x480 webcam at arm's length resolves your entire iris as approximately **15-20 pixels wide**. A full left-to-right gaze shift moves the iris center by about **3-5 pixels** in the camera image.

After normalizing to the iris-within-eye ratio, the horizontal signal spans about **0.10-0.15** of the [0, 1] range, and the vertical signal spans only **0.03-0.07**. We're mapping these tiny ranges to 1500+ screen pixels. Any noise — a slight head movement, a lighting change, a MediaPipe estimation wobble — gets amplified by 10,000x or more.

### Specific limitations

- **Vertical tracking is weak**: the vertical iris range is roughly half the horizontal range, making up/down gaze estimation significantly noisier
- **Accuracy**: expect ~80-150px error on a 13" display. Fine for clicking large buttons, not for selecting text
- **Lighting sensitivity**: works best in even, front-facing light. Strong side-lighting or backlighting degrades iris detection
- **Glasses**: reflections on lenses can confuse iris landmark detection
- **Lying down**: the unusual camera angle reduces MediaPipe's face detection confidence
- **Single monitor only**: no multi-display support
- **CPU usage**: MediaPipe face detection at 60fps uses 10-20% CPU on an M-series Mac

## How Professional Eye Trackers Work

Commercial eye trackers like [Tobii](https://www.tobii.com/) achieve **0.4 degree** accuracy (roughly 5-10px on a typical display) — an order of magnitude better than webcam-based approaches. Here's why.

### Infrared Illumination + Corneal Reflection

The key technology is **PCCR (Pupil Centre Corneal Reflection)**:

1. Near-infrared (NIR) LEDs illuminate the eye. IR is invisible to the user but clearly visible to the tracker's IR camera.
2. The IR light creates a small, bright reflection on the cornea called the **glint** (or Purkinje image).
3. The tracker detects both the **pupil center** (dark circle) and the **glint** (bright dot).
4. The vector from glint to pupil center changes with gaze direction but is **invariant to head movement** — solving the exact problem that makes webcam tracking hard.

This glint-pupil vector gives roughly **10x** the signal range of raw iris position, with far less noise because:
- IR illumination is controlled (no ambient lighting variation)
- The pupil is a high-contrast circle, easy to detect precisely
- The corneal reflection is a point source, localizable to sub-pixel accuracy

### Dedicated Hardware

Tobii trackers use:
- **IR cameras** with narrow-band filters that block visible light, seeing only the NIR illumination
- **High frame rates** (90-120Hz for consumer, 300-1200Hz for research)
- **Multiple IR LEDs** at known positions for geometric redundancy
- **Custom optics** optimized for the eye-to-tracker distance

### Calibration Model

Professional trackers use a **3D eye model**: they reconstruct the eyeball's position and orientation in space using the multiple glint positions and known LED geometry. This allows:
- Head movement compensation without re-calibration
- Gaze estimation even when the user moves 20-30cm
- Accuracy that holds across the entire screen

By contrast, our webcam approach uses a 2D mapping (iris ratio -> screen position) that becomes invalid if the user shifts position at all.

### The Cost Spectrum

| Approach | Accuracy | Hardware | Price |
|----------|----------|----------|-------|
| Webcam + MediaPipe (this project) | ~100-150px | Built-in webcam | Free |
| Tobii Eye Tracker 5 (consumer) | ~20-30px | USB sensor bar | ~$230 |
| Tobii Pro Spark (research) | ~10px | USB sensor bar | ~$3,500 |
| Tobii Pro Spectrum (research) | ~5px at 1200Hz | Standalone unit | ~$30,000+ |

The accuracy gap between free webcam tracking and a $230 Tobii is enormous — roughly 5-7x — and it comes almost entirely from the IR illumination + corneal reflection technique. No amount of software improvement on a standard webcam can close that gap, because the fundamental optical signal just isn't there.

## Project Structure

```
gaze-cursor/
  main.py              # Menu bar app, global hotkey, tracking loop
  tracker.py           # Webcam capture, MediaPipe iris extraction
  calibration.py       # 9-point calibration UI, linear regression mapping
  cursor.py            # Smoothing, cursor movement, dwell click
  overlay.py           # Dwell countdown ring (AppKit overlay)
  config.py            # JSON config load/save
  face_landmarker.task # MediaPipe model (3.7MB)
  requirements.txt     # Python dependencies
```

## Tech Stack

- **Python 3.12+**
- **MediaPipe** — face/iris landmark detection
- **OpenCV** — webcam capture
- **scikit-learn** — linear regression for calibration
- **pyautogui** — cursor control
- **rumps** — macOS menu bar app
- **pyobjc** — native AppKit UI (calibration screen, dwell overlay)
