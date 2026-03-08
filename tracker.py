"""Webcam capture and MediaPipe iris landmark extraction."""

import os

import cv2
import mediapipe as mp
import numpy as np

# Iris landmark indices
LEFT_IRIS_CENTER = 468
RIGHT_IRIS_CENTER = 473

# Eye corner landmarks
LEFT_EYE_INNER = 133
LEFT_EYE_OUTER = 33
RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263

# Upper/lower eyelid for vertical ratio
# Using the more stable landmarks further from the lid edge
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374

MODEL_PATH = os.path.join(os.path.dirname(__file__), "face_landmarker.task")


class EyeTracker:
    def __init__(self):
        self.cap = None
        self.landmarker = None
        self._running = False
        self._frame_count = 0

    @staticmethod
    def find_builtin_camera() -> int | None:
        """Try camera indices 0-4 and pick the first working one."""
        for idx in range(5):
            cap = cv2.VideoCapture(idx)
            if not cap.isOpened():
                cap.release()
                continue
            ret, frame = cap.read()
            cap.release()
            if ret and frame is not None:
                print(f"  Found working camera at index {idx}")
                return idx
        return None

    def start(self) -> bool:
        """Open the webcam and initialize the face landmarker. Returns True on success."""
        print("Searching for built-in camera...")
        cam_idx = self.find_builtin_camera()
        if cam_idx is None:
            print("ERROR: No working camera found.")
            return False

        self.cap = cv2.VideoCapture(cam_idx)
        if not self.cap.isOpened():
            return False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        print(f"  Using camera index {cam_idx}")

        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=VisionRunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self.landmarker = FaceLandmarker.create_from_options(options)
        self._running = True
        self._frame_count = 0
        return True

    def stop(self):
        self._running = False
        if self.landmarker:
            self.landmarker.close()
            self.landmarker = None
        if self.cap and self.cap.isOpened():
            self.cap.release()
            self.cap = None

    def get_gaze_features(self) -> np.ndarray | None:
        """
        Capture a frame and return iris-only gaze features.

        Returns numpy array of 2 features:
          [iris_ratio_x, iris_ratio_y]

        Both are computed relative to eye corners, giving a
        head-position-independent signal in roughly [0, 1].
        """
        if not self.cap or not self.cap.isOpened() or not self.landmarker:
            return None

        ret, frame = self.cap.read()
        if not ret:
            return None

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect(mp_image)

        if not result.face_landmarks:
            self._frame_count += 1
            if self._frame_count % 60 == 0:
                print("  DEBUG: no face detected")
            return None

        landmarks = result.face_landmarks[0]

        if len(landmarks) <= RIGHT_IRIS_CENTER:
            self._frame_count += 1
            if self._frame_count % 60 == 0:
                print(f"  DEBUG: only {len(landmarks)} landmarks (need {RIGHT_IRIS_CENTER + 1})")
            return None

        # Left eye
        l_iris = landmarks[LEFT_IRIS_CENTER]
        l_inner = landmarks[LEFT_EYE_INNER]
        l_outer = landmarks[LEFT_EYE_OUTER]
        l_top = landmarks[LEFT_EYE_TOP]
        l_bottom = landmarks[LEFT_EYE_BOTTOM]

        # Right eye
        r_iris = landmarks[RIGHT_IRIS_CENTER]
        r_inner = landmarks[RIGHT_EYE_INNER]
        r_outer = landmarks[RIGHT_EYE_OUTER]
        r_top = landmarks[RIGHT_EYE_TOP]
        r_bottom = landmarks[RIGHT_EYE_BOTTOM]

        # --- Horizontal: iris position between inner and outer corner ---
        l_eye_width = l_outer.x - l_inner.x
        r_eye_width = r_inner.x - r_outer.x

        if abs(l_eye_width) < 1e-6 or abs(r_eye_width) < 1e-6:
            self._frame_count += 1
            if self._frame_count % 60 == 0:
                print(f"  DEBUG: eye width too small: l={l_eye_width:.6f} r={r_eye_width:.6f}")
            return None

        l_ratio_x = (l_iris.x - l_inner.x) / l_eye_width
        r_ratio_x = (r_iris.x - r_outer.x) / r_eye_width
        iris_ratio_x = (l_ratio_x + r_ratio_x) / 2.0

        # --- Vertical: iris Y relative to eye midpoint ---
        # Use iris Y relative to the midpoint between top and bottom eyelid
        # Normalize by the eye corner horizontal span (more stable than eye height)
        l_eye_mid_y = (l_top.y + l_bottom.y) / 2.0
        r_eye_mid_y = (r_top.y + r_bottom.y) / 2.0

        # How far iris is from eye center, normalized by eye width
        # (eye width is more stable than eye height which changes with blinking)
        l_ratio_y = (l_iris.y - l_eye_mid_y) / l_eye_width
        r_ratio_y = (r_iris.y - r_eye_mid_y) / r_eye_width

        iris_ratio_y = (l_ratio_y + r_ratio_y) / 2.0

        features = np.array([iris_ratio_x, iris_ratio_y])

        self._frame_count += 1
        if self._frame_count % 60 == 0:
            print(f"  iris: x={iris_ratio_x:.4f} y={iris_ratio_y:.4f}")

        return features

    @property
    def running(self):
        return self._running
