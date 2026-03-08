"""Load and save JSON configuration."""

import json
import os

CONFIG_DIR = os.path.expanduser("~/.eyetrack")
CONFIG_PATH = os.path.join(CONFIG_DIR, "config.json")
CALIBRATION_PATH = os.path.join(CONFIG_DIR, "calibration.json")

DEFAULTS = {
    "dwell_time_ms": 1000,
    "smoothing_alpha": 0.4,
    "dwell_radius_px": 40,
    "cursor_speed_multiplier": 1.0,
}


def _ensure_dir():
    os.makedirs(CONFIG_DIR, exist_ok=True)


def load_config() -> dict:
    _ensure_dir()
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            cfg = json.load(f)
        # Merge with defaults for any missing keys
        for k, v in DEFAULTS.items():
            cfg.setdefault(k, v)
        return cfg
    return dict(DEFAULTS)


def save_config(cfg: dict):
    _ensure_dir()
    with open(CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)


def load_calibration() -> dict | None:
    if os.path.exists(CALIBRATION_PATH):
        with open(CALIBRATION_PATH, "r") as f:
            return json.load(f)
    return None


def save_calibration(data: dict):
    _ensure_dir()
    with open(CALIBRATION_PATH, "w") as f:
        json.dump(data, f, indent=2)
