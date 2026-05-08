"""
Homography-based vehicle speed estimation.

Workflow:
  1. Load the homography matrix H produced by calibration/calibrate.py.
  2. For each tracked vehicle, maintain a deque of world-space positions over time.
  3. Compute speed as a rolling median of per-frame displacements converted to MPH.
  4. A speed reading is only trusted after min_track_frames of history.
"""

import json
from collections import defaultdict, deque

import numpy as np
from scipy.stats import trim_mean

_FT_PER_SECOND_TO_MPH = 1.0 / 1.46667  # 1 ft/s = 0.6818 MPH


class SpeedEstimator:
    def __init__(
        self,
        calibration_path: str,
        fps: int,
        smoothing_window: int = 10,
        min_track_frames: int = 8,
    ):
        self._H = _load_homography(calibration_path)
        self._fps = fps
        self._window = smoothing_window
        self._min_frames = min_track_frames

        # track_id → deque of (timestamp, world_x, world_y)
        self._histories: dict[int, deque[tuple[float, float, float]]] = defaultdict(
            lambda: deque(maxlen=smoothing_window + 5)
        )

    def update(
        self,
        track_id: int,
        ground_pixel: tuple[float, float],
        timestamp: float,
    ) -> float | None:
        """
        Feed one observation. Returns smoothed speed in MPH, or None if
        not yet enough data.
        """
        wx, wy = self._pixel_to_world(ground_pixel)
        hist = self._histories[track_id]
        hist.append((timestamp, wx, wy))

        if len(hist) < max(2, self._min_frames):
            return None

        speeds_fps = []
        entries = list(hist)
        for i in range(1, len(entries)):
            t0, x0, y0 = entries[i - 1]
            t1, x1, y1 = entries[i]
            dt = t1 - t0
            if dt <= 0:
                continue
            dist_ft = np.hypot(x1 - x0, y1 - y0)
            speeds_fps.append(dist_ft / dt)

        if not speeds_fps:
            return None

        # Trimmed mean removes outlier frames (e.g., detection jitter)
        speed_fps = trim_mean(speeds_fps, proportiontocut=0.1)
        return speed_fps * (1.0 / _FT_PER_SECOND_TO_MPH)

    def purge(self, active_track_ids: set[int]) -> None:
        """Remove history for tracks that are no longer active."""
        stale = [tid for tid in self._histories if tid not in active_track_ids]
        for tid in stale:
            del self._histories[tid]

    def _pixel_to_world(self, pixel: tuple[float, float]) -> tuple[float, float]:
        px, py = pixel
        pt = np.array([px, py, 1.0], dtype=np.float64)
        w = self._H @ pt
        return w[0] / w[2], w[1] / w[2]

    def track_frame_count(self, track_id: int) -> int:
        return len(self._histories[track_id])


def _load_homography(path: str) -> np.ndarray:
    with open(path) as f:
        data = json.load(f)
    return np.array(data["homography"], dtype=np.float64)


def classify_tier(speed_mph: float, speed_limit: int = 25) -> str | None:
    """Return tier string, or None if not speeding."""
    over = speed_mph - speed_limit
    if over >= 40:
        return "extreme"
    if over >= 20:
        return "tier3"
    if over >= 15:
        return "tier2"
    if over >= 10:
        return "tier1"
    return None


def infer_direction(world_positions: list[tuple[float, float]]) -> str:
    """Guess travel direction from world-coordinate trajectory."""
    if len(world_positions) < 2:
        return "unknown"
    dx = world_positions[-1][0] - world_positions[0][0]
    return "eastbound" if dx > 0 else "westbound"
