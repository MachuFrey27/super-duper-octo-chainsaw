"""Save video clips and still images for each speeding infraction."""

import os
from datetime import datetime

import cv2
import numpy as np


def _dated_dir(base_dir: str, ts: datetime) -> str:
    day_dir = os.path.join(base_dir, ts.strftime("%Y-%m-%d"))
    os.makedirs(day_dir, exist_ok=True)
    return day_dir


def _stem(ts: datetime, speed_mph: float, plate_text: str) -> str:
    plate = plate_text.replace(" ", "").upper() if plate_text else "UNKNOWN"
    return f"{ts.strftime('%H%M%S')}_{int(speed_mph)}mph_{plate}"


class EvidenceSaver:
    def __init__(self, clips_dir: str, fps: int):
        self._clips_dir = clips_dir
        self._fps = fps
        os.makedirs(clips_dir, exist_ok=True)

    def save_clip(
        self,
        pre_frames: list[tuple[float, np.ndarray]],
        post_frames: list[tuple[float, np.ndarray]],
        ts: datetime,
        speed_mph: float,
        plate_text: str = "",
    ) -> str:
        """Write pre+post frames to an .mp4 file; return the saved path."""
        all_frames = pre_frames + post_frames
        if not all_frames:
            return ""

        day_dir = _dated_dir(self._clips_dir, ts)
        stem = _stem(ts, speed_mph, plate_text)
        path = os.path.join(day_dir, f"{stem}.mp4")

        _, sample = all_frames[0]
        h, w = sample.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(path, fourcc, self._fps, (w, h))

        for _, frame in all_frames:
            writer.write(frame)
        writer.release()
        return path

    def save_vehicle_image(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int],
        ts: datetime,
        speed_mph: float,
        plate_text: str = "",
    ) -> str:
        x1, y1, x2, y2 = bbox
        crop = frame[y1:y2, x1:x2]
        return self._save_image(crop, "vehicle", ts, speed_mph, plate_text)

    def save_plate_image(
        self,
        plate_crop: np.ndarray,
        ts: datetime,
        speed_mph: float,
        plate_text: str = "",
    ) -> str:
        return self._save_image(plate_crop, "plate", ts, speed_mph, plate_text)

    def save_face_image(
        self,
        face_crop: np.ndarray,
        ts: datetime,
        speed_mph: float,
        plate_text: str = "",
    ) -> str:
        return self._save_image(face_crop, "face", ts, speed_mph, plate_text)

    def _save_image(
        self,
        crop: np.ndarray,
        label: str,
        ts: datetime,
        speed_mph: float,
        plate_text: str,
    ) -> str:
        if crop is None or crop.size == 0:
            return ""
        day_dir = _dated_dir(self._clips_dir, ts)
        stem = _stem(ts, speed_mph, plate_text)
        path = os.path.join(day_dir, f"{stem}_{label}.jpg")
        cv2.imwrite(path, crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return path
