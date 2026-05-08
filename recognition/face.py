"""
Driver face detection.

Uses OpenCV's DNN face detector (res10_300x300_ssd) — more accurate than
Haar cascades, runs in real-time on CPU.

The search region is the upper-left or upper-right quadrant of the vehicle
bounding box (driver side depends on direction of travel).
"""

import os
import urllib.request

import cv2
import numpy as np

_MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
_PROTO = os.path.join(_MODEL_DIR, "deploy.prototxt")
_WEIGHTS = os.path.join(_MODEL_DIR, "res10_300x300_ssd_iter_140000.caffemodel")

_PROTO_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/"
    "samples/dnn/face_detector/deploy.prototxt"
)
_WEIGHTS_URL = (
    "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/"
    "res10_300x300_ssd_iter_140000.caffemodel"
)


class FaceDetector:
    def __init__(self, confidence_threshold: float = 0.7):
        self._conf_thresh = confidence_threshold
        self._net = self._load_net()

    def detect(
        self,
        frame: np.ndarray,
        vehicle_bbox: tuple[int, int, int, int],
        direction: str = "unknown",
    ) -> np.ndarray | None:
        """
        Return the best face crop from the driver window area, or None.
        """
        roi, roi_offset = self._driver_window_roi(frame, vehicle_bbox, direction)
        if roi is None or roi.size == 0:
            return None

        blob = cv2.dnn.blobFromImage(
            cv2.resize(roi, (300, 300)), 1.0, (300, 300), (104, 177, 123)
        )
        self._net.setInput(blob)
        detections = self._net.forward()

        best_crop = None
        best_conf = 0.0
        h, w = roi.shape[:2]

        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf < self._conf_thresh:
                continue
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)
            x1, y1, x2, y2 = _clamp(x1, y1, x2, y2, w, h)
            crop = roi[y1:y2, x1:x2]
            if conf > best_conf and crop.size > 0:
                best_conf = conf
                best_crop = crop

        return best_crop

    def _driver_window_roi(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int],
        direction: str,
    ) -> tuple[np.ndarray | None, tuple[int, int]]:
        x1, y1, x2, y2 = bbox
        bw = x2 - x1
        bh = y2 - y1

        # Upper half of bounding box = window area
        win_y1 = y1
        win_y2 = y1 + int(bh * 0.55)

        # For westbound vehicles (coming from right), driver is on the left side of frame
        # For eastbound (coming from left), driver is on the right side of frame
        if direction == "westbound":
            win_x1, win_x2 = x1, x1 + int(bw * 0.55)
        else:
            win_x1, win_x2 = x2 - int(bw * 0.55), x2

        win_x1 = max(0, win_x1)
        win_y1 = max(0, win_y1)
        win_x2 = min(frame.shape[1], win_x2)
        win_y2 = min(frame.shape[0], win_y2)

        roi = frame[win_y1:win_y2, win_x1:win_x2]
        return (roi if roi.size > 0 else None), (win_x1, win_y1)

    def _load_net(self) -> cv2.dnn.Net:
        os.makedirs(_MODEL_DIR, exist_ok=True)
        if not os.path.exists(_PROTO):
            print("Downloading face detector prototxt...")
            urllib.request.urlretrieve(_PROTO_URL, _PROTO)
        if not os.path.exists(_WEIGHTS):
            print("Downloading face detector weights (~10 MB)...")
            urllib.request.urlretrieve(_WEIGHTS_URL, _WEIGHTS)
        return cv2.dnn.readNetFromCaffe(_PROTO, _WEIGHTS)


def _clamp(x1, y1, x2, y2, w, h):
    return max(0, x1), max(0, y1), min(w, x2), min(h, y2)
