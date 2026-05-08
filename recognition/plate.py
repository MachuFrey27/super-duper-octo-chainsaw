"""
License plate detection and OCR.

Strategy:
  1. Crop the lower half of the vehicle bounding box (plates are low on the car).
  2. Upscale the crop for better OCR accuracy.
  3. Run EasyOCR — filter results to strings that look like CA plates (or any
     standard US plate format).
  4. Return the best-confidence reading.

No dedicated plate detector is used to keep dependencies light; EasyOCR
performs acceptably on 4K frames at typical road distances.
"""

import re

import cv2
import numpy as np

_PLATE_PATTERN = re.compile(r"^[0-9A-Z]{2,8}$")
_UPSCALE_FACTOR = 2


class PlateReader:
    def __init__(self, confidence_threshold: float = 0.5):
        import easyocr  # lazy import — loads GPU model on first use

        self._reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        self._conf_thresh = confidence_threshold

    def read(
        self,
        frame: np.ndarray,
        vehicle_bbox: tuple[int, int, int, int],
    ) -> tuple[str, float, np.ndarray | None]:
        """
        Returns (plate_text, confidence, plate_crop).
        plate_text is "" and confidence 0.0 if nothing found.
        """
        plate_roi = self._extract_plate_region(frame, vehicle_bbox)
        if plate_roi is None or plate_roi.size == 0:
            return "", 0.0, None

        upscaled = cv2.resize(
            plate_roi,
            None,
            fx=_UPSCALE_FACTOR,
            fy=_UPSCALE_FACTOR,
            interpolation=cv2.INTER_CUBIC,
        )
        gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        results = self._reader.readtext(thresh, detail=1)

        best_text = ""
        best_conf = 0.0
        for _, text, conf in results:
            cleaned = re.sub(r"[^A-Z0-9]", "", text.upper())
            if conf > self._conf_thresh and _PLATE_PATTERN.match(cleaned):
                if conf > best_conf:
                    best_text = cleaned
                    best_conf = conf

        return best_text, best_conf, plate_roi

    def _extract_plate_region(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int],
    ) -> np.ndarray | None:
        x1, y1, x2, y2 = bbox
        h = y2 - y1
        # Plates occupy roughly the bottom 25% of the vehicle bounding box
        plate_y1 = max(0, y2 - int(h * 0.28))
        plate_y2 = min(frame.shape[0], y2 + int(h * 0.05))
        plate_x1 = max(0, x1 + int((x2 - x1) * 0.1))
        plate_x2 = min(frame.shape[1], x2 - int((x2 - x1) * 0.1))
        crop = frame[plate_y1:plate_y2, plate_x1:plate_x2]
        return crop if crop.size > 0 else None
