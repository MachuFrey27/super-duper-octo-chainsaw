"""YOLOv8 vehicle detection."""

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO

# COCO class IDs that are road vehicles
_VEHICLE_CLASS_IDS = {2, 3, 5, 7}  # car, motorcycle, bus, truck
_CLASS_NAMES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str

    @property
    def ground_point(self) -> tuple[float, float]:
        """Bottom-center pixel — approximates the ground contact point."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, float(y2))

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]


class VehicleDetector:
    def __init__(self, model_name: str = "yolov8n.pt", confidence: float = 0.4):
        self._model = YOLO(model_name)
        self._conf = confidence

    def detect(self, frame: np.ndarray) -> list[Detection]:
        results = self._model(frame, verbose=False, conf=self._conf)[0]
        detections: list[Detection] = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in _VEHICLE_CLASS_IDS:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=float(box.conf[0]),
                    class_id=cls_id,
                    class_name=_CLASS_NAMES[cls_id],
                )
            )

        return detections
