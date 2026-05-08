"""
Multi-object tracking via ByteTrack (supervision wrapper).

Converts raw per-frame detections into stable track IDs across frames,
enabling per-vehicle speed history.
"""

from dataclasses import dataclass, field

import numpy as np
import supervision as sv

from detection.vehicle import Detection


@dataclass
class Track:
    track_id: int
    class_name: str
    bbox: tuple[int, int, int, int]
    ground_point: tuple[float, float]
    confidence: float
    # history of (timestamp, ground_pixel) pairs
    history: list[tuple[float, tuple[float, float]]] = field(default_factory=list)


class VehicleTracker:
    def __init__(self):
        self._tracker = sv.ByteTrack()

    def update(
        self,
        detections: list[Detection],
        timestamp: float,
    ) -> list[Track]:
        if not detections:
            return []

        sv_dets = sv.Detections(
            xyxy=np.array([d.bbox for d in detections], dtype=np.float32),
            confidence=np.array([d.confidence for d in detections], dtype=np.float32),
            class_id=np.array([d.class_id for d in detections], dtype=int),
        )

        tracked = self._tracker.update_with_detections(sv_dets)

        tracks: list[Track] = []
        for i in range(len(tracked)):
            x1, y1, x2, y2 = map(int, tracked.xyxy[i])
            cls_id = int(tracked.class_id[i])
            tid = int(tracked.tracker_id[i])
            gp = ((x1 + x2) / 2.0, float(y2))

            track = Track(
                track_id=tid,
                class_name=_coco_name(cls_id),
                bbox=(x1, y1, x2, y2),
                ground_point=gp,
                confidence=float(tracked.confidence[i]),
            )
            track.history.append((timestamp, gp))
            tracks.append(track)

        return tracks


def _coco_name(cls_id: int) -> str:
    return {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}.get(cls_id, "vehicle")
