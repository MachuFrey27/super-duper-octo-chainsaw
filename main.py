"""
Speed Detection Camera — main entry point.

Architecture:
  - Capture thread: reads RTSP stream, fills ring buffer
  - Detection loop (main thread): YOLO → ByteTrack → speed estimation
  - Evidence thread (spawned per event): saves clip + images + DB record

Usage:
    python main.py [--config config.yaml]
"""

import argparse
import logging
import os
import threading
import time
from datetime import datetime, timezone

import cv2
import yaml

from capture.stream import RTSPStream
from detection.speed import SpeedEstimator, classify_tier, infer_direction
from detection.tracker import VehicleTracker
from detection.vehicle import VehicleDetector
from recognition.face import FaceDetector
from recognition.plate import PlateReader
from storage.database import InfractionStore
from storage.files import EvidenceSaver

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# Track IDs for which an infraction is already being processed
_active_infraction_ids: set[int] = set()
_active_lock = threading.Lock()


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def handle_infraction(
    track_id: int,
    speed_mph: float,
    tier: str,
    best_frame: tuple[float, cv2.typing.MatLike],
    bbox: tuple[int, int, int, int],
    vehicle_class: str,
    direction: str,
    stream: RTSPStream,
    plate_reader: PlateReader,
    face_detector: FaceDetector,
    saver: EvidenceSaver,
    store: InfractionStore,
    cfg: dict,
) -> None:
    """Run in a background thread — collect evidence then save to DB."""
    ts = datetime.now(timezone.utc)
    _, frame = best_frame

    log.info(
        "INFRACTION [%s] track=%d  %.1f MPH  %s  %s",
        tier.upper(), track_id, speed_mph, vehicle_class, direction,
    )

    if tier == "extreme":
        log.warning("*** EXTREME SPEEDER — %.1f MPH over the limit! ***", speed_mph - cfg["speed"]["limit_mph"])

    # --- License plate ---
    plate_text, plate_conf, plate_crop = plate_reader.read(frame, bbox)

    # --- Face ---
    face_crop = face_detector.detect(frame, bbox, direction)

    # --- Post-event clip ---
    pre_frames = stream.pre_event_buffer.snapshot()
    post_frames = stream.record_post_event(cfg["buffer"]["post_event_seconds"])

    # --- Save files ---
    video_path = saver.save_clip(pre_frames, post_frames, ts, speed_mph, plate_text)
    vehicle_img = saver.save_vehicle_image(frame, bbox, ts, speed_mph, plate_text)
    plate_img = saver.save_plate_image(plate_crop, ts, speed_mph, plate_text) if plate_crop is not None else ""
    face_img = saver.save_face_image(face_crop, ts, speed_mph, plate_text) if face_crop is not None else ""

    # --- Persist to DB ---
    infraction_id = store.save(
        timestamp=ts,
        speed_mph=speed_mph,
        speed_limit=cfg["speed"]["limit_mph"],
        tier=tier,
        vehicle_class=vehicle_class,
        direction=direction,
        plate_text=plate_text,
        plate_confidence=plate_conf,
        video_path=video_path,
        plate_img_path=plate_img,
        vehicle_img_path=vehicle_img,
        face_img_path=face_img,
    )

    log.info(
        "Infraction #%d saved — plate=%s  clip=%s",
        infraction_id, plate_text or "N/A", os.path.basename(video_path),
    )

    with _active_lock:
        _active_infraction_ids.discard(track_id)


def run(cfg: dict) -> None:
    calib_path = cfg["paths"]["calibration"]
    if not os.path.exists(calib_path):
        log.error(
            "Calibration file not found: %s\n"
            "Run:  python -m calibration.calibrate --config config.yaml",
            calib_path,
        )
        return

    stream = RTSPStream(
        rtsp_url=cfg["camera"]["rtsp_url"],
        fps=cfg["camera"]["fps"],
        pre_event_seconds=cfg["buffer"]["pre_event_seconds"],
    )
    detector = VehicleDetector()
    tracker = VehicleTracker()
    speed_estimator = SpeedEstimator(
        calibration_path=calib_path,
        fps=cfg["camera"]["fps"],
        smoothing_window=cfg["speed"]["smoothing_window"],
        min_track_frames=cfg["speed"]["min_track_frames"],
    )
    plate_reader = PlateReader(
        confidence_threshold=cfg["recognition"]["plate_confidence_threshold"]
    )
    face_detector = FaceDetector(
        confidence_threshold=cfg["recognition"]["face_confidence_threshold"]
    )
    saver = EvidenceSaver(
        clips_dir=cfg["paths"]["clips_dir"],
        fps=cfg["camera"]["fps"],
    )
    store = InfractionStore(db_path=cfg["paths"]["database"])

    log.info("Starting camera stream: %s", cfg["camera"]["rtsp_url"])
    stream.start()

    # Per-track: best frame seen while speeding (highest bbox area = closest)
    best_frames: dict[int, tuple[float, cv2.typing.MatLike, tuple, str, str]] = {}
    # Per-track: world positions for direction inference
    world_positions: dict[int, list[tuple[float, float]]] = {}

    try:
        while True:
            result = stream.latest
            if result is None:
                time.sleep(0.05)
                continue

            ts, frame = result
            detections = detector.detect(frame)
            tracks = tracker.update(detections, ts)

            active_ids = {t.track_id for t in tracks}
            speed_estimator.purge(active_ids)

            for track in tracks:
                tid = track.track_id
                speed_mph = speed_estimator.update(tid, track.ground_point, ts)

                if speed_mph is None:
                    continue

                # Track world position for direction inference
                wx, wy = speed_estimator._pixel_to_world(track.ground_point)
                if tid not in world_positions:
                    world_positions[tid] = []
                world_positions[tid].append((wx, wy))

                tier = classify_tier(speed_mph, cfg["speed"]["limit_mph"])
                if tier is None:
                    continue

                # Keep the frame where the vehicle is largest (closest, best detail)
                bbox_area = track.width * track.height
                prev = best_frames.get(tid)
                if prev is None or bbox_area > prev[0]:
                    direction = infer_direction(world_positions.get(tid, []))
                    best_frames[tid] = (bbox_area, frame, track.bbox, track.class_name, direction)

                # Trigger evidence collection (once per track)
                with _active_lock:
                    if tid not in _active_infraction_ids:
                        _active_infraction_ids.add(tid)
                        _, best_f, bbox, vclass, direction = best_frames[tid]
                        t = threading.Thread(
                            target=handle_infraction,
                            args=(
                                tid, speed_mph, tier,
                                (ts, best_f), bbox, vclass, direction,
                                stream, plate_reader, face_detector,
                                saver, store, cfg,
                            ),
                            daemon=True,
                        )
                        t.start()

            # Clean up world_positions for gone tracks
            for gone_id in list(world_positions.keys()):
                if gone_id not in active_ids:
                    del world_positions[gone_id]
            for gone_id in list(best_frames.keys()):
                if gone_id not in active_ids:
                    del best_frames[gone_id]

    except KeyboardInterrupt:
        log.info("Shutting down.")
    finally:
        stream.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Speed detection camera")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run(cfg)


if __name__ == "__main__":
    main()
