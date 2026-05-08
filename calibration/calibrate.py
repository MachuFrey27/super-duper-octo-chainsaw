"""
Interactive calibration tool.

Usage:
    python -m calibration.calibrate --config config.yaml

The operator clicks on visible ground-plane landmarks in the live frame,
then enters their real-world coordinates (in feet from an arbitrary origin).
The resulting homography matrix is saved to data/calibration.json.

Minimum 4 points required; more improves accuracy.
Controls:
    Left-click  — add a calibration point
    z           — undo last point
    Enter       — finish and compute homography
    q           — quit without saving
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
import yaml


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def pick_points_interactive(frame: np.ndarray) -> list[tuple[int, int]]:
    """Display frame and let user click calibration points."""
    pixel_points: list[tuple[int, int]] = []
    clone = frame.copy()

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pixel_points.append((x, y))
            cv2.circle(clone, (x, y), 6, (0, 255, 0), -1)
            cv2.putText(
                clone,
                str(len(pixel_points)),
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Calibration", clone)

    cv2.namedWindow("Calibration")
    cv2.setMouseCallback("Calibration", on_mouse)

    print("\nClick on ground-plane landmarks visible in the frame.")
    print("Press Enter when done (min 4 points), 'z' to undo, 'q' to quit.\n")

    while True:
        cv2.imshow("Calibration", clone)
        key = cv2.waitKey(20) & 0xFF
        if key == 13:  # Enter
            if len(pixel_points) < 4:
                print(f"Need at least 4 points, have {len(pixel_points)}. Keep clicking.")
            else:
                break
        elif key == ord("z") and pixel_points:
            pixel_points.pop()
            clone = frame.copy()
            for i, (px, py) in enumerate(pixel_points):
                cv2.circle(clone, (px, py), 6, (0, 255, 0), -1)
                cv2.putText(
                    clone, str(i + 1), (px + 8, py - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                )
            print(f"Undone. {len(pixel_points)} points remain.")
        elif key == ord("q"):
            cv2.destroyAllWindows()
            sys.exit(0)

    cv2.destroyAllWindows()
    return pixel_points


def collect_world_coordinates(n: int) -> list[tuple[float, float]]:
    """Prompt user to enter real-world (X, Y) in feet for each clicked point."""
    print("\nNow enter real-world coordinates (in feet) for each point.")
    print("Use a consistent origin — e.g. point 1 = (0, 0).")
    world_pts: list[tuple[float, float]] = []
    for i in range(n):
        while True:
            try:
                raw = input(f"  Point {i + 1} (x_ft, y_ft): ")
                x, y = [float(v.strip()) for v in raw.split(",")]
                world_pts.append((x, y))
                break
            except ValueError:
                print("  Enter two numbers separated by a comma, e.g.: 0, 0")
    return world_pts


def compute_homography(
    pixel_pts: list[tuple[int, int]],
    world_pts: list[tuple[float, float]],
) -> np.ndarray:
    src = np.array(pixel_pts, dtype=np.float32)
    dst = np.array(world_pts, dtype=np.float32)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    inliers = int(mask.sum()) if mask is not None else len(pixel_pts)
    print(f"\nHomography computed — {inliers}/{len(pixel_pts)} inlier points used.")
    return H


def verify_homography(
    H: np.ndarray,
    pixel_pts: list[tuple[int, int]],
    world_pts: list[tuple[float, float]],
) -> None:
    print("\nVerification (pixel → computed world vs. entered world):")
    for i, (px, py) in enumerate(pixel_pts):
        pt = np.array([px, py, 1.0])
        w = H @ pt
        wx, wy = w[0] / w[2], w[1] / w[2]
        ex, ey = world_pts[i]
        err = np.hypot(wx - ex, wy - ey)
        print(f"  Point {i+1}: computed=({wx:.2f}, {wy:.2f}) expected=({ex:.2f}, {ey:.2f}) err={err:.2f} ft")


def save_calibration(H: np.ndarray, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    data = {"homography": H.tolist()}
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\nCalibration saved to {out_path}")


def grab_frame(rtsp_url: str) -> np.ndarray:
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open stream: {rtsp_url}")
    for _ in range(10):  # skip buffered frames
        cap.read()
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("Failed to read frame from stream.")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Camera calibration tool")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--image",
        help="Use a still image instead of live stream (for offline calibration)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            sys.exit(f"Cannot read image: {args.image}")
    else:
        print(f"Connecting to {cfg['camera']['rtsp_url']} ...")
        frame = grab_frame(cfg["camera"]["rtsp_url"])

    pixel_pts = pick_points_interactive(frame)
    world_pts = collect_world_coordinates(len(pixel_pts))
    H = compute_homography(pixel_pts, world_pts)
    verify_homography(H, pixel_pts, world_pts)
    save_calibration(H, cfg["paths"]["calibration"])


if __name__ == "__main__":
    main()
