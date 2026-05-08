"""RTSP video capture with a ring buffer for pre-event footage."""

import threading
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np


class FrameBuffer:
    """Thread-safe ring buffer holding (timestamp, frame) tuples."""

    def __init__(self, max_seconds: float, fps: int):
        maxlen = int(max_seconds * fps)
        self._buf: deque[tuple[float, np.ndarray]] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def push(self, timestamp: float, frame: np.ndarray) -> None:
        with self._lock:
            self._buf.append((timestamp, frame.copy()))

    def snapshot(self) -> list[tuple[float, np.ndarray]]:
        """Return a copy of the current buffer contents."""
        with self._lock:
            return list(self._buf)

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)


class RTSPStream:
    """
    Reads frames from an RTSP camera in a background thread.

    Exposes:
      - latest_frame / latest_timestamp  (most recent decoded frame)
      - pre_event_buffer                 (ring buffer of last N seconds)
    """

    def __init__(self, rtsp_url: str, fps: int, pre_event_seconds: float):
        self.url = rtsp_url
        self.fps = fps
        self._pre_event_seconds = pre_event_seconds

        self.pre_event_buffer = FrameBuffer(pre_event_seconds, fps)

        self._latest_frame: np.ndarray | None = None
        self._latest_ts: float = 0.0
        self._lock = threading.Lock()

        self._running = False
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)

    @property
    def latest(self) -> tuple[float, np.ndarray] | None:
        with self._lock:
            if self._latest_frame is None:
                return None
            return self._latest_ts, self._latest_frame.copy()

    def record_post_event(self, duration_seconds: float) -> list[tuple[float, np.ndarray]]:
        """Block and collect frames for `duration_seconds` after an event."""
        frames: list[tuple[float, np.ndarray]] = []
        deadline = time.monotonic() + duration_seconds
        interval = 1.0 / self.fps
        while time.monotonic() < deadline:
            result = self.latest
            if result:
                frames.append(result)
            time.sleep(interval)
        return frames

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _capture_loop(self) -> None:
        cap = self._open_capture()
        interval = 1.0 / self.fps

        while self._running:
            ret, frame = cap.read()
            if not ret:
                cap.release()
                time.sleep(2)
                cap = self._open_capture()
                continue

            ts = time.time()
            with self._lock:
                self._latest_frame = frame
                self._latest_ts = ts

            self.pre_event_buffer.push(ts, frame)
            time.sleep(max(0, interval))

        cap.release()

    def _open_capture(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open stream: {self.url}")
        return cap
