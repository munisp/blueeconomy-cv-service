"""RTSP stream ingest with adaptive frame sampling.

Streams arrive via MediaMTX (MIT ingest gateway — see
``deployments/mediamtx.md``; deployed, never vendored). OpenCV/FFmpeg reads
the RTSP URL; an adaptive sampler yields 2-5 fps depending on scene motion
and downstream lag. A stream drop is reported to the health monitor — frames
are never silently skipped.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Callable, Iterator

import cv2
import numpy as np

log = logging.getLogger(__name__)


class AdaptiveSampler:
    """Adaptive 2-5 fps sampling.

    Base rate is ``target_fps``; the sampler raises the rate when frame-diff
    motion is high and lowers it (never below ``min_fps``) when the
    downstream consumer reports lag.
    """

    def __init__(self, target_fps: float = 3.0, min_fps: float = 2.0, max_fps: float = 5.0):
        self.min_fps = max(0.5, min_fps
                           )
        self.max_fps = min(30.0, max_fps)
        self.target_fps = float(min(max(target_fps, self.min_fps), self.max_fps))
        self._current = self.target_fps
        self._last_gray: np.ndarray | None = None
        self._last_emit = 0.0

    @property
    def current_fps(self) -> float:
        return self._current

    def note_lag(self, lagged: bool) -> None:
        if lagged:
            self._current = max(self.min_fps, self._current - 0.5)
        else:
            self._current = min(self.max_fps, self._current + 0.25)

    def should_emit(self, frame_bgr: np.ndarray, now: float | None = None) -> bool:
        now = now if now is not None else time.monotonic()
        if now - self._last_emit < 1.0 / self._current:
            self._update_motion(frame_bgr)
            return False
        self._update_motion(frame_bgr)
        self._last_emit = now
        return True

    def _update_motion(self, frame_bgr: np.ndarray) -> None:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (160, 90))
        if self._last_gray is not None:
            diff = float(np.mean(cv2.absdiff(gray, self._last_gray)))
            # High motion -> sample faster; static scene -> relax toward min.
            if diff > 12.0:
                self._current = min(self.max_fps, self._current + 0.5)
            elif diff < 2.0:
                self._current = max(self.min_fps, self._current - 0.25)
        self._last_gray = gray


class RtspCamera:
    """One RTSP camera with reconnect + drop signalling (fail closed)."""

    def __init__(
        self,
        camera_id: str,
        rtsp_url: str,
        *,
        on_drop: Callable[[str, str], None] | None = None,
        reconnect_delay_s: float = 5.0,
        read_timeout_s: float = 15.0,
    ):
        self.camera_id = camera_id
        self.rtsp_url = rtsp_url
        self._on_drop = on_drop
        self._reconnect_delay = reconnect_delay_s
        self._read_timeout = read_timeout_s
        self._running = False

    def frames(self) -> Iterator[np.ndarray]:
        """Yield frames forever, reconnecting after drops. Each drop is
        signalled via ``on_drop(camera_id, reason)``."""
        self._running = True
        # TCP transport + low-latency buffer for FFmpeg.
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        while self._running:
            capture = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            if not capture.isOpened():
                self._signal_drop(f"cannot open {self.rtsp_url}")
                time.sleep(self._reconnect_delay)
                continue
            log.info("camera %s connected", self.camera_id)
            last_read = time.monotonic()
            while self._running:
                ok, frame = capture.read()
                if not ok or frame is None:
                    self._signal_drop("read failed / stream ended")
                    break
                last_read = time.monotonic()
                yield frame
                if time.monotonic() - last_read > self._read_timeout:
                    self._signal_drop("read timeout")
                    break
            capture.release()
            if self._running:
                time.sleep(self._reconnect_delay)

    def stop(self) -> None:
        self._running = False

    def _signal_drop(self, reason: str) -> None:
        log.warning("camera %s drop: %s", self.camera_id, reason)
        if self._on_drop is not None:
            self._on_drop(self.camera_id, reason)
