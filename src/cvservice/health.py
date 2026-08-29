"""Fail-closed camera health monitoring.

Rules (CV_STACK_BRIEF §7):

- model-load failure or camera stream drop -> camera ``degraded``; frames are
  never silently skipped;
- sustained low-confidence detection streaks (harmattan haze, rain) raise a
  health event instead of emitting junk detections;
- every transition is emitted as a signed ``cv.camera-health.v1`` envelope.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum


class CameraState(str, Enum):
    OK = "ok"
    DEGRADED = "degraded"
    DOWN = "down"


@dataclass
class CameraHealth:
    camera_id: str
    state: CameraState = CameraState.OK
    reason: str = ""
    last_frame_epoch: float = 0.0
    low_conf_streak: int = 0
    frames_processed: int = 0
    detections_emitted: int = 0


class HealthMonitor:
    def __init__(self, low_conf_streak_threshold: int = 10):
        self._lock = threading.Lock()
        self._cameras: dict[str, CameraHealth] = {}
        self._threshold = low_conf_streak_threshold
        self._listeners = []

    def register(self, camera_id: str) -> None:
        with self._lock:
            self._cameras[camera_id] = CameraHealth(camera_id=camera_id)

    def on_transition(self, listener) -> None:
        """listener(camera_id, old_state, new_state, reason)"""
        self._listeners.append(listener)

    def _set_state(self, cam: CameraHealth, state: CameraState, reason: str) -> bool:
        if cam.state == state and cam.reason == reason:
            return False
        old = cam.state
        cam.state = state
        cam.reason = reason
        for listener in self._listeners:
            listener(cam.camera_id, old, state, reason)
        return True

    def mark_degraded(self, camera_id: str, reason: str) -> None:
        with self._lock:
            self._set_state(self._cameras[camera_id], CameraState.DEGRADED, reason)

    def mark_down(self, camera_id: str, reason: str) -> None:
        with self._lock:
            self._set_state(self._cameras[camera_id], CameraState.DOWN, reason)

    def note_frame(self, camera_id: str, mean_confidence: float | None,
                   min_confidence: float) -> None:
        """Record a processed frame. A streak of low-mean-confidence frames
        degrades the camera (weather) rather than emitting junk detections;
        recovery restores it."""
        with self._lock:
            cam = self._cameras[camera_id]
            cam.last_frame_epoch = time.time()
            cam.frames_processed += 1
            if mean_confidence is not None and mean_confidence < min_confidence:
                cam.low_conf_streak += 1
            else:
                if cam.low_conf_streak >= self._threshold and cam.state == CameraState.DEGRADED:
                    self._set_state(cam, CameraState.OK, "visibility recovered")
                cam.low_conf_streak = 0
            if (
                cam.low_conf_streak >= self._threshold
                and cam.state == CameraState.OK
            ):
                self._set_state(
                    cam,
                    CameraState.DEGRADED,
                    f"low-confidence streak x{cam.low_conf_streak} (visibility: harmattan/rain?)",
                )

    def note_stream_drop(self, camera_id: str, reason: str) -> None:
        self.mark_degraded(camera_id, f"stream drop: {reason}")

    def note_model_failure(self, camera_id: str, reason: str) -> None:
        self.mark_degraded(camera_id, f"model failure: {reason}")

    def note_detection(self, camera_id: str, count: int = 1) -> None:
        with self._lock:
            self._cameras[camera_id].detections_emitted += count

    def snapshot(self) -> dict[str, dict]:
        with self._lock:
            return {
                cid: {
                    "state": cam.state.value,
                    "reason": cam.reason,
                    "last_frame_epoch": cam.last_frame_epoch,
                    "low_conf_streak": cam.low_conf_streak,
                    "frames_processed": cam.frames_processed,
                    "detections_emitted": cam.detections_emitted,
                }
                for cid, cam in self._cameras.items()
            }

    def overall(self) -> str:
        with self._lock:
            if any(c.state == CameraState.DOWN for c in self._cameras.values()):
                return "down"
            if any(c.state == CameraState.DEGRADED for c in self._cameras.values()):
                return "degraded"
            return "ok"
