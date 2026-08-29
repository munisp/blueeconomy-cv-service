"""Per-camera pipeline orchestration.

- vessel cameras: sample -> detect -> ByteTrack -> (hull-name OCR voting,
  AIS-vision fusion) -> signed events;
- gate cameras: trigger burst -> gate OCR -> signed event (fail closed to
  human review).
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

from .config import CameraConfig, ServiceConfig
from .detectors.base import Detector, DetectorError
from .events import EventEmitter, frame_hash
from .fusion.ais_consumer import AisTable
from .fusion.associate import AssociationStatus, TrackAssociator
from .health import HealthMonitor
from .ingest.rtsp import AdaptiveSampler, RtspCamera
from .ocr.gate import GateOcrPipeline
from .ocr.hull import HullNameVoter
from .telemetry import get_tracer

log = logging.getLogger(__name__)

# Manual spans on the verification path (Phase-7 OTel wave). No-op tracer
# when OTEL_EXPORTER_OTLP_ENDPOINT is unset; camera.id is low-cardinality
# (a handful of shore cameras), track ids stay off span attributes.
_tracer = get_tracer("cvservice.pipeline")


class VesselCameraPipeline(threading.Thread):
    """Detection/tracking/fusion loop for one shore vessel camera."""

    def __init__(
        self,
        camera: CameraConfig,
        detector: Detector,
        tracker,
        emitter: EventEmitter,
        health: HealthMonitor,
        config: ServiceConfig,
        *,
        ais_table: AisTable | None = None,
        hull_voter: HullNameVoter | None = None,
        hull_ocr=None,  # callable(crop_bgr) -> [(text, conf)] or None to disable
        ocr_every_n_frames: int = 5,
    ):
        super().__init__(daemon=True, name=f"vessel-pipeline-{camera.camera_id}")
        self._camera = camera
        self._detector = detector
        self._tracker = tracker
        self._emitter = emitter
        self._health = health
        self._config = config
        self._ais_table = ais_table
        self._hull_voter = hull_voter
        self._hull_ocr = hull_ocr
        self._ocr_every = max(1, ocr_every_n_frames)
        self._calibration = config.calibrations.get(camera.camera_id)
        self._associator = TrackAssociator()
        self._dark_announced: set[int] = set()
        self._hull_announced: set[int] = set()
        self._known_tracks: set[int] = set()
        self._frame_idx = 0

    def run(self) -> None:
        cam = RtspCamera(
            self._camera.camera_id,
            self._camera.rtsp_url,
            on_drop=lambda cid, reason: self._health.note_stream_drop(cid, reason),
        )
        sampler = AdaptiveSampler(target_fps=self._camera.target_fps)
        for frame in cam.frames():
            if not sampler.should_emit(frame):
                continue
            self._frame_idx += 1
            try:
                self._process_frame(frame, sampler)
            except DetectorError as exc:
                # Model failure: fail closed — mark degraded, keep loop alive
                # for recovery, never skip silently.
                self._health.note_model_failure(self._camera.camera_id, str(exc))
                time.sleep(1.0)
            except Exception:
                log.exception("pipeline error on %s", self._camera.camera_id)

    def _process_frame(self, frame: np.ndarray, sampler: AdaptiveSampler) -> None:
        with _tracer.start_as_current_span("cv.vessel.verify_frame") as span:
            span.set_attribute("camera.id", self._camera.camera_id)
            self._verify_frame(frame, sampler, span)

    def _verify_frame(
        self, frame: np.ndarray, sampler: AdaptiveSampler, span
    ) -> None:
        started = time.monotonic()
        with _tracer.start_as_current_span("cv.vessel.detect"):
            detections = self._detector.detect(frame)
        span.set_attribute("cv.detections", len(detections))
        fhash = frame_hash(frame)
        mean_conf = (
            float(np.mean([d.score for d in detections])) if detections else None
        )
        self._health.note_frame(
            self._camera.camera_id, mean_conf, self._config.min_confidence
        )
        sampler.note_lag(time.monotonic() - started > 1.0 / max(sampler.current_fps, 0.5))

        tracks = self._tracker.update(detections)
        now = time.time()
        ais_targets = self._ais_table.snapshot(now) if self._ais_table else []

        live_ids = set()
        for track in tracks:
            live_ids.add(track.track_id)
            lat = lon = None
            status, mmsi = AssociationStatus.UNMATCHED, None
            if self._calibration is not None:
                px, py = track.bottom_center
                try:
                    tx, ty = self._calibration.homography.pixel_to_local(px, py)
                    result = self._associator.associate(
                        track.track_id, tx, ty, now, ais_targets
                    )
                    status, mmsi = result.status, result.mmsi
                    lat, lon = self._calibration.homography.pixel_to_latlon(px, py)
                except ValueError:
                    status = AssociationStatus.UNRESOLVED
            self._emitter.vessel_detection(
                camera_id=self._camera.camera_id,
                track_id=track.track_id,
                class_name=track.class_name,
                confidence=track.score,
                bbox_xyxy=track.xyxy.tolist(),
                frame_sha256=fhash,
                model_version=self._detector.model_version,
                mmsi=mmsi,
                association_status=status.value,
                latitude=lat,
                longitude=lon,
            )
            self._health.note_detection(self._camera.camera_id)

            # Dark/unknown vessel: persistent unmatched track. Emit once.
            if (
                self._calibration is not None
                and status == AssociationStatus.UNMATCHED
                and self._associator.is_dark_candidate(track.track_id)
                and track.track_id not in self._dark_announced
            ):
                self._dark_announced.add(track.track_id)
                self._emitter.dark_vessel(
                    camera_id=self._camera.camera_id,
                    track_id=track.track_id,
                    confidence=track.score,
                    latitude=lat,
                    longitude=lon,
                    frame_sha256=fhash,
                    model_version=self._detector.model_version,
                )
                log.info("dark vessel: camera=%s track=%s",
                         self._camera.camera_id, track.track_id)

            # Hull-name OCR voting (opportunistic; corroborates AIS).
            if (
                self._hull_ocr is not None
                and self._hull_voter is not None
                and self._frame_idx % self._ocr_every == 0
            ):
                x1, y1, x2, y2 = [int(v) for v in track.xyxy]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                if x2 - x1 >= 40 and y2 - y1 >= 20:
                    crop = frame[y1:y2, x1:x2]
                    self._hull_voter.add_observation(track.track_id, self._hull_ocr(crop))
            if (
                self._hull_voter is not None
                and track.track_id not in self._hull_announced
            ):
                lexicon = self._ais_table.name_lexicon() if self._ais_table else []
                vote = self._hull_voter.result(track.track_id, lexicon)
                if vote.name is not None:
                    self._hull_announced.add(track.track_id)
                    self._emitter.hull_name(
                        camera_id=self._camera.camera_id,
                        track_id=track.track_id,
                        name=vote.name,
                        confidence=vote.confidence,
                        frames_voted=vote.frames_voted,
                        ais_lexicon_match=vote.ais_lexicon_match,
                        mmsi=mmsi,
                        model_version=self._detector.model_version,
                        frame_sha256=fhash,
                    )

        # Housekeeping for dead tracks.
        dead = self._known_tracks - live_ids
        for tid in dead:
            self._associator.drop_track(tid)
            if self._hull_voter is not None:
                self._hull_voter.drop_track(tid)
            self._dark_announced.discard(tid)
            self._hull_announced.discard(tid)
        self._known_tracks = live_ids


class GateCameraPipeline(threading.Thread):
    """Trigger-burst gate OCR loop for one gate camera.

    A trigger is a burst of stills (from an inductive loop / photocell via
    the gate system, or motion onset). Frames between bursts are skipped.
    """

    def __init__(
        self,
        camera: CameraConfig,
        gate_ocr: GateOcrPipeline,
        emitter: EventEmitter,
        health: HealthMonitor,
        *,
        burst_size: int = 5,
        burst_gap_s: float = 0.15,
    ):
        super().__init__(daemon=True, name=f"gate-pipeline-{camera.camera_id}")
        self._camera = camera
        self._gate_ocr = gate_ocr
        self._emitter = emitter
        self._health = health
        self._burst_size = burst_size
        self._burst_gap = burst_gap_s

    def run(self) -> None:
        cam = RtspCamera(
            self._camera.camera_id,
            self._camera.rtsp_url,
            on_drop=lambda cid, reason: self._health.note_stream_drop(cid, reason),
        )
        sampler = AdaptiveSampler(target_fps=self._camera.target_fps)
        burst: list[np.ndarray] = []
        burst_hashes: list[str] = []
        idle_frames = 0
        for frame in cam.frames():
            if not sampler.should_emit(frame):
                continue
            # Motion onset triggers a burst; idle periods end it.
            if sampler.current_fps >= sampler.target_fps and idle_frames < 10:
                burst.append(frame)
                burst_hashes.append(frame_hash(frame))
                idle_frames = 0
            else:
                idle_frames += 1
            if len(burst) >= self._burst_size or (burst and idle_frames >= 10):
                self._handle_burst(burst, burst_hashes)
                burst, burst_hashes = [], []

    def _handle_burst(self, frames: list[np.ndarray], hashes: list[str]) -> None:
        # Gate container-code verification path.
        with _tracer.start_as_current_span("cv.gate.verify") as span:
            span.set_attribute("camera.id", self._camera.camera_id)
            span.set_attribute("cv.burst_frames", len(frames))
            try:
                result = self._gate_ocr.read_burst(frames)
            except DetectorError as exc:
                span.record_exception(exc)
                self._health.note_model_failure(self._camera.camera_id, str(exc))
                return
            span.set_attribute("cv.verification_status", result.status)
            span.set_attribute("cv.check_digit_valid", bool(result.check_digit_valid))
        self._emitter.container_code(
            camera_id=self._camera.camera_id,
            code=result.code,
            status=result.status,
            confidence=result.confidence,
            frame_sha256=hashes[0],
            model_version=self._gate_ocr.model_version,
            owner_lexicon_match=result.owner_lexicon_match,
            check_digit_valid=result.check_digit_valid,
            raw_ocr_text=result.raw_text,
            reason=result.reason,
        )
        self._health.note_detection(self._camera.camera_id)
