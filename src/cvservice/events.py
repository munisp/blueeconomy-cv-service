"""Signed cv.*.v1 event construction and emission.

Every detection/OCR/fusion output is emitted as a signed JSON envelope
(envelope v1.0, JWS-EdDSA over RFC 8785 JCS) carrying model version,
confidence, frame hash, camera ID and UTC timestamp.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

import numpy as np

from .config import (
    ServiceConfig,
    TOPIC_CAMERA_HEALTH,
    TOPIC_CONTAINER_CODE,
    TOPIC_DARK_VESSEL,
    TOPIC_HULL_NAME,
    TOPIC_VESSEL_DETECTION,
)
from .envelope import SigningKey, build_envelope, sign_envelope
from .sink import EventSink

log = logging.getLogger(__name__)


def frame_hash(frame_bgr: np.ndarray) -> str:
    """SHA-256 of the raw frame bytes — provenance anchor for every event."""
    return hashlib.sha256(frame_bgr.tobytes()).hexdigest()


class EventEmitter:
    def __init__(self, config: ServiceConfig, sink: EventSink):
        self._config = config
        self._sink = sink

    def _emit(self, topic: str, resource_type: str, resource: dict[str, Any],
              classification: str = "INTERNAL") -> dict[str, Any]:
        envelope = build_envelope(
            event_type=topic,
            resource_type=resource_type,
            resource=resource,
            producer=self._config.producer,
            principal_id=self._config.principal_id,
            principal_role=self._config.principal_role,
            classification=classification,
        )
        signed = sign_envelope(envelope, self._config.signing_key)
        self._sink.send(topic, signed)
        return signed

    # -- cv.vessel-detection.v1 ---------------------------------------------

    def vessel_detection(
        self,
        *,
        camera_id: str,
        track_id: int,
        class_name: str,
        confidence: float,
        bbox_xyxy: list[float],
        frame_sha256: str,
        model_version: str,
        mmsi: str | None = None,
        association_status: str | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
    ) -> dict[str, Any]:
        return self._emit(
            TOPIC_VESSEL_DETECTION,
            "VesselDetected",
            {
                "cameraId": camera_id,
                "trackId": str(track_id),
                "vesselClass": class_name,
                "confidence": round(float(confidence), 4),
                "bboxXyxy": [round(float(v), 1) for v in bbox_xyxy],
                "frameSha256": frame_sha256,
                "modelVersion": model_version,
                "mmsi": mmsi or "",
                "associationStatus": association_status or "pending",
                "latitudeMicros": int(round(latitude * 1e6)) if latitude is not None else 0,
                "longitudeMicros": int(round(longitude * 1e6)) if longitude is not None else 0,
            },
        )

    # -- cv.container-code.v1 ------------------------------------------------

    def container_code(
        self,
        *,
        camera_id: str,
        code: str | None,
        status: str,  # "confirmed" | "needs-review"
        confidence: float,
        frame_sha256: str,
        model_version: str,
        owner_lexicon_match: str | None = None,
        check_digit_valid: bool = False,
        raw_ocr_text: str = "",
        reason: str = "",
    ) -> dict[str, Any]:
        # FAIL-CLOSED: status "confirmed" requires a check-digit-valid code.
        if status == "confirmed" and not (code and check_digit_valid):
            raise ValueError("cannot confirm a container code without valid check digit")
        return self._emit(
            TOPIC_CONTAINER_CODE,
            "ContainerCodeRead",
            {
                "cameraId": camera_id,
                "code": code or "",
                "status": status,
                "confidence": round(float(confidence), 4),
                "checkDigitValid": bool(check_digit_valid),
                "ownerLexiconMatch": owner_lexicon_match or "",
                "rawOcrText": raw_ocr_text[:256],
                "reason": reason,
                "frameSha256": frame_sha256,
                "modelVersion": model_version,
            },
        )

    # -- cv.hull-name.v1 ------------------------------------------------------

    def hull_name(
        self,
        *,
        camera_id: str,
        track_id: int,
        name: str,
        confidence: float,
        frames_voted: int,
        ais_lexicon_match: str | None,
        mmsi: str | None = None,
        model_version: str,
        frame_sha256: str,
    ) -> dict[str, Any]:
        # Hull-name OCR corroborates AIS, never overrides it.
        status = "corroborated" if ais_lexicon_match else "unmatched"
        return self._emit(
            TOPIC_HULL_NAME,
            "HullNameRead",
            {
                "cameraId": camera_id,
                "trackId": str(track_id),
                "name": name,
                "status": status,
                "confidence": round(float(confidence), 4),
                "framesVoted": int(frames_voted),
                "aisLexiconMatch": ais_lexicon_match or "",
                "mmsi": mmsi or "",
                "frameSha256": frame_sha256,
                "modelVersion": model_version,
            },
        )

    # -- cv.dark-vessel.v1 -----------------------------------------------------

    def dark_vessel(
        self,
        *,
        camera_id: str,
        track_id: int,
        confidence: float,
        latitude: float | None,
        longitude: float | None,
        frame_sha256: str,
        model_version: str,
    ) -> dict[str, Any]:
        return self._emit(
            TOPIC_DARK_VESSEL,
            "DarkVesselObserved",
            {
                "cameraId": camera_id,
                "trackId": str(track_id),
                "confidence": round(float(confidence), 4),
                "latitudeMicros": int(round(latitude * 1e6)) if latitude is not None else 0,
                "longitudeMicros": int(round(longitude * 1e6)) if longitude is not None else 0,
                "frameSha256": frame_sha256,
                "modelVersion": model_version,
            },
            classification="RESTRICTED",
        )

    # -- cv.camera-health.v1 ---------------------------------------------------

    def camera_health(
        self, *, camera_id: str, state: str, reason: str
    ) -> dict[str, Any]:
        return self._emit(
            TOPIC_CAMERA_HEALTH,
            "CameraHealthChanged",
            {
                "cameraId": camera_id,
                "state": state,
                "reason": reason,
            },
        )
