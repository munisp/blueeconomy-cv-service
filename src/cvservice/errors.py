"""Fail-closed error codes for blueeconomy-cv-service.

The service never degrades to synthetic detections: any missing production
dependency (model file, Kafka, signing key) aborts startup with one of these
explicit codes.
"""

from __future__ import annotations


class CVServiceError(RuntimeError):
    """Fatal configuration/operational error carrying a stable reason code."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


CV_MODEL_UNCONFIGURED = "CV_MODEL_UNCONFIGURED"
CV_MODEL_UNAVAILABLE = "CV_MODEL_UNAVAILABLE"
CV_KAFKA_UNCONFIGURED = "CV_KAFKA_UNCONFIGURED"
CV_SIGNING_KEY_UNCONFIGURED = "CV_SIGNING_KEY_UNCONFIGURED"
CV_FRAME_INVALID = "CV_FRAME_INVALID"
CV_CONTAINER_OCR_UNAVAILABLE = "CV_CONTAINER_OCR_UNAVAILABLE"
