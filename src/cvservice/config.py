"""12-factor configuration for blueeconomy-cv-service (env only, fail-closed).

Required for startup (boot refuses otherwise, with explicit codes):
  CV_MODEL_PATH              path to the YOLOX-s ONNX model file (never bundled)
  CV_KAFKA_BOOTSTRAP_SERVERS comma-separated broker list
  CV_SIGNING_KEY_PATH        Ed25519 PKCS#8 PEM (file-mounted, 0600)

Optional:
  CV_INPUT_TOPIC             frame ingest topic (default "cv.frames.v1")
  CV_CONSUMER_GROUP          Kafka consumer group (default "blueeconomy-cv-service")
  CV_SIGNING_KEY_ID          JWS kid, "<producer>-<epoch>" (default
                             "blueeconomy-cv-service-0")
  CV_MODEL_VERSION           reported as modelVersion on events (default
                             "yolox-s-onnx")
  CV_CLASSIFICATION          envelope classification (default "RESTRICTED")
  CV_CONFIDENCE_THRESHOLD    detection score floor (default 0.5)
  CV_NMS_THRESHOLD           NMS IoU threshold (default 0.45)
  CV_INPUT_SIZE              model input edge, square (default 640)
  CV_DARK_AIS_RADIUS_METERS  AIS-gap correlation radius (default 500)
  CV_HTTP_HOST / CV_HTTP_PORT health endpoint bind (default 0.0.0.0:8080)
  CV_ALLOW_PERMISSIVE_KEY_FILE=1  escape hatch for group/world-readable key
                             files (default-deny; local dev only)

Container-code OCR pipeline (ISO 6346 gate OCR -> cv.container-code.v1):
  CV_CONTAINER_OCR_ENABLED   "true" to enable (default disabled; when
                             enabled the rapidocr runtime must initialize
                             or startup fails closed)
  CV_CONTAINER_INPUT_TOPIC   gate frame topic (default "cv.container-frames.v1",
                             same frame-event contract as CV_INPUT_TOPIC)
  CV_CONTAINER_MODEL_VERSION reported as modelVersion on container-code
                             events (default "rapidocr-onnxruntime")
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from cvservice.errors import (
    CV_KAFKA_UNCONFIGURED,
    CV_MODEL_UNCONFIGURED,
    CV_SIGNING_KEY_UNCONFIGURED,
    CVServiceError,
)

PRODUCER = "blueeconomy-cv-service"

TOPIC_VESSEL_DETECTION = "cv.vessel-detection.v1"
TOPIC_DARK_VESSEL = "cv.dark-vessel.v1"
TOPIC_CONTAINER_CODE = "cv.container-code.v1"

EVENT_VESSEL_DETECTION = "cv.vessel-detection.v1"
EVENT_DARK_VESSEL = "cv.dark-vessel.v1"
EVENT_CONTAINER_CODE = "cv.container-code.v1"


@dataclass(frozen=True)
class Settings:
    model_path: str = ""
    model_version: str = "yolox-s-onnx"
    kafka_bootstrap_servers: str = ""
    input_topic: str = "cv.frames.v1"
    consumer_group: str = "blueeconomy-cv-service"
    signing_key_path: str = ""
    signing_key_id: str = "blueeconomy-cv-service-0"
    classification: str = "RESTRICTED"
    confidence_threshold: float = 0.5
    nms_threshold: float = 0.45
    input_size: int = 640
    dark_ais_radius_meters: float = 500.0
    http_host: str = "0.0.0.0"  # noqa: S104 -- container listener, ingress-terminated
    http_port: int = 8080
    principal_id: str = "blueeconomy-cv-service"
    principal_role: str = "cv-service"
    # Container-code OCR pipeline (disabled by default; when enabled the OCR
    # runtime must initialize or startup fails closed).
    container_ocr_enabled: bool = False
    container_input_topic: str = "cv.container-frames.v1"
    container_model_version: str = "rapidocr-onnxruntime"

    @property
    def producer(self) -> str:
        return PRODUCER

    def require_operational(self) -> None:
        """Fail closed: raise with an explicit code on any missing hard
        dependency. Called at startup; the service never runs partially
        configured and never fabricates detections."""
        if not self.model_path:
            raise CVServiceError(
                CV_MODEL_UNCONFIGURED, "CV_MODEL_PATH is required (YOLOX-s ONNX file)"
            )
        if not self.kafka_bootstrap_servers:
            raise CVServiceError(
                CV_KAFKA_UNCONFIGURED, "CV_KAFKA_BOOTSTRAP_SERVERS is required"
            )
        if not self.signing_key_path:
            raise CVServiceError(
                CV_SIGNING_KEY_UNCONFIGURED, "CV_SIGNING_KEY_PATH is required"
            )


def load_settings(env: dict[str, str] | None = None) -> Settings:
    """Build settings from the process environment (or an explicit mapping,
    used by tests)."""
    e = os.environ if env is None else env

    def get(name: str, default: str = "") -> str:
        return e.get(name, default)

    settings = Settings(
        model_path=get("CV_MODEL_PATH"),
        model_version=get("CV_MODEL_VERSION", "yolox-s-onnx"),
        kafka_bootstrap_servers=get("CV_KAFKA_BOOTSTRAP_SERVERS"),
        input_topic=get("CV_INPUT_TOPIC", "cv.frames.v1"),
        consumer_group=get("CV_CONSUMER_GROUP", "blueeconomy-cv-service"),
        signing_key_path=get("CV_SIGNING_KEY_PATH"),
        signing_key_id=get("CV_SIGNING_KEY_ID", "blueeconomy-cv-service-0"),
        classification=get("CV_CLASSIFICATION", "RESTRICTED"),
        confidence_threshold=float(e.get("CV_CONFIDENCE_THRESHOLD", "0.5") or 0.5),
        nms_threshold=float(e.get("CV_NMS_THRESHOLD", "0.45") or 0.45),
        input_size=int(e.get("CV_INPUT_SIZE", "640") or 640),
        dark_ais_radius_meters=float(e.get("CV_DARK_AIS_RADIUS_METERS", "500") or 500),
        http_host=get("CV_HTTP_HOST", "0.0.0.0"),  # noqa: S104
        http_port=int(e.get("CV_HTTP_PORT", "8080") or 8080),
        principal_id=get("CV_PRINCIPAL_ID", "blueeconomy-cv-service"),
        principal_role=get("CV_PRINCIPAL_ROLE", "cv-service"),
        container_ocr_enabled=get("CV_CONTAINER_OCR_ENABLED", "false").lower() == "true",
        container_input_topic=get("CV_CONTAINER_INPUT_TOPIC", "cv.container-frames.v1"),
        container_model_version=get("CV_CONTAINER_MODEL_VERSION", "rapidocr-onnxruntime"),
    )
    return settings
