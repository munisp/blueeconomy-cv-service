"""Fail-closed startup: missing model/Kafka/signing key must abort with
explicit codes, and the detector must refuse to run without a real model
file (never synthetic detections on the production path)."""

from __future__ import annotations

import pytest

from cvservice.config import load_settings
from cvservice.detector import VesselDetector
from cvservice.errors import (
    CV_KAFKA_UNCONFIGURED,
    CV_MODEL_UNCONFIGURED,
    CV_MODEL_UNAVAILABLE,
    CV_SIGNING_KEY_UNCONFIGURED,
    CVServiceError,
)

_FULL_ENV = {
    "CV_MODEL_PATH": "/models/yolox_s.onnx",
    "CV_KAFKA_BOOTSTRAP_SERVERS": "kafka:9092",
    "CV_SIGNING_KEY_PATH": "/run/keys/cv.pem",
}


def test_defaults_fail_closed_on_missing_model():
    settings = load_settings({k: v for k, v in _FULL_ENV.items() if k != "CV_MODEL_PATH"})
    with pytest.raises(CVServiceError) as exc:
        settings.require_operational()
    assert exc.value.code == CV_MODEL_UNCONFIGURED


def test_defaults_fail_closed_on_missing_kafka():
    settings = load_settings({k: v for k, v in _FULL_ENV.items() if k != "CV_KAFKA_BOOTSTRAP_SERVERS"})
    with pytest.raises(CVServiceError) as exc:
        settings.require_operational()
    assert exc.value.code == CV_KAFKA_UNCONFIGURED


def test_defaults_fail_closed_on_missing_signing_key():
    settings = load_settings({k: v for k, v in _FULL_ENV.items() if k != "CV_SIGNING_KEY_PATH"})
    with pytest.raises(CVServiceError) as exc:
        settings.require_operational()
    assert exc.value.code == CV_SIGNING_KEY_UNCONFIGURED


def test_fully_configured_passes():
    load_settings(_FULL_ENV).require_operational()


def test_detector_refuses_missing_model_file(tmp_path):
    """The production session factory must not run without a real model."""
    with pytest.raises(CVServiceError) as exc:
        VesselDetector(str(tmp_path / "absent.onnx"))
    assert exc.value.code == CV_MODEL_UNAVAILABLE


def test_detector_refuses_empty_model_path():
    with pytest.raises(CVServiceError) as exc:
        VesselDetector("")
    assert exc.value.code == CV_MODEL_UNAVAILABLE
