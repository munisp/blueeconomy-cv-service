"""Fail-closed boot checks: placeholder secrets, WEIGHTS_REQUIRED, sink and
calibration validation."""

import base64
import json
import os

import pytest

from cvservice.config import BootError, load_config


def make_env(tmp_path, **overrides):
    seed = base64.urlsafe_b64encode(os.urandom(32)).rstrip(b"=").decode()
    env = {
        "CV_SIGNING_KEY": seed,
        # Explicit non-production profile: the file spool and the absence of
        # Keycloak coordinates are refused in production (CV_ENV unset).
        "CV_ENV": "development",
        "CV_SINK": "file",
        "CV_SPOOL_FILE": str(tmp_path / "spool.jsonl"),
        "CV_DETECTION_ENABLED": "true",
        "CV_WEIGHTS_DIR": str(tmp_path / "weights"),
        "CV_CAMERAS": "[]",
        "CV_AIS_ENABLED": "false",
    }
    env.update(overrides)
    return env


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    # Wipe every CV_/KAFKA_/KEY_/KEYCLOAK_ var so tests are hermetic.
    for key in list(os.environ):
        if key.startswith(("CV_", "KAFKA_", "KEY_DIRECTORY", "KEYCLOAK_")):
            monkeypatch.delenv(key, raising=False)


def test_boot_ok_minimal(tmp_path, monkeypatch):
    for k, v in make_env(tmp_path).items():
        monkeypatch.setenv(k, v)
    config = load_config()
    assert config.producer == "blueeconomy-cv-service"
    assert config.sink == "file"


@pytest.mark.parametrize("bad", ["changeme", "placeholder", "secret", "dev", "test", ""])
def test_placeholder_secret_refused(tmp_path, monkeypatch, bad):
    env = make_env(tmp_path, CV_SIGNING_KEY=bad)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(BootError, match="placeholder|missing|base64url"):
        load_config()


def test_all_zeros_seed_refused(tmp_path, monkeypatch):
    zero = base64.urlsafe_b64encode(b"\x00" * 32).rstrip(b"=").decode()
    env = make_env(tmp_path, CV_SIGNING_KEY=zero)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(BootError, match="all-zeros"):
        load_config()


def test_weights_required_when_detection_enabled(tmp_path, monkeypatch):
    cameras = json.dumps([{"id": "cam-1", "rtsp": "rtsp://x/1", "role": "vessel"}])
    env = make_env(tmp_path, CV_CAMERAS=cameras)
    (tmp_path / "weights").mkdir()
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(Exception, match="WEIGHTS_REQUIRED"):
        load_config()


def test_empty_weights_file_refused(tmp_path, monkeypatch):
    cameras = json.dumps([{"id": "cam-1", "rtsp": "rtsp://x/1", "role": "vessel"}])
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "yolox-s-int8.onnx").write_bytes(b"")
    env = make_env(tmp_path, CV_CAMERAS=cameras)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(Exception, match="WEIGHTS_REQUIRED"):
        load_config()


def test_weights_sha256_mismatch_refused(tmp_path, monkeypatch):
    cameras = json.dumps([{"id": "cam-1", "rtsp": "rtsp://x/1", "role": "vessel"}])
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "yolox-s-int8.onnx").write_bytes(b"fake-weights")
    (weights / "yolox-s-int8.onnx.sha256").write_text("0" * 64 + "  x")
    env = make_env(tmp_path, CV_CAMERAS=cameras)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(Exception, match="SHA256 mismatch"):
        load_config()


def test_kafka_sink_requires_bootstrap(tmp_path, monkeypatch):
    env = make_env(tmp_path, CV_SINK="kafka", CV_SPOOL_FILE="")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(BootError, match="KAFKA_BOOTSTRAP_SERVERS"):
        load_config()


def test_bad_calibration_refused(tmp_path, monkeypatch):
    cal = tmp_path / "bad.json"
    cal.write_text('{"camera_id": "cam-1", "reference": {"lat": 6.4, "lon": 3.4}, "control_points": []}')
    cameras = json.dumps(
        [{"id": "cam-1", "rtsp": "rtsp://x/1", "role": "vessel",
          "calibration": str(cal)}]
    )
    env = make_env(tmp_path, CV_CAMERAS=cameras, CV_DETECTION_ENABLED="false")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(BootError, match="calibration load failed"):
        load_config()


def test_ais_requires_key_directory(tmp_path, monkeypatch):
    env = make_env(tmp_path, CV_AIS_ENABLED="true")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(BootError, match="KEY_DIRECTORY_PATH"):
        load_config()
