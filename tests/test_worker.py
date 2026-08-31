"""Worker behaviour: frame -> signed events, AIS-gap dark-vessel logic,
fail-closed record rejection. Kafka and onnxruntime are replaced by
test-only fakes; no real model or broker is touched."""

from __future__ import annotations

import json

import numpy as np
import pytest

from cvservice.config import Settings
from cvservice.detector import VesselDetector
from cvservice.errors import CV_FRAME_INVALID, CVServiceError
from cvservice.worker import FrameWorker
from conftest import FakeSession, blank_frame, boat_proposal, jpeg_b64

LAT, LON = 6_450_000, 3_310_000


class FakeProducer:
    def __init__(self) -> None:
        self.sent: list[tuple[str, bytes]] = []
        self.flushed = 0

    def send(self, topic: str, value: bytes):
        self.sent.append((topic, value))

    def flush(self):
        self.flushed += 1


def _settings() -> Settings:
    return Settings(
        model_path="/unused-in-tests.onnx",
        kafka_bootstrap_servers="kafka:9092",
        signing_key_path="/unused-in-tests.pem",
    )


def _worker(signing_key, proposals: np.ndarray) -> tuple[FrameWorker, FakeProducer]:
    detector = VesselDetector(
        "/unused-in-tests.onnx",
        session_factory=lambda _path: FakeSession(proposals),
    )
    producer = FakeProducer()
    return FrameWorker(_settings(), detector, signing_key, producer), producer


def _record(**overrides) -> bytes:
    doc = {
        "frameId": "frm-1",
        "cameraId": "cam-apapa-01",
        "capturedAt": "2025-01-01T00:00:00Z",
        "imageB64": jpeg_b64(blank_frame()),
        "latitudeMicros": LAT,
        "longitudeMicros": LON,
    }
    doc.update(overrides)
    return json.dumps(doc).encode()


def test_vessel_detection_event_produced(signing_key):
    worker, producer = _worker(signing_key, np.stack([boat_proposal(320, 240, 100, 50)]))
    # AIS context supplied with a near contact -> correlated, not dark.
    near = {"mmsi": "657123000", "latitudeMicros": LAT + 10, "longitudeMicros": LON + 10}
    count = worker.process_record(_record(aisContacts=[near]))
    assert count == 1
    topic, payload = producer.sent[0]
    assert topic == "cv.vessel-detection.v1"
    envelope = json.loads(payload)
    assert envelope["eventType"] == "cv.vessel-detection.v1"
    assert envelope["producer"] == "blueeconomy-cv-service"
    assert envelope["provenance"]["signature"]
    resource = envelope["fhir"]["entry"][0]["resource"]
    assert resource["vesselClass"] == "boat"
    assert resource["mmsi"] == "657123000"
    assert len(resource["bboxXyxy"]) == 4
    assert len(resource["frameSha256"]) == 64
    assert producer.flushed == 1


def test_dark_vessel_emitted_on_ais_gap(signing_key):
    worker, producer = _worker(signing_key, np.stack([boat_proposal(320, 240, 100, 50)]))
    # AIS picture supplied (empty list) with a frame position -> gap -> dark.
    count = worker.process_record(_record(aisContacts=[]))
    assert count == 2
    topics = [t for t, _ in producer.sent]
    assert topics == ["cv.vessel-detection.v1", "cv.dark-vessel.v1"]
    dark = json.loads(producer.sent[1][1])
    resource = dark["fhir"]["entry"][0]["resource"]
    assert resource["cameraId"] == "cam-apapa-01"
    assert resource["modelVersion"] == "yolox-s-onnx"
    vessel = json.loads(producer.sent[0][1])
    assert vessel["fhir"]["entry"][0]["resource"]["mmsi"] == ""


def test_no_dark_signal_without_ais_context(signing_key):
    """Fail-closed: absent aisContacts key means no dark-vessel judgement."""
    worker, producer = _worker(signing_key, np.stack([boat_proposal(320, 240, 100, 50)]))
    count = worker.process_record(_record())
    assert count == 1
    assert producer.sent[0][0] == "cv.vessel-detection.v1"


def test_no_dark_signal_without_frame_position(signing_key):
    worker, producer = _worker(signing_key, np.stack([boat_proposal(320, 240, 100, 50)]))
    count = worker.process_record(_record(latitudeMicros=0, longitudeMicros=0, aisContacts=[]))
    assert count == 1
    assert producer.sent[0][0] == "cv.vessel-detection.v1"


def test_far_ais_contact_is_dark(signing_key):
    worker, producer = _worker(signing_key, np.stack([boat_proposal(320, 240, 100, 50)]))
    far = {"mmsi": "657999000", "latitudeMicros": LAT + 100_000, "longitudeMicros": LON}
    count = worker.process_record(_record(aisContacts=[far]))
    assert count == 2
    assert producer.sent[1][0] == "cv.dark-vessel.v1"


def test_no_detections_no_events(signing_key):
    worker, producer = _worker(signing_key, np.zeros((0, 85), dtype=np.float32))
    assert worker.process_record(_record()) == 0
    assert producer.sent == []


def test_malformed_record_rejected(signing_key):
    worker, _ = _worker(signing_key, np.zeros((0, 85), dtype=np.float32))
    with pytest.raises(CVServiceError) as exc:
        worker.process_record(b"not json")
    assert exc.value.code == CV_FRAME_INVALID
    with pytest.raises(CVServiceError):
        worker.process_record(json.dumps({"frameId": "x"}).encode())
    with pytest.raises(CVServiceError):
        worker.process_record(_record(imageB64="!!!not-base64!!!"))
