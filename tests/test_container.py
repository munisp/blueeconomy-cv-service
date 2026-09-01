"""Container-code OCR pipeline tests (cv.container-code.v1 producer —
phase 11 remediation of the dead cross-repo contract with singlewindow's
cvContainerConsumer).

Covers: ISO 6346 check-digit validation against known-good/known-bad codes,
normalization, OCR token extraction, status semantics (confirmed vs
needs-review), the signed envelope resource shape the singlewindow consumer
expects, zero-events-on-no-code honesty, and poison-frame rejection.

Kafka, rapidocr and any real model are never touched: the OCR engine is a
test-only fake returning scripted tokens.
"""

from __future__ import annotations

import base64
import json

import pytest

from cvservice.config import Settings
from cvservice.container import (
    ContainerCodeRead,
    OcrToken,
    extract_container_reads,
    iso6346_check_digit_valid,
    normalize_container_code,
)
from cvservice.container_worker import ContainerCodeWorker
from cvservice.crypto.jcs import canonicalize_bytes
from cvservice.errors import CV_FRAME_INVALID, CVServiceError
from conftest import TEST_KID, blank_frame, jpeg_b64


class FakeOcr:
    """Test-only OCR engine returning scripted tokens."""

    def __init__(self, tokens: list[OcrToken]) -> None:
        self._tokens = tokens

    def read(self, image) -> list[OcrToken]:
        return self._tokens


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
        container_ocr_enabled=True,
    )


def _record(**overrides) -> bytes:
    doc = {
        "frameId": "frm-gate-1",
        "cameraId": "cam-gate-01",
        "capturedAt": "2025-01-01T00:00:00Z",
        "imageB64": jpeg_b64(blank_frame()),
    }
    doc.update(overrides)
    return json.dumps(doc).encode()


# ── ISO 6346 check digit ─────────────────────────────────────────────────────

# Valid codes (check digit computed per ISO 6346 by this module, verified
# against the spec's worked example CSQU3054383).
@pytest.mark.parametrize("code", ["CSQU3054383", "TCLU7820170", "MSKU6057945"])
def test_check_digit_valid_codes(code):
    assert iso6346_check_digit_valid(code) is True


@pytest.mark.parametrize("code", ["CSQU3054384", "TCLU7820179", "MSKU6057942"])
def test_check_digit_invalid_codes(code):
    assert iso6346_check_digit_valid(code) is False


def test_check_digit_malformed_never_raises():
    assert iso6346_check_digit_valid("") is False
    assert iso6346_check_digit_valid("CSQU305438") is False  # too short
    assert iso6346_check_digit_valid("CSQ13054383") is False  # bad category letter
    assert iso6346_check_digit_valid("CSQU305438X") is False  # non-digit check


def test_normalize():
    assert normalize_container_code("csqu 305 438-3") == "CSQU3054383"
    assert normalize_container_code("CSQ-U3054383") == "CSQU3054383"


# ── extraction ───────────────────────────────────────────────────────────────

def test_extract_reads_dedupes_and_keeps_best_confidence():
    tokens = [
        OcrToken("CSQU3054383", 0.72),
        OcrToken("hello world", 0.99),
        OcrToken("CSQU3054383", 0.91),
    ]
    reads = extract_container_reads(tokens)
    assert len(reads) == 1
    assert reads[0].code == "CSQU3054383"
    assert reads[0].confidence == 0.91
    assert reads[0].check_digit_valid is True
    assert reads[0].status == "confirmed"


def test_extract_reads_no_code_is_empty_never_fabricated():
    assert extract_container_reads([OcrToken("no container here", 0.9)]) == []
    assert extract_container_reads([]) == []


def test_status_semantics():
    assert ContainerCodeRead("CSQU3054383", 0.95, True).status == "confirmed"
    assert ContainerCodeRead("CSQU3054383", 0.5, True).status == "needs-review"
    assert ContainerCodeRead("CSQU3054384", 0.99, False).status == "needs-review"


# ── worker: frame -> signed cv.container-code.v1 events ─────────────────────

def _verify_envelope(envelope: dict, signing_key) -> dict:
    """Verify the JWS over the JCS canonical payload; return the resource."""
    jws = envelope["provenance"]["signature"]
    header_b64, body_b64, _sig = jws.split(".")
    header = json.loads(base64.urlsafe_b64decode(header_b64 + "=="))
    assert header == {"alg": "EdDSA", "kid": TEST_KID}
    prov = {k: v for k, v in envelope["provenance"].items() if k != "signature"}
    expected = base64.urlsafe_b64encode(
        canonicalize_bytes({**envelope, "provenance": prov})
    ).rstrip(b"=").decode("ascii")
    assert body_b64 == expected
    return envelope["fhir"]["entry"][0]["resource"]


def test_worker_produces_signed_container_code_event(signing_key):
    ocr = FakeOcr([OcrToken("CSQU3054383", 0.93)])
    producer = FakeProducer()
    worker = ContainerCodeWorker(_settings(), ocr, signing_key, producer)
    count = worker.process_record(_record())
    assert count == 1
    topic, payload = producer.sent[0]
    assert topic == "cv.container-code.v1"
    envelope = json.loads(payload)
    assert envelope["eventType"] == "cv.container-code.v1"
    assert envelope["envelopeVersion"] == "1.0"
    assert envelope["producer"] == "blueeconomy-cv-service"
    assert envelope["correlationId"] == "frm-gate-1"
    resource = _verify_envelope(envelope, signing_key)
    # Exactly the fields the singlewindow consumer projects:
    assert resource["@type"] == "type.googleapis.com/blueeconomy.cv.v1.ContainerCodeRead"
    assert resource["cameraId"] == "cam-gate-01"
    assert resource["code"] == "CSQU3054383"
    assert resource["status"] == "confirmed"
    assert resource["confidence"] == 0.93
    assert resource["checkDigitValid"] is True
    assert resource["modelVersion"] == "rapidocr-onnxruntime"
    assert len(resource["frameSha256"]) == 64
    assert producer.flushed == 1


def test_worker_emits_bad_check_digit_read_honestly(signing_key):
    ocr = FakeOcr([OcrToken("CSQU3054384", 0.93)])  # invalid check digit
    producer = FakeProducer()
    worker = ContainerCodeWorker(_settings(), ocr, signing_key, producer)
    count = worker.process_record(_record())
    assert count == 1
    resource = json.loads(producer.sent[0][1])["fhir"]["entry"][0]["resource"]
    assert resource["checkDigitValid"] is False
    assert resource["status"] == "needs-review"


def test_worker_no_code_produces_zero_events(signing_key):
    ocr = FakeOcr([OcrToken("blank gate", 0.5)])
    producer = FakeProducer()
    worker = ContainerCodeWorker(_settings(), ocr, signing_key, producer)
    assert worker.process_record(_record()) == 0
    assert producer.sent == []
    assert producer.flushed == 0


def test_worker_rejects_poison_frame(signing_key):
    worker = ContainerCodeWorker(_settings(), FakeOcr([]), signing_key, FakeProducer())
    with pytest.raises(CVServiceError) as exc_info:
        worker.process_record(b"not json")
    assert exc_info.value.code == CV_FRAME_INVALID


def test_worker_multiple_distinct_codes(signing_key):
    ocr = FakeOcr([OcrToken("CSQU3054383", 0.9), OcrToken("TCLU7820170", 0.6)])
    producer = FakeProducer()
    worker = ContainerCodeWorker(_settings(), ocr, signing_key, producer)
    count = worker.process_record(_record())
    assert count == 2
    codes = {
        json.loads(p)["fhir"]["entry"][0]["resource"]["code"] for _t, p in producer.sent
    }
    assert codes == {"CSQU3054383", "TCLU7820170"}
    statuses = [
        json.loads(p)["fhir"]["entry"][0]["resource"]["status"] for _t, p in producer.sent
    ]
    assert sorted(statuses) == ["confirmed", "needs-review"]
