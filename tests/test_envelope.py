"""Envelope v1.0 build/sign round-trip per the fleet envelope-signature
scheme (FHIR R4 message Bundle wrap, JWS-EdDSA over RFC 8785 JCS)."""

from __future__ import annotations

import pytest

from cvservice.crypto.eddsa import KeyDirectory, jws_verify
from cvservice.crypto.jcs import canonicalize, canonicalize_bytes
from cvservice.envelope import EnvelopeError, build_envelope, sign_envelope


@pytest.fixture(scope="module")
def directory(signing_key) -> KeyDirectory:
    return KeyDirectory({signing_key.kid: signing_key.public_key})


def test_jcs_vectors():
    assert canonicalize({"b": 1, "a": 2}) == '{"a":2,"b":1}'
    assert canonicalize([1, "x", None, True]) == '[1,"x",null,true]'
    assert canonicalize({"s": 'q"\\'}) == '{"s":"q\\"\\\\"}'


def _verify_signed_envelope(envelope: dict, directory: KeyDirectory) -> None:
    """Mirror of the maritime-intelligence cv-consumer verification path."""
    assert envelope["envelopeVersion"] == "1.0"
    fhir = envelope["fhir"]
    assert fhir["resourceType"] == "Bundle" and fhir["type"] == "message"
    assert len(fhir["entry"]) == 1
    unsigned = {
        **envelope,
        "provenance": {
            k: v for k, v in envelope["provenance"].items() if k != "signature"
        },
    }
    jws_verify(
        envelope["provenance"]["signature"],
        directory,
        expected_payload=canonicalize_bytes(unsigned),
    )


def test_vessel_detection_envelope_round_trip(signing_key, directory):
    resource = {
        "cameraId": "cam-01",
        "trackId": "frm-1-0",
        "vesselClass": "boat",
        "confidence": 0.81,
        "bboxXyxy": [1.0, 2.0, 3.0, 4.0],
        "frameSha256": "ab" * 32,
        "modelVersion": "yolox-s-onnx",
        "mmsi": "657123000",
        "latitudeMicros": 6450000,
        "longitudeMicros": 3310000,
    }
    envelope = sign_envelope(
        build_envelope(
            event_type="cv.vessel-detection.v1",
            resource=resource,
            producer="blueeconomy-cv-service",
            classification="RESTRICTED",
            principal_id="blueeconomy-cv-service",
            principal_role="cv-service",
        ),
        signing_key,
    )
    assert envelope["eventType"] == "cv.vessel-detection.v1"
    entry_resource = envelope["fhir"]["entry"][0]["resource"]
    assert entry_resource["@type"] == "type.googleapis.com/blueeconomy.cv.v1.VesselDetected"
    _verify_signed_envelope(envelope, directory)


def test_dark_vessel_envelope_round_trip(signing_key, directory):
    envelope = sign_envelope(
        build_envelope(
            event_type="cv.dark-vessel.v1",
            resource={
                "cameraId": "cam-01",
                "trackId": "frm-1-0",
                "confidence": 0.81,
                "latitudeMicros": 6450000,
                "longitudeMicros": 3310000,
                "frameSha256": "cd" * 32,
                "modelVersion": "yolox-s-onnx",
            },
            producer="blueeconomy-cv-service",
            classification="RESTRICTED",
            principal_id="blueeconomy-cv-service",
            principal_role="cv-service",
        ),
        signing_key,
    )
    entry_resource = envelope["fhir"]["entry"][0]["resource"]
    assert entry_resource["@type"] == "type.googleapis.com/blueeconomy.cv.v1.DarkVesselObserved"
    _verify_signed_envelope(envelope, directory)


def test_unknown_event_type_rejected():
    with pytest.raises(EnvelopeError):
        build_envelope(
            event_type="cv.not-a-thing.v1",
            resource={},
            producer="p",
            classification="INTERNAL",
            principal_id="p",
            principal_role="r",
        )


def test_tampered_envelope_fails_verification(signing_key, directory):
    envelope = sign_envelope(
        build_envelope(
            event_type="cv.vessel-detection.v1",
            resource={"cameraId": "cam-01"},
            producer="p",
            classification="INTERNAL",
            principal_id="p",
            principal_role="r",
        ),
        signing_key,
    )
    envelope["classification"] = "PUBLIC"  # widen visibility after signing
    from cvservice.crypto.eddsa import JwsError

    with pytest.raises(JwsError):
        _verify_signed_envelope(envelope, directory)


def test_permissive_key_file_refused_in_production(tmp_path, monkeypatch):
    import os

    from cvservice.crypto.eddsa import JwsError, generate_pkcs8_pem, load_signing_key

    monkeypatch.setenv("ENV", "production")
    monkeypatch.setenv("CV_ALLOW_PERMISSIVE_KEY_FILE", "1")
    p = tmp_path / "key.pem"
    p.write_bytes(generate_pkcs8_pem())
    with pytest.raises(JwsError) as exc:
        load_signing_key(str(p), "kid-0")
    assert exc.value.reason == "permissive-key-file-refused"
    # Non-production keeps the development escape hatch working.
    monkeypatch.setenv("ENV", "development")
    os.chmod(p, 0o600)
    key = load_signing_key(str(p), "kid-0")
    assert key.kid == "kid-0"
