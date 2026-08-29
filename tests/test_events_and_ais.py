"""Signed event emission (file sink) + AIS consumer verification tests."""

import json
import os

import numpy as np
import pytest

from cvservice.config import ServiceConfig, load_config
from cvservice.envelope import (
    SigningKey,
    build_envelope,
    load_key_directory,
    sign_envelope,
)
from cvservice.events import EventEmitter, frame_hash
from cvservice.fusion.ais_consumer import AisPositionConsumer, AisTable
from cvservice.sink import build_sink


@pytest.fixture
def service(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith(("CV_", "KAFKA_", "KEY_DIRECTORY", "KEYCLOAK_")):
            monkeypatch.delenv(key, raising=False)
    key = SigningKey.generate("blueeconomy-cv-service", 0)
    monkeypatch.setenv("CV_SIGNING_KEY", key.seed_b64())
    # Explicit non-production profile: the file spool is refused in production.
    monkeypatch.setenv("CV_ENV", "development")
    monkeypatch.setenv("CV_SINK", "file")
    monkeypatch.setenv("CV_SPOOL_FILE", str(tmp_path / "spool.jsonl"))
    monkeypatch.setenv("CV_CAMERAS", "[]")
    monkeypatch.setenv("CV_AIS_ENABLED", "false")
    config = load_config()
    sink = build_sink("file", kafka_bootstrap=None, spool_file=config.spool_file)
    return config, sink, key


def read_spool(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


class TestEventEmission:
    def test_vessel_detection_signed_and_spooled(self, service):
        config, sink, key = service
        emitter = EventEmitter(config, sink)
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        emitter.vessel_detection(
            camera_id="cam-1", track_id=7, class_name="container",
            confidence=0.91, bbox_xyxy=[1, 2, 3, 4],
            frame_sha256=frame_hash(frame), model_version="m@abc",
            mmsi="657210300", association_status="matched",
            latitude=6.45, longitude=3.40,
        )
        sink.flush()
        records = read_spool(config.spool_file)
        assert len(records) == 1
        rec = records[0]
        assert rec["topic"] == "cv.vessel-detection.v1"
        env = rec["envelope"]
        assert env["eventType"] == "cv.vessel-detection.v1"
        sig = env["provenance"]["signature"]
        assert len(sig.split(".")) == 3
        res = env["fhir"]["entry"][0]["resource"]
        assert res["@type"].endswith("VesselDetected")
        assert res["modelVersion"] == "m@abc"
        assert res["frameSha256"] == frame_hash(frame)
        assert res["latitudeMicros"] == 6_450_000

    def test_container_code_confirm_requires_check_digit(self, service):
        config, sink, _ = service
        emitter = EventEmitter(config, sink)
        with pytest.raises(ValueError, match="check digit"):
            emitter.container_code(
                camera_id="gate-1", code="CSQU3054380", status="confirmed",
                confidence=0.9, frame_sha256="x", model_version="m",
                check_digit_valid=False,
            )

    def test_dark_vessel_restricted_classification(self, service):
        config, sink, _ = service
        emitter = EventEmitter(config, sink)
        emitter.dark_vessel(
            camera_id="cam-1", track_id=3, confidence=0.8,
            latitude=6.45, longitude=3.40, frame_sha256="x", model_version="m",
        )
        env = read_spool(config.spool_file)[0]["envelope"]
        assert env["classification"] == "RESTRICTED"


class TestAisConsumerVerification:
    def make_geo_envelope(self, geo_key):
        return build_envelope(
            event_type="geo.vessel-position.v1",
            resource_type="VesselPositionReported",
            resource={
                "positionReportId": "pos-1",
                "mmsi": "657210300",
                "sourceClass": "AIS",
                "latitudeMicros": 6_450_000,
                "longitudeMicros": 3_400_000,
                "speedOverGroundMilliknots": 8400,
                "observedAt": "2025-03-02T09:14:21Z",
                "shipName": "SAMPLE TRADER ONE",
                "classification": "PUBLIC",
            },
            producer="blueeconomy-geo-ingestion",
            principal_id="p",
            principal_role="geo-producer",
        )

    def test_valid_envelope_admitted(self, tmp_path):
        geo_key = SigningKey.generate("blueeconomy-geo-ingestion", 0)
        directory_file = tmp_path / "keys.json"
        directory_file.write_text(json.dumps({geo_key.kid: geo_key.public_key_b64()}))
        directory = load_key_directory(str(directory_file))
        table = AisTable()
        consumer = AisPositionConsumer("unused:9092", directory, table, 6.45, 3.40)
        envelope = sign_envelope(self.make_geo_envelope(geo_key), geo_key)
        assert consumer.handle_envelope(envelope)
        # Envelope observedAt is 2025-03-02T09:14:21Z; snapshot at that time.
        from cvservice.fusion.ais_consumer import _parse_epoch

        targets = table.snapshot(now_epoch=_parse_epoch("2025-03-02T09:14:21Z"))
        assert len(targets) == 1
        assert targets[0].mmsi == "657210300"
        assert targets[0].ship_name == "SAMPLE TRADER ONE"
        assert "SAMPLE TRADER ONE" in table.name_lexicon()

    def test_forged_envelope_rejected_terminally(self, tmp_path):
        geo_key, attacker = (
            SigningKey.generate("blueeconomy-geo-ingestion", 0),
            SigningKey.generate("blueeconomy-geo-ingestion", 0),
        )
        directory_file = tmp_path / "keys.json"
        directory_file.write_text(json.dumps({geo_key.kid: geo_key.public_key_b64()}))
        directory = load_key_directory(str(directory_file))
        table = AisTable()
        consumer = AisPositionConsumer("unused:9092", directory, table, 6.45, 3.40)
        forged = sign_envelope(self.make_geo_envelope(attacker), attacker)
        # same kid prefix, wrong key material -> invalid-signature
        assert not consumer.handle_envelope(forged)
        assert consumer.rejected_count == 1
        assert table.snapshot() == []

    def test_unknown_producer_kid_rejected(self, tmp_path):
        geo_key = SigningKey.generate("blueeconomy-geo-ingestion", 0)
        rogue = SigningKey.generate("rogue-producer", 0)
        directory_file = tmp_path / "keys.json"
        directory_file.write_text(json.dumps({geo_key.kid: geo_key.public_key_b64()}))
        directory = load_key_directory(str(directory_file))
        consumer = AisPositionConsumer("unused:9092", directory, AisTable(), 6.45, 3.40)
        forged = sign_envelope(self.make_geo_envelope(rogue), rogue)
        assert not consumer.handle_envelope(forged)
