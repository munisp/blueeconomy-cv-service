"""Kafka frame consumer -> detection producer worker.

Consumes frame events from ``CV_INPUT_TOPIC``, runs the YOLOX-s detector,
and produces signed envelope v1.0 events:

- one ``cv.vessel-detection.v1`` event per vessel detection;
- one ``cv.dark-vessel.v1`` event per detection additionally classified as
  dark by AIS-gap correlation (only when an AIS picture was supplied — see
  frames.py).

Offsets are committed only after the produced events have been handed to the
Kafka producer and flushed. Records that fail validation are logged and
skipped (offset committed) — poison frames must not stall the partition; a
dead-letter topic is platform infrastructure outside this repo. Detection
inference errors are never converted into fabricated output.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Protocol

from cvservice.config import (
    EVENT_DARK_VESSEL,
    EVENT_VESSEL_DETECTION,
    TOPIC_DARK_VESSEL,
    TOPIC_VESSEL_DETECTION,
    Settings,
)
from cvservice.crypto.eddsa import SigningKey
from cvservice.detector import VesselDetector
from cvservice.envelope import build_envelope, sign_envelope
from cvservice.errors import CVServiceError
from cvservice.frames import FrameEvent, correlate_ais, frame_sha256, parse_frame_event

log = logging.getLogger("cvservice.worker")


class Producer(Protocol):
    """Minimal producer surface (kafka-python KafkaProducer satisfies it)."""

    def send(self, topic: str, value: bytes) -> Any: ...

    def flush(self) -> Any: ...


def events_for_frame(
    frame: FrameEvent,
    detector: VesselDetector,
    settings: Settings,
    signing_key: SigningKey,
) -> list[tuple[str, dict[str, Any]]]:
    """Run detection on one frame and build the signed events to publish.

    Returns a list of ``(topic, signed_envelope)``. An empty list is a real
    result (no vessels in frame) — never a placeholder."""
    detections = detector.detect(frame.image)
    if not detections:
        return []
    mmsi, is_dark = correlate_ais(frame, settings.dark_ais_radius_meters)
    digest = frame_sha256(frame.image)
    out: list[tuple[str, dict[str, Any]]] = []
    for index, det in enumerate(detections):
        track_id = f"{frame.frame_id}-{index}"
        base = {
            "cameraId": frame.camera_id,
            "trackId": track_id,
            "confidence": round(det.confidence, 6),
            "frameSha256": digest,
            "modelVersion": settings.model_version,
            "latitudeMicros": frame.latitude_micros,
            "longitudeMicros": frame.longitude_micros,
        }
        vessel_resource = {
            **base,
            "vesselClass": det.vessel_class,
            "bboxXyxy": [round(v, 3) for v in det.bbox_xyxy],
            "mmsi": mmsi,
        }
        vessel_envelope = sign_envelope(
            build_envelope(
                event_type=EVENT_VESSEL_DETECTION,
                resource=vessel_resource,
                producer=settings.producer,
                classification=settings.classification,
                principal_id=settings.principal_id,
                principal_role=settings.principal_role,
                correlation_id=frame.frame_id,
            ),
            signing_key,
        )
        out.append((TOPIC_VESSEL_DETECTION, vessel_envelope))
        if is_dark:
            dark_resource = {
                k: base[k]
                for k in (
                    "cameraId",
                    "trackId",
                    "confidence",
                    "latitudeMicros",
                    "longitudeMicros",
                    "frameSha256",
                    "modelVersion",
                )
            }
            dark_envelope = sign_envelope(
                build_envelope(
                    event_type=EVENT_DARK_VESSEL,
                    resource=dark_resource,
                    producer=settings.producer,
                    classification=settings.classification,
                    principal_id=settings.principal_id,
                    principal_role=settings.principal_role,
                    correlation_id=frame.frame_id,
                ),
                signing_key,
            )
            out.append((TOPIC_DARK_VESSEL, dark_envelope))
    return out


class FrameWorker:
    """Poll/process loop, decoupled from the concrete Kafka clients for
    testability. Production wiring lives in ``run_worker``."""

    def __init__(
        self,
        settings: Settings,
        detector: VesselDetector,
        signing_key: SigningKey,
        producer: Producer,
    ) -> None:
        self._settings = settings
        self._detector = detector
        self._signing_key = signing_key
        self._producer = producer

    def process_record(self, raw: bytes) -> int:
        """Process one input record; returns the number of events produced.

        Raises CVServiceError(CV_FRAME_INVALID) on malformed records; the
        caller commits those offsets to keep the partition moving."""
        frame = parse_frame_event(raw)
        events = events_for_frame(frame, self._detector, self._settings, self._signing_key)
        for topic, envelope in events:
            self._producer.send(topic, json.dumps(envelope).encode("utf-8"))
        if events:
            self._producer.flush()
        log.info(
            "frame %s (camera %s): %d events produced",
            frame.frame_id, frame.camera_id, len(events),
        )
        return len(events)


def run_worker(
    settings: Settings,
    detector: VesselDetector,
    signing_key: SigningKey,
    stop: Any = None,
) -> None:
    """Production Kafka loop (kafka-python). Blocks until ``stop`` is set
    (threading.Event) or the consumer errors."""
    from kafka import KafkaConsumer, KafkaProducer

    producer: Producer = KafkaProducer(
        bootstrap_servers=settings.kafka_bootstrap_servers.split(","),
        acks="all",
        enable_idempotence=True,
    )
    consumer = KafkaConsumer(
        settings.input_topic,
        bootstrap_servers=settings.kafka_bootstrap_servers.split(","),
        group_id=settings.consumer_group,
        enable_auto_commit=False,
        consumer_timeout_ms=1000,
    )
    worker = FrameWorker(settings, detector, signing_key, producer)
    log.info("cv worker consuming %s", settings.input_topic)
    try:
        while stop is None or not stop.is_set():
            for record in consumer:
                if stop is not None and stop.is_set():
                    break
                try:
                    worker.process_record(record.value)
                except CVServiceError as exc:
                    log.error("rejected frame offset %s: %s", record.offset, exc)
                consumer.commit()
    finally:
        consumer.close()
        producer.close()
