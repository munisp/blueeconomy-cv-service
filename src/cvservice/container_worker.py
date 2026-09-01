"""Kafka gate-frame consumer -> container-code OCR producer worker.

Consumes frame events from ``CV_CONTAINER_INPUT_TOPIC`` (default
``cv.container-frames.v1`` — same frame-event contract as ``frames.py``),
extracts ISO 6346 container codes via the configured OCR engine, and
produces one signed envelope v1.0 event per distinct code to
``cv.container-code.v1`` (TOPIC_CONTAINER_CODE).

Event resource fields — exactly the contract the singlewindow consumer
(server/cvContainerConsumer.ts) projects:

    cameraId, code (normalized 11-char ISO 6346), status
    ("confirmed" | "needs-review"), confidence, checkDigitValid,
    modelVersion, frameSha256

Offsets are committed only after produced events are flushed. Poison frames
are logged and skipped (offset committed). A frame with no decodable code
produces zero events — never a fabricated read. OCR runtime errors are
never converted into output.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from cvservice.config import (
    EVENT_CONTAINER_CODE,
    TOPIC_CONTAINER_CODE,
    Settings,
)
from cvservice.container import ContainerOcrEngine, extract_container_reads
from cvservice.crypto.eddsa import SigningKey
from cvservice.envelope import build_envelope, sign_envelope
from cvservice.errors import CVServiceError
from cvservice.frames import FrameEvent, frame_sha256, parse_frame_event
from cvservice.worker import Producer

log = logging.getLogger("cvservice.container_worker")


def events_for_container_frame(
    frame: FrameEvent,
    ocr: ContainerOcrEngine,
    settings: Settings,
    signing_key: SigningKey,
) -> list[tuple[str, dict[str, Any]]]:
    """Run container-code OCR on one frame and build the signed events to
    publish. An empty list is a real result (no code in frame)."""
    tokens = ocr.read(frame.image)
    reads = extract_container_reads(tokens)
    if not reads:
        return []
    digest = frame_sha256(frame.image)
    out: list[tuple[str, dict[str, Any]]] = []
    for read in reads:
        resource = {
            "cameraId": frame.camera_id,
            "code": read.code,
            "status": read.status,
            "confidence": round(read.confidence, 6),
            "checkDigitValid": read.check_digit_valid,
            "modelVersion": settings.container_model_version,
            "frameSha256": digest,
        }
        envelope = sign_envelope(
            build_envelope(
                event_type=EVENT_CONTAINER_CODE,
                resource=resource,
                producer=settings.producer,
                classification=settings.classification,
                principal_id=settings.principal_id,
                principal_role=settings.principal_role,
                correlation_id=frame.frame_id,
            ),
            signing_key,
        )
        out.append((TOPIC_CONTAINER_CODE, envelope))
    return out


class ContainerCodeWorker:
    """Poll/process loop, decoupled from concrete Kafka clients for
    testability. Production wiring lives in ``run_container_worker``."""

    def __init__(
        self,
        settings: Settings,
        ocr: ContainerOcrEngine,
        signing_key: SigningKey,
        producer: Producer,
    ) -> None:
        self._settings = settings
        self._ocr = ocr
        self._signing_key = signing_key
        self._producer = producer

    def process_record(self, raw: bytes) -> int:
        """Process one input record; returns the number of events produced.

        Raises CVServiceError(CV_FRAME_INVALID) on malformed records; the
        caller commits those offsets to keep the partition moving."""
        frame = parse_frame_event(raw)
        events = events_for_container_frame(
            frame, self._ocr, self._settings, self._signing_key
        )
        for topic, envelope in events:
            self._producer.send(topic, json.dumps(envelope).encode("utf-8"))
        if events:
            self._producer.flush()
        log.info(
            "container frame %s (camera %s): %d code events produced",
            frame.frame_id, frame.camera_id, len(events),
        )
        return len(events)


def run_container_worker(
    settings: Settings,
    ocr: ContainerOcrEngine,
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
        settings.container_input_topic,
        bootstrap_servers=settings.kafka_bootstrap_servers.split(","),
        group_id=settings.consumer_group,
        enable_auto_commit=False,
        consumer_timeout_ms=1000,
    )
    worker = ContainerCodeWorker(settings, ocr, signing_key, producer)
    log.info("cv container-code worker consuming %s", settings.container_input_topic)
    try:
        while stop is None or not stop.is_set():
            for record in consumer:
                if stop is not None and stop.is_set():
                    break
                try:
                    worker.process_record(record.value)
                except CVServiceError as exc:
                    log.error("rejected container frame offset %s: %s", record.offset, exc)
                consumer.commit()
    finally:
        consumer.close()
        producer.close()
