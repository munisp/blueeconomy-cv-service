"""Signed-envelope event sinks.

Two real sinks, selected by ``CV_SINK``:

- ``kafka``: KafkaProducer to the cv.*.v1 topics (default, production);
- ``file``: append-only JSONL spool for edge store-and-forward / local dev
  (a real sink, not a mock — operators replay the spool upstream).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any

from .jcs import canonicalize

log = logging.getLogger(__name__)


class EventSink:
    def send(self, topic: str, envelope: dict[str, Any]) -> None:
        raise NotImplementedError

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


class KafkaEventSink(EventSink):
    def __init__(self, bootstrap_servers: str):
        from kafka import KafkaProducer

        self._producer = KafkaProducer(
            bootstrap_servers=bootstrap_servers.split(","),
            value_serializer=lambda env: canonicalize(env),
            key_serializer=lambda k: k.encode("utf-8") if k else None,
            acks="all",
            retries=5,
        )

    def send(self, topic: str, envelope: dict[str, Any]) -> None:
        key = str(envelope.get("eventId", ""))
        future = self._producer.send(topic, key=key, value=envelope)
        # Surface broker failures rather than dropping silently.
        future.get(timeout=30)

    def flush(self) -> None:
        self._producer.flush()

    def close(self) -> None:
        self._producer.close()


class FileEventSink(EventSink):
    """Append-only JSONL spool (store-and-forward)."""

    def __init__(self, spool_file: str):
        os.makedirs(os.path.dirname(os.path.abspath(spool_file)), exist_ok=True)
        self._fh = open(spool_file, "a", encoding="utf-8")
        self._lock = threading.Lock()
        log.info("file event sink spooling to %s", spool_file)

    def send(self, topic: str, envelope: dict[str, Any]) -> None:
        line = json.dumps({"topic": topic, "envelope": envelope}, separators=(",", ":"))
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()

    def flush(self) -> None:
        with self._lock:
            self._fh.flush()
            os.fsync(self._fh.fileno())

    def close(self) -> None:
        self.flush()
        self._fh.close()


def build_sink(sink: str, *, kafka_bootstrap: str | None, spool_file: str | None) -> EventSink:
    if sink == "kafka":
        assert kafka_bootstrap, "kafka bootstrap required"
        return KafkaEventSink(kafka_bootstrap)
    if sink == "file":
        assert spool_file, "spool file required"
        return FileEventSink(spool_file)
    raise ValueError(f"unknown sink {sink!r}")
