"""AIS position feed consumer.

Consumes ``geo.vessel-position.v1`` envelopes from the platform geo-service
Kafka feed (blueeconomy-contracts, envelope v1.0). Every envelope is verified
with the fail-closed algorithm of envelope-signature.md §4 before unpacking;
rejected envelopes are counted and never admitted. No SaaS AIS source is
used.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass

from ..envelope import SignatureError, envelope_resource, verify_envelope
from .associate import AisTarget

log = logging.getLogger(__name__)

GEO_VESSEL_POSITION_TOPIC = "geo.vessel-position.v1"


@dataclass
class AisTable:
    """Thread-safe latest-position table with TTL."""

    ttl_s: float = 120.0

    def __post_init__(self):
        self._lock = threading.Lock()
        self._targets: dict[str, AisTarget] = {}

    def upsert(self, target: AisTarget) -> None:
        with self._lock:
            existing = self._targets.get(target.mmsi)
            if existing is None or target.timestamp_epoch >= existing.timestamp_epoch:
                self._targets[target.mmsi] = target

    def snapshot(self, now_epoch: float | None = None) -> list[AisTarget]:
        now = now_epoch if now_epoch is not None else time.time()
        with self._lock:
            return [
                t for t in self._targets.values() if now - t.timestamp_epoch <= self.ttl_s
            ]

    def name_lexicon(self) -> list[str]:
        with self._lock:
            return sorted({t.ship_name for t in self._targets.values() if t.ship_name})


class AisPositionConsumer:
    """Background Kafka consumer for geo.vessel-position.v1."""

    def __init__(
        self,
        bootstrap_servers: str,
        key_directory,
        table: AisTable,
        ref_lat: float,
        ref_lon: float,
        group_id: str = "blueeconomy-cv-service",
    ):
        self._bootstrap = bootstrap_servers
        self._key_directory = key_directory
        self._table = table
        self._ref_lat = ref_lat
        self._ref_lon = ref_lon
        self._group_id = group_id
        self.rejected_count = 0
        self.consumed_count = 0
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def handle_envelope(self, envelope: dict) -> bool:
        """Verify + admit one envelope. Returns False (and counts) on any
        rejection. Rejection is terminal — no retry or unsigned admission."""
        try:
            verify_envelope(envelope, self._key_directory)
            if envelope.get("eventType") != GEO_VESSEL_POSITION_TOPIC:
                raise ValueError("unexpected eventType")
            resource = envelope_resource(envelope)
            if not resource.get("@type", "").endswith("VesselPositionReported"):
                raise ValueError(f"unrecognised type_url {resource.get('@type')!r}")
            mmsi = resource.get("mmsi") or ""
            if not (mmsi.isdigit() and len(mmsi) == 9):
                raise ValueError("mmsi must be exactly 9 decimal digits")
            target = AisTarget.from_latlon(
                mmsi=mmsi,
                lat=resource["latitudeMicros"] / 1e6,
                lon=resource["longitudeMicros"] / 1e6,
                timestamp_epoch=_parse_epoch(resource.get("observedAt") or envelope["occurredAt"]),
                ref_lat=self._ref_lat,
                ref_lon=self._ref_lon,
                ship_name=resource.get("shipName") or None,
                speed_over_ground_kn=(
                    resource.get("speedOverGroundMilliknots", 0) / 1000.0 or None
                ),
                course_over_ground_deg=(
                    resource.get("courseOverGroundMillidegrees", 0) / 1000.0 or None
                ),
            )
        except SignatureError as exc:
            self.rejected_count += 1
            log.warning("AIS envelope rejected: %s", exc.reason_code)
            return False
        except (ValueError, KeyError, TypeError) as exc:
            self.rejected_count += 1
            log.warning("AIS envelope malformed: %s", exc)
            return False
        self._table.upsert(target)
        self.consumed_count += 1
        return True

    def run_forever(self) -> None:
        from kafka import KafkaConsumer

        consumer = KafkaConsumer(
            GEO_VESSEL_POSITION_TOPIC,
            bootstrap_servers=self._bootstrap.split(","),
            group_id=self._group_id,
            value_deserializer=lambda b: json.loads(b.decode("utf-8")),
            enable_auto_commit=True,
        )
        log.info("AIS consumer subscribed to %s", GEO_VESSEL_POSITION_TOPIC)
        try:
            for message in consumer:
                if self._stop.is_set():
                    break
                if isinstance(message.value, dict):
                    self.handle_envelope(message.value)
        finally:
            consumer.close()


def _parse_epoch(iso: str) -> float:
    from datetime import datetime, timezone

    text = iso.replace("Z", "+00:00")
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()
