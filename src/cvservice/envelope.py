"""Canonical event envelope v1.0 (blueeconomy-contracts): a FHIR R4 message
Bundle wrap, signed with JWS-EdDSA over the RFC 8785 JCS canonicalization of
the envelope minus ``provenance.signature``.

Produced event types (consumed by blueeconomy-maritime-intelligence
cmd/cv-consumer, fail-closed verified there):

- ``cv.vessel-detection.v1`` -> resource ``blueeconomy.cv.v1.VesselDetected``
- ``cv.dark-vessel.v1``      -> resource ``blueeconomy.cv.v1.DarkVesselObserved``
- ``cv.container-code.v1``   -> resource ``blueeconomy.cv.v1.ContainerCodeRead``
  (consumed by singlewindow server/cvContainerConsumer.ts)
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from cvservice.crypto.eddsa import SigningKey, jws_sign
from cvservice.crypto.jcs import canonicalize_bytes

ENVELOPE_VERSION = "1.0"

# eventType -> proto Any type name carried in the resource's ``@type``.
_EVENT_RESOURCES: dict[str, str] = {
    "cv.vessel-detection.v1": "VesselDetected",
    "cv.dark-vessel.v1": "DarkVesselObserved",
    "cv.container-code.v1": "ContainerCodeRead",
}

_TYPE_BASE = "type.googleapis.com/blueeconomy.cv.v1."


class EnvelopeError(ValueError):
    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def build_envelope(
    *,
    event_type: str,
    resource: dict[str, Any],
    producer: str,
    classification: str,
    principal_id: str,
    principal_role: str,
    correlation_id: str | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    """Build an unsigned envelope v1.0 around a primary event resource."""
    if event_type not in _EVENT_RESOURCES:
        raise EnvelopeError("unknown-event-type", event_type)
    event_id = event_id or f"evt-{uuid.uuid4()}"
    resource = dict(resource)
    resource.setdefault("@type", _TYPE_BASE + _EVENT_RESOURCES[event_type])
    return {
        "envelopeVersion": ENVELOPE_VERSION,
        "eventId": event_id,
        "eventType": event_type,
        "occurredAt": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "producer": producer,
        "correlationId": correlation_id or event_id,
        "classification": classification,
        "fhir": {
            "resourceType": "Bundle",
            "type": "message",
            "bundleId": f"bdl-{uuid.uuid4()}",
            "entry": [
                {
                    "fullUrl": f"urn:uuid:{uuid.uuid4()}",
                    "resource": resource,
                }
            ],
        },
        "provenance": {
            "principalId": principal_id,
            "principalRole": principal_role,
            "ledgerCommitHash": "",
            "signature": "",
        },
    }


def _without_signature(envelope: dict[str, Any]) -> dict[str, Any]:
    prov = {k: v for k, v in envelope.get("provenance", {}).items() if k != "signature"}
    return {**envelope, "provenance": prov}


def sign_envelope(envelope: dict[str, Any], key: SigningKey) -> dict[str, Any]:
    """Attach the JWS-EdDSA provenance signature. Returns a new envelope."""
    payload = canonicalize_bytes(_without_signature(envelope))
    return {**envelope, "provenance": {**envelope["provenance"], "signature": jws_sign(key, payload)}}
