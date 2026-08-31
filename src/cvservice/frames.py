"""Input frame-event contract (topic ``CV_INPUT_TOPIC``, default
``cv.frames.v1``) and AIS-gap dark-vessel correlation.

Frame event (JSON, one camera frame per record)::

    {
      "frameId": "frm-...",
      "cameraId": "cam-apapa-01",
      "capturedAt": "2025-01-01T00:00:00Z",
      "imageB64": "<base64 JPEG/PNG frame>",
      "latitudeMicros":  6450000,        # optional camera/frame position
      "longitudeMicros": 3310000,
      "aisContacts": [                   # optional; key presence means the
        {"mmsi": "657123000",            # AIS context was consulted
         "latitudeMicros": 6450100,
         "longitudeMicros": 3310050}
      ]
    }

Dark-vessel doctrine (fail-closed): a dark-vessel signal is only emitted
when the frame event carries the ``aisContacts`` key (i.e. an AIS picture
was available for correlation) AND a confident vessel detection has no AIS
contact within ``CV_DARK_AIS_RADIUS_METERS`` of the frame position. When the
key is absent, or the frame carries no position, no dark-vessel judgement is
made at all — absence of AIS data is never treated as proof of a dark
vessel.
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from cvservice.errors import CV_FRAME_INVALID, CVServiceError

EARTH_RADIUS_M = 6_371_000.0


@dataclass(frozen=True)
class AISContact:
    mmsi: str
    latitude_micros: int
    longitude_micros: int


@dataclass(frozen=True)
class FrameEvent:
    frame_id: str
    camera_id: str
    captured_at: str
    image: np.ndarray
    latitude_micros: int = 0
    longitude_micros: int = 0
    ais_contacts: tuple[AISContact, ...] | None = None  # None = AIS context absent

    @property
    def has_position(self) -> bool:
        return bool(self.latitude_micros or self.longitude_micros)


_REQUIRED_FIELDS = ("frameId", "cameraId", "capturedAt", "imageB64")


def parse_frame_event(raw: bytes) -> FrameEvent:
    """Parse and validate one input record. Fails closed on any structural
    or image-decode problem (CV_FRAME_INVALID) — a bad record is rejected,
    never silently skipped or partially processed."""
    import json

    try:
        doc = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise CVServiceError(CV_FRAME_INVALID, f"record is not JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise CVServiceError(CV_FRAME_INVALID, "record must be a JSON object")
    missing = [f for f in _REQUIRED_FIELDS if not doc.get(f)]
    if missing:
        raise CVServiceError(CV_FRAME_INVALID, f"missing fields {missing}")
    try:
        image_bytes = base64.b64decode(doc["imageB64"], validate=True)
    except Exception as exc:
        raise CVServiceError(CV_FRAME_INVALID, f"imageB64 is not valid base64: {exc}") from exc
    array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise CVServiceError(CV_FRAME_INVALID, "imageB64 does not decode to an image")
    contacts: tuple[AISContact, ...] | None = None
    if "aisContacts" in doc:
        raw_contacts = doc["aisContacts"]
        if not isinstance(raw_contacts, list):
            raise CVServiceError(CV_FRAME_INVALID, "aisContacts must be an array")
        parsed = []
        for i, c in enumerate(raw_contacts):
            try:
                parsed.append(
                    AISContact(
                        mmsi=str(c["mmsi"]),
                        latitude_micros=int(c["latitudeMicros"]),
                        longitude_micros=int(c["longitudeMicros"]),
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise CVServiceError(
                    CV_FRAME_INVALID, f"aisContacts[{i}] malformed: {exc}"
                ) from exc
        contacts = tuple(parsed)
    return FrameEvent(
        frame_id=str(doc["frameId"]),
        camera_id=str(doc["cameraId"]),
        captured_at=str(doc["capturedAt"]),
        image=image,
        latitude_micros=int(doc.get("latitudeMicros") or 0),
        longitude_micros=int(doc.get("longitudeMicros") or 0),
        ais_contacts=contacts,
    )


def _distance_m(lat1_micros: int, lon1_micros: int, lat2_micros: int, lon2_micros: int) -> float:
    """Haversine distance in meters between two micro-degree positions."""
    lat1, lon1 = math.radians(lat1_micros / 1e6), math.radians(lon1_micros / 1e6)
    lat2, lon2 = math.radians(lat2_micros / 1e6), math.radians(lon2_micros / 1e6)
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def correlate_ais(
    frame: FrameEvent, radius_meters: float
) -> tuple[str, bool]:
    """Correlate the frame against its AIS contacts.

    Returns ``(mmsi, is_dark)``:
    - nearest-contact MMSI ("" when none) — attached to vessel detections;
    - ``is_dark`` True only when an AIS picture was supplied, the frame has
      a position, and no contact lies within ``radius_meters``.
    """
    if frame.ais_contacts is None or not frame.has_position:
        return "", False
    best_mmsi, best_distance = "", math.inf
    for contact in frame.ais_contacts:
        d = _distance_m(
            frame.latitude_micros, frame.longitude_micros,
            contact.latitude_micros, contact.longitude_micros,
        )
        if d < best_distance:
            best_mmsi, best_distance = contact.mmsi, d
    if best_mmsi and best_distance <= radius_meters:
        return best_mmsi, False
    return "", True


def frame_sha256(image: np.ndarray) -> str:
    """Content anchor for the exact pixels that produced a detection."""
    import hashlib

    return hashlib.sha256(image.tobytes()).hexdigest()
