"""Shared unit-test fixtures.

Unit tests never touch files, network, Kafka, or a real ONNX model: the
Ed25519 key is generated in memory and the onnxruntime session is replaced
by a synthetic proposal-emitting fake. These seams are test-only; the
production path always loads a real model file and real Kafka clients.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    load_pem_private_key,
)

from cvservice.crypto.eddsa import SigningKey

TEST_KID = "blueeconomy-cv-service-0"


@pytest.fixture(scope="session")
def signing_key() -> SigningKey:
    key = Ed25519PrivateKey.generate()
    pem = key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption())
    return SigningKey(kid=TEST_KID, private_key=load_pem_private_key(pem, None))


class _FakeInput:
    name = "images"


class FakeSession:
    """Synthetic stand-in for onnxruntime.InferenceSession (tests only).

    Returns caller-supplied YOLOX-shaped proposals
    ``[1, proposals, 5 + classes]`` regardless of input pixels."""

    def __init__(self, proposals: np.ndarray) -> None:
        if proposals.ndim != 2:
            raise AssertionError("proposals must be [n, 5+classes]")
        self._output = proposals[np.newaxis, :, :]

    def get_inputs(self):
        return [_FakeInput()]

    def run(self, _output_names, _feeds):
        return [self._output]


def boat_proposal(cx: float, cy: float, w: float, h: float,
                  objectness: float = 0.9, class_score: float = 0.9,
                  num_classes: int = 80) -> np.ndarray:
    """One synthetic YOLOX proposal scoring high on the COCO boat class."""
    row = np.zeros(5 + num_classes, dtype=np.float32)
    row[0:4] = [cx, cy, w, h]
    row[4] = objectness
    row[5 + 8] = class_score  # COCO class 8 == boat
    return row


def person_proposal(cx: float, cy: float, w: float, h: float,
                    objectness: float = 0.95, class_score: float = 0.95,
                    num_classes: int = 80) -> np.ndarray:
    row = np.zeros(5 + num_classes, dtype=np.float32)
    row[0:4] = [cx, cy, w, h]
    row[4] = objectness
    row[5 + 0] = class_score  # COCO class 0 == person (not a vessel)
    return row


def blank_frame(width: int = 640, height: int = 480) -> np.ndarray:
    return np.full((height, width, 3), 32, dtype=np.uint8)


def jpeg_b64(frame: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")
