"""YOLOX post-processing against a synthetic session (test-only fake)."""

from __future__ import annotations

import numpy as np
import pytest

from cvservice.detector import VesselDetector
from conftest import FakeSession, blank_frame, boat_proposal, person_proposal


def _detector(proposals: np.ndarray, **kwargs) -> VesselDetector:
    fake = FakeSession(proposals)
    return VesselDetector(
        "/unused-in-tests.onnx",
        session_factory=lambda _path: fake,
        **kwargs,
    )


def test_boat_detection_maps_to_frame_coordinates():
    # Frame 640x480 letterboxed into 640x640 with ratio 1.0, image top-left,
    # so input-space and frame-space coordinates coincide.
    proposals = np.stack([boat_proposal(320, 240, 100, 50)])
    detector = _detector(proposals)
    detections = detector.detect(blank_frame(640, 480))
    assert len(detections) == 1
    det = detections[0]
    assert det.vessel_class == "boat"
    assert det.confidence == pytest.approx(0.9 * 0.9)
    x1, y1, x2, y2 = det.bbox_xyxy
    assert (x1, y1, x2, y2) == (270.0, 215.0, 370.0, 265.0)


def test_non_vessel_classes_are_filtered():
    proposals = np.stack([person_proposal(320, 240, 100, 50)])
    detector = _detector(proposals)
    assert detector.detect(blank_frame()) == []


def test_low_confidence_is_filtered():
    proposals = np.stack([boat_proposal(320, 240, 100, 50, objectness=0.4, class_score=0.4)])
    detector = _detector(proposals)
    assert detector.detect(blank_frame()) == []


def test_nms_merges_overlapping_boxes():
    proposals = np.stack([
        boat_proposal(320, 240, 100, 50),
        boat_proposal(325, 242, 100, 50, objectness=0.8),
    ])
    detector = _detector(proposals)
    detections = detector.detect(blank_frame())
    assert len(detections) == 1
    assert detections[0].confidence == pytest.approx(0.9 * 0.9)


def test_letterbox_ratio_rescales_boxes():
    # 320x240 frame into 640 square: ratio = 2.0, so an input-space box must
    # be halved back into frame space.
    proposals = np.stack([boat_proposal(320, 240, 200, 100)])
    detector = _detector(proposals)
    detections = detector.detect(blank_frame(320, 240))
    assert len(detections) == 1
    x1, y1, x2, y2 = detections[0].bbox_xyxy
    assert (x1, y1, x2, y2) == (110.0, 95.0, 210.0, 145.0)


def test_empty_frame_rejected():
    detector = _detector(np.zeros((0, 85), dtype=np.float32))
    with pytest.raises(ValueError):
        detector.detect(np.zeros((0, 0, 3), dtype=np.uint8))
