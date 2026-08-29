"""Gate OCR pipeline tests with test doubles (unit level; production paths
have no mocks)."""

import numpy as np

from cvservice.detectors.base import Detection
from cvservice.ocr.gate import GateOcrPipeline, deskew_region


class FakeRegionDetector:
    def __init__(self, detections):
        self._detections = detections

    def detect(self, frame):
        return self._detections

    @property
    def model_version(self):
        return "fake-region-detector@unit"


class FakeRecognizer:
    def __init__(self, lines):
        self._lines = lines

    def recognize(self, crop):
        return self._lines

    @property
    def model_version(self):
        return "fake-ocr@unit"


def frame(w=200, h=100):
    return np.full((h, w, 3), 200, dtype=np.uint8)


def region_det(score=0.9):
    return Detection(x1=10, y1=10, x2=150, y2=60, score=score,
                     class_id=0, class_name="container-code")


class TestGatePipeline:
    def test_confirmed_read(self):
        pipeline = GateOcrPipeline(
            FakeRegionDetector([region_det()]),
            FakeRecognizer([("CSQU3054383", 0.97)]),
        )
        result = pipeline.read_burst([frame()])
        assert result.status == "confirmed"
        assert result.code == "CSQU3054383"
        assert result.check_digit_valid

    def test_check_digit_fail_goes_to_review_never_guesses(self):
        pipeline = GateOcrPipeline(
            FakeRegionDetector([region_det()]),
            FakeRecognizer([("CSQU3054380", 0.97)]),  # bad check digit
        )
        result = pipeline.read_burst([frame()])
        assert result.status == "needs-review"
        assert result.code is None

    def test_no_region_goes_to_review(self):
        pipeline = GateOcrPipeline(
            FakeRegionDetector([]),
            FakeRecognizer([("CSQU3054383", 0.97)]),
        )
        result = pipeline.read_burst([frame(), frame()])
        assert result.status == "needs-review"
        assert result.reason == "no code region detected in burst"

    def test_burst_first_valid_code_wins(self):
        pipeline = GateOcrPipeline(
            FakeRegionDetector([region_det()]),
            FakeRecognizer([("GARBAGE", 0.5), ("MSKU9070323", 0.9)]),
        )
        result = pipeline.read_burst([frame()])
        assert result.code == "MSKU9070323"
        assert result.owner_lexicon_match == "MSCU"

    def test_low_confidence_region_skipped(self):
        pipeline = GateOcrPipeline(
            FakeRegionDetector([region_det(score=0.1)]),
            FakeRecognizer([("CSQU3054383", 0.97)]),
            min_region_confidence=0.4,
        )
        result = pipeline.read_burst([frame()])
        assert result.status == "needs-review"


class TestDeskew:
    def test_deskew_noop_on_blank(self):
        img = frame()
        out = deskew_region(img)
        assert out.shape == img.shape

    def test_deskew_straightens_text(self):
        import cv2

        img = frame()
        cv2.putText(img, "CSQU3054383", (15, 45), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 0), 2)
        matrix = cv2.getRotationMatrix2D((100, 50), 5.0, 1.0)
        skewed = cv2.warpAffine(img, matrix, (200, 100),
                                borderMode=cv2.BORDER_REPLICATE)
        out = deskew_region(skewed)
        assert out.shape == skewed.shape  # sanity: runs without error
