"""Env-gated integration tests — skipped unless weights/RTSP are provided.

Run with:
    CV_TEST_WEIGHTS=/path/to/yolox_s.onnx CV_TEST_RTSP_URL=rtsp://... \
        pytest tests/integration -m integration
"""

import os

import pytest

pytestmark = pytest.mark.integration

WEIGHTS = os.environ.get("CV_TEST_WEIGHTS", "")
RTSP_URL = os.environ.get("CV_TEST_RTSP_URL", "")


@pytest.mark.skipif(not WEIGHTS or not os.path.isfile(WEIGHTS),
                    reason="CV_TEST_WEIGHTS not set")
class TestDetectorIntegration:
    def test_model_loads_and_runs_on_blank_frame(self):
        import numpy as np

        from cvservice.detectors.onnx_backend import OnnxDetector, VesselClassMap

        detector = OnnxDetector(WEIGHTS, VesselClassMap.base(), head="yolox")
        frame = np.full((720, 1280, 3), 114, dtype=np.uint8)
        detections = detector.detect(frame)
        assert isinstance(detections, list)
        assert detector.model_version.startswith(os.path.basename(WEIGHTS))

    def test_tracker_over_synthetic_stream(self):
        import numpy as np

        from cvservice.detectors.onnx_backend import OnnxDetector, VesselClassMap
        from cvservice.tracking.bytetrack import ByteTracker

        detector = OnnxDetector(WEIGHTS, VesselClassMap.base(), head="yolox")
        tracker = ByteTracker()
        frame = np.full((720, 1280, 3), 114, dtype=np.uint8)
        for _ in range(3):
            tracker.update(detector.detect(frame))


@pytest.mark.skipif(not RTSP_URL, reason="CV_TEST_RTSP_URL not set")
class TestRtspIntegration:
    def test_reads_frames(self):
        import itertools

        from cvservice.ingest.rtsp import RtspCamera

        cam = RtspCamera("test", RTSP_URL)
        frames = list(itertools.islice(cam.frames(), 3))
        cam.stop()
        assert len(frames) == 3
        assert all(f.ndim == 3 for f in frames)
