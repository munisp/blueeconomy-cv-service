"""YOLOX-s ONNX vessel detector (CPU, onnxruntime — no ultralytics).

The model file is never bundled with the service; its path comes from
``CV_MODEL_PATH`` and startup fails closed (CV_MODEL_UNCONFIGURED /
CV_MODEL_UNAVAILABLE) without it. The session factory is injectable so unit
tests can supply a synthetic session — that seam is used by tests only; the
production path always constructs a real ``onnxruntime.InferenceSession``.

Model contract: standard YOLOX-s ONNX export, single input ``images``
(NCHW float32, square ``input_size``), single output
``[batch, num_proposals, 5 + num_classes]`` already decoded to input-scale
pixels (cx, cy, w, h, objectness, class scores...). Detections are filtered
to the COCO ``boat`` class (vessel class for this platform).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np

from cvservice.errors import CV_MODEL_UNAVAILABLE, CVServiceError

# COCO-80 class index for "boat" — the vessel class in the YOLOX-s export.
BOAT_CLASS_ID = 8
VESSEL_CLASS = "boat"


@dataclass(frozen=True)
class Detection:
    """One vessel detection in original-frame pixel coordinates."""

    vessel_class: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


def _letterbox(frame: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """Resize preserving aspect ratio with grey padding to a square."""
    h, w = frame.shape[:2]
    ratio = min(size / w, size / h)
    new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[:new_h, :new_w] = resized
    return canvas, ratio


class VesselDetector:
    """Fail-closed YOLOX-s ONNX detector.

    ``session_factory`` receives the model path and must return an object
    with ``get_inputs()``/``run()`` matching the onnxruntime InferenceSession
    surface. The default factory builds a real CPU InferenceSession; any
    other factory is test-only.
    """

    def __init__(
        self,
        model_path: str,
        *,
        input_size: int = 640,
        confidence_threshold: float = 0.5,
        nms_threshold: float = 0.45,
        session_factory: Callable[[str], Any] | None = None,
    ) -> None:
        if not model_path:
            raise CVServiceError(CV_MODEL_UNAVAILABLE, "model path is empty")
        if session_factory is None:
            if not os.path.isfile(model_path):
                raise CVServiceError(
                    CV_MODEL_UNAVAILABLE, f"model file not found: {model_path}"
                )

            def session_factory(path: str) -> Any:  # noqa: A001 -- intentional shadow
                import onnxruntime

                return onnxruntime.InferenceSession(
                    path, providers=["CPUExecutionProvider"]
                )

        try:
            self._session = session_factory(model_path)
        except CVServiceError:
            raise
        except Exception as exc:
            raise CVServiceError(
                CV_MODEL_UNAVAILABLE, f"cannot load ONNX model {model_path}: {exc}"
            ) from exc
        self._input_name = self._session.get_inputs()[0].name
        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run detection on one BGR frame. Returns vessel (boat) detections
        in original-frame pixel coordinates. Never fabricates results: an
        inference failure raises."""
        if frame is None or frame.size == 0:
            raise ValueError("empty frame")
        orig_h, orig_w = frame.shape[:2]
        canvas, ratio = _letterbox(frame, self.input_size)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[np.newaxis].astype(np.float32)
        outputs = self._session.run(None, {self._input_name: blob})
        predictions = np.asarray(outputs[0])
        if predictions.ndim != 3 or predictions.shape[-1] < 6:
            raise ValueError(
                f"unexpected YOLOX output shape {predictions.shape}; "
                "want [batch, proposals, 5+classes]"
            )
        return self._postprocess(predictions[0], ratio, orig_w, orig_h)

    def _postprocess(
        self, proposals: np.ndarray, ratio: float, orig_w: int, orig_h: int
    ) -> list[Detection]:
        objectness = proposals[:, 4]
        class_scores = proposals[:, 5:]
        class_ids = np.argmax(class_scores, axis=1)
        scores = objectness * class_scores[np.arange(len(proposals)), class_ids]
        keep = (scores >= self.confidence_threshold) & (class_ids == BOAT_CLASS_ID)
        if not np.any(keep):
            return []
        boxes_cxcywh = proposals[keep, :4] / ratio
        scores = scores[keep]
        x1 = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2
        y1 = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2
        x2 = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2
        y2 = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2
        boxes = np.stack([x1, y1, x2, y2], axis=1)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, orig_w)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, orig_h)
        indices = cv2.dnn.NMSBoxes(
            boxes.tolist(), scores.astype(float).tolist(),
            self.confidence_threshold, self.nms_threshold,
        )
        detections: list[Detection] = []
        for idx in np.asarray(indices).reshape(-1):
            detections.append(
                Detection(
                    vessel_class=VESSEL_CLASS,
                    confidence=float(scores[idx]),
                    bbox_xyxy=tuple(float(v) for v in boxes[idx]),
                )
            )
        return detections
