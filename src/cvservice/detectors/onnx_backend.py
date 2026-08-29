"""ONNX Runtime detector backend (CPU-only).

Supports two post-processing heads:

- ``yolox``: YOLOX-style raw output ``[1, n_anchors, 5 + n_classes]`` that is
  decoded with the grid/stride expansion and NMS (YOLOX-s, Apache-2.0).
- ``nmsfree``: end-to-end decoded output ``[1, n_queries, 6]`` rows of
  ``[x1, y1, x2, y2, score, label]`` (DEIMv2 HGNetv2-line / D-FINE export;
  both Apache-2.0, NMS-free transformer heads).

Weights are fetched by ``scripts/fetch_weights.sh`` (pinned URL + SHA256) and
are never committed to git.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

import cv2
import numpy as np

from .base import Detection, Detector, DetectorError

# SeaShips-aligned base classes (shore surveillance proxy) plus Nigerian-water
# extensions (tug/tanker/naval/canoe-pirogue), per CV_STACK_BRIEF §3.
BASE_VESSEL_CLASSES: tuple[str, ...] = (
    "ore",
    "bulk",
    "general-cargo",
    "container",
    "fishing",
    "passenger",
)
EXTENDED_VESSEL_CLASSES: tuple[str, ...] = ("tug", "tanker", "naval", "canoe-pirogue")

# Container-code region class for the gate OCR region detector.
GATE_CODE_REGION_CLASSES: tuple[str, ...] = ("container-code",)


@dataclass(frozen=True)
class VesselClassMap:
    """Index -> class name mapping; extended classes appended as configured."""

    names: tuple[str, ...]

    @classmethod
    def base(cls) -> "VesselClassMap":
        return cls(BASE_VESSEL_CLASSES)

    @classmethod
    def with_extensions(cls, extended: bool) -> "VesselClassMap":
        if extended:
            return cls(BASE_VESSEL_CLASSES + EXTENDED_VESSEL_CLASSES)
        return cls.base()

    @classmethod
    def gate(cls) -> "VesselClassMap":
        return cls(GATE_CODE_REGION_CLASSES)

    def name(self, class_id: int) -> str:
        if 0 <= class_id < len(self.names):
            return self.names[class_id]
        return f"class-{class_id}"


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_weights(path: str) -> str:
    """Fail-closed weight verification: file must exist, be non-empty, and
    match its sidecar ``<file>.sha256`` when the sidecar is present (it is
    written by scripts/fetch_weights.sh). Returns the model version string
    ``<filename>@<sha256[:12]>`` recorded in signed events."""
    if not os.path.isfile(path):
        raise DetectorError(f"WEIGHTS_REQUIRED: model file missing: {path}")
    if os.path.getsize(path) == 0:
        raise DetectorError(f"WEIGHTS_REQUIRED: model file empty: {path}")
    digest = sha256_file(path)
    sidecar = path + ".sha256"
    if os.path.isfile(sidecar):
        expected = open(sidecar, "r", encoding="utf-8").read().split()[0].strip()
        if expected.lower() != digest:
            raise DetectorError(
                f"weights SHA256 mismatch for {path}: expected {expected}, got {digest}"
            )
    return f"{os.path.basename(path)}@{digest[:12]}"


class OnnxDetector(Detector):
    """YOLOX / DEIMv2 / D-FINE detector via ONNX Runtime (CPU)."""

    def __init__(
        self,
        model_path: str,
        class_map: VesselClassMap,
        *,
        head: str = "yolox",
        input_size: int = 640,
        conf_threshold: float = 0.35,
        nms_threshold: float = 0.45,
        intra_threads: int = 4,
    ):
        if head not in ("yolox", "nmsfree"):
            raise ValueError(f"unsupported head: {head!r}")
        self._version = verify_weights(model_path)  # fail closed
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = intra_threads
            opts.log_severity_level = 3
            self._session = ort.InferenceSession(
                model_path, sess_options=opts, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            # Model-load failure is fatal for the camera: fail closed.
            raise DetectorError(f"model load failed for {model_path}: {exc}") from exc
        self._input_name = self._session.get_inputs()[0].name
        self._class_map = class_map
        self._head = head
        self._input_size = input_size
        self._conf_threshold = conf_threshold
        self._nms_threshold = nms_threshold

    @property
    def model_version(self) -> str:
        return self._version

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        try:
            blob, ratio, pad_x, pad_y = self._preprocess(frame_bgr)
            outputs = self._session.run(None, {self._input_name: blob})
        except DetectorError:
            raise
        except Exception as exc:
            raise DetectorError(f"inference failed: {exc}") from exc
        if self._head == "yolox":
            return self._postprocess_yolox(outputs[0], ratio, pad_x, pad_y)
        return self._postprocess_nmsfree(outputs[0], ratio, pad_x, pad_y)

    # -- preprocessing -----------------------------------------------------

    def _preprocess(self, frame: np.ndarray):
        size = self._input_size
        h, w = frame.shape[:2]
        ratio = min(size / h, size / w)
        new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        padded = np.full((size, size, 3), 114, dtype=np.uint8)
        padded[:new_h, :new_w] = resized
        blob = padded.transpose(2, 0, 1)[None].astype(np.float32)
        return blob, ratio, 0.0, 0.0

    # -- postprocessing ----------------------------------------------------

    def _postprocess_yolox(self, output: np.ndarray, ratio: float, pad_x: float, pad_y: float):
        preds = output[0]
        if preds.ndim != 2 or preds.shape[1] < 6:
            raise DetectorError(f"unexpected yolox output shape {output.shape}")
        size = self._input_size
        grids, strides = _yolox_grids(size)
        n = preds.shape[0]
        if n != grids.shape[0]:
            raise DetectorError(
                f"anchor count mismatch: output {n} vs grid {grids.shape[0]}"
            )
        boxes = np.empty((n, 4), dtype=np.float64)
        boxes[:, 0] = (preds[:, 0] + grids[:, 0]) * strides  # cx
        boxes[:, 1] = (preds[:, 1] + grids[:, 1]) * strides  # cy
        boxes[:, 2] = np.exp(preds[:, 2]) * strides  # w
        boxes[:, 3] = np.exp(preds[:, 3]) * strides  # h
        obj = 1.0 / (1.0 + np.exp(-preds[:, 4]))
        cls_logits = preds[:, 5:]
        cls_ids = np.argmax(cls_logits, axis=1)
        cls_scores = 1.0 / (1.0 + np.exp(-cls_logits[np.arange(n), cls_ids]))
        scores = obj * cls_scores
        keep = scores >= self._conf_threshold
        if not np.any(keep):
            return []
        boxes, scores, cls_ids = boxes[keep], scores[keep], cls_ids[keep]
        x1 = (boxes[:, 0] - boxes[:, 2] / 2 - pad_x) / ratio
        y1 = (boxes[:, 1] - boxes[:, 3] / 2 - pad_y) / ratio
        x2 = (boxes[:, 0] + boxes[:, 2] / 2 - pad_x) / ratio
        y2 = (boxes[:, 1] + boxes[:, 3] / 2 - pad_y) / ratio
        indices = cv2.dnn.NMSBoxes(
            np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).astype(np.float32).tolist(),
            scores.astype(np.float32).tolist(),
            self._conf_threshold,
            self._nms_threshold,
        )
        return self._to_detections(x1, y1, x2, y2, scores, cls_ids, indices)

    def _postprocess_nmsfree(self, output: np.ndarray, ratio: float, pad_x: float, pad_y: float):
        rows = output[0]
        if rows.ndim != 2 or rows.shape[1] != 6:
            raise DetectorError(f"unexpected nmsfree output shape {output.shape}")
        keep = rows[:, 4] >= self._conf_threshold
        rows = rows[keep]
        x1 = (rows[:, 0] - pad_x) / ratio
        y1 = (rows[:, 1] - pad_y) / ratio
        x2 = (rows[:, 2] - pad_x) / ratio
        y2 = (rows[:, 3] - pad_y) / ratio
        scores = rows[:, 4]
        cls_ids = rows[:, 5].astype(int)
        return self._to_detections(x1, y1, x2, y2, scores, cls_ids, np.arange(len(rows)))

    def _to_detections(self, x1, y1, x2, y2, scores, cls_ids, indices) -> list[Detection]:
        out = []
        for i in np.atleast_1d(indices).flatten():
            out.append(
                Detection(
                    x1=float(x1[i]),
                    y1=float(y1[i]),
                    x2=float(x2[i]),
                    y2=float(y2[i]),
                    score=float(scores[i]),
                    class_id=int(cls_ids[i]),
                    class_name=self._class_map.name(int(cls_ids[i])),
                )
            )
        return out


def _yolox_grids(size: int) -> tuple[np.ndarray, np.ndarray]:
    """Grid/strides for YOLOX FPN levels at strides 8/16/32."""
    grids, strides = [], []
    for stride in (8, 16, 32):
        n = size // stride
        yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grids.append(np.stack([xv.ravel(), yv.ravel()], axis=1))
        strides.append(np.full(n * n, stride, dtype=np.float64))
    return np.concatenate(grids).astype(np.float64), np.concatenate(strides)
