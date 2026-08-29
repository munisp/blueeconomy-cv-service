"""Detector abstraction.

All supported detectors are Apache-2.0 (YOLOX, DEIMv2 HGNetv2-line, D-FINE)
executed through ONNX Runtime (MIT). Ultralytics (AGPL) and YOLO-NAS
(non-commercial weights) are deliberately unsupported — do not add them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class DetectorError(RuntimeError):
    """Raised on model-load or inference failure. Fail-closed: callers must
    mark the camera degraded rather than skip frames silently."""


@dataclass(frozen=True)
class Detection:
    """A single detection in absolute image coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int
    class_name: str

    @property
    def xyxy(self) -> np.ndarray:
        return np.array([self.x1, self.y1, self.x2, self.y2], dtype=np.float64)

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Sea-contact point used for homography projection."""
        return ((self.x1 + self.x2) / 2.0, self.y2)


class Detector(ABC):
    """Object detector interface. Implementations must raise DetectorError
    (never return partial/empty results) on inference failure."""

    @abstractmethod
    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        ...

    @property
    @abstractmethod
    def model_version(self) -> str:
        """Opaque model identifier recorded in every signed event."""
        ...
