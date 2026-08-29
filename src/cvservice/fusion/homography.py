"""Per-camera image<->sea-plane homography calibration.

Control points are surveyed pier corners, levees and buildings whose
image pixel coordinates and WGS-84 positions are both known (CV_STACK_BRIEF
§7). World coordinates are handled in a local equirectangular tangent plane
(metres) around a per-camera reference lat/lon; that approximation is sound
for the few-kilometre field of view of a shore camera.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import cv2
import numpy as np

EARTH_RADIUS_M = 6_371_000.0


def latlon_to_local(lat: float, lon: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
    """Equirectangular projection to local metres (x=east, y=north)."""
    x = math.radians(lon - ref_lon) * EARTH_RADIUS_M * math.cos(math.radians(ref_lat))
    y = math.radians(lat - ref_lat) * EARTH_RADIUS_M
    return x, y


def local_to_latlon(x: float, y: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
    lat = ref_lat + math.degrees(y / EARTH_RADIUS_M)
    lon = ref_lon + math.degrees(x / (EARTH_RADIUS_M * math.cos(math.radians(ref_lat))))
    return lat, lon


@dataclass(frozen=True)
class Homography:
    """3x3 image->sea-plane homography with its local-plane reference."""

    matrix: np.ndarray
    ref_lat: float
    ref_lon: float

    def pixel_to_local(self, px: float, py: float) -> tuple[float, float]:
        pt = np.array([px, py, 1.0])
        out = self.matrix @ pt
        if abs(out[2]) < 1e-12:
            raise ValueError("point maps to infinity (outside calibrated plane)")
        return float(out[0] / out[2]), float(out[1] / out[2])

    def pixel_to_latlon(self, px: float, py: float) -> tuple[float, float]:
        x, y = self.pixel_to_local(px, py)
        return local_to_latlon(x, y, self.ref_lat, self.ref_lon)


@dataclass(frozen=True)
class CameraCalibration:
    """Calibration record for one camera."""

    camera_id: str
    homography: Homography
    control_points: int
    reproj_error_px: float

    @classmethod
    def from_control_points(
        cls,
        camera_id: str,
        image_points: list[tuple[float, float]],
        latlon_points: list[tuple[float, float]],
        ref_lat: float,
        ref_lon: float,
    ) -> "CameraCalibration":
        """Estimate the homography from >= 4 control-point pairs. Raises
        ValueError on degenerate geometry (fail closed)."""
        if len(image_points) < 4 or len(image_points) != len(latlon_points):
            raise ValueError("need >= 4 matched control-point pairs")
        world = np.array(
            [latlon_to_local(lat, lon, ref_lat, ref_lon) for lat, lon in latlon_points],
            dtype=np.float64,
        )
        img = np.array(image_points, dtype=np.float64)
        matrix, mask = cv2.findHomography(img, world, method=0)
        if matrix is None:
            raise ValueError("degenerate control-point geometry")
        projected = cv2.perspectiveTransform(img.reshape(-1, 1, 2), matrix).reshape(-1, 2)
        err = float(np.sqrt(np.mean(np.sum((projected - world) ** 2, axis=1))))
        return cls(
            camera_id=camera_id,
            homography=Homography(matrix=matrix, ref_lat=ref_lat, ref_lon=ref_lon),
            control_points=len(image_points),
            reproj_error_px=err,
        )

    @classmethod
    def load(cls, path: str) -> "CameraCalibration":
        """Load a calibration JSON file:

        ``{"camera_id": ..., "reference": {"lat": .., "lon": ..},
           "control_points": [{"pixel": [x, y], "lat": .., "lon": ..}, ...]}``
        """
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        ref = raw["reference"]
        image_points = [tuple(cp["pixel"]) for cp in raw["control_points"]]
        latlon_points = [(cp["lat"], cp["lon"]) for cp in raw["control_points"]]
        return cls.from_control_points(
            raw["camera_id"], image_points, latlon_points, ref["lat"], ref["lon"]
        )
