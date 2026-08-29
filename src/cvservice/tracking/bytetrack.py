"""ByteTrack multi-object tracker.

Clean-room implementation of the ByteTrack algorithm (ifzhang/ByteTrack,
MIT): two-stage association that first matches high-confidence detections to
existing tracks, then gives low-confidence detections a second chance against
unmatched tracks. Motion model is an 8-dimensional Kalman filter over
``[cx, cy, aspect_ratio, h]`` + velocities, as in the published algorithm.
Vessels move slowly and roughly linearly in fixed shore cameras, so the
motion-only model is appropriate (CV_STACK_BRIEF §2).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.linalg import cho_factor, cho_solve

from ..detectors.base import Detection


class KalmanFilter:
    """Constant-velocity Kalman filter on [cx, cy, a, h, vx, vy, va, vh]."""

    def __init__(self):
        ndim, dt = 4, 1.0
        self._motion_mat = np.eye(2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim)
        self._std_weight_position = 1.0 / 20
        self._std_weight_velocity = 1.0 / 160

    def initiate(self, measurement: np.ndarray):
        mean = np.r_[measurement, np.zeros(4)]
        std = [
            2 * self._std_weight_position * measurement[3],
            2 * self._std_weight_position * measurement[3],
            1e-2,
            2 * self._std_weight_position * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            10 * self._std_weight_velocity * measurement[3],
            1e-5,
            10 * self._std_weight_velocity * measurement[3],
        ]
        return mean, np.diag(np.square(std))

    def predict(self, mean, covariance):
        std_pos = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-2,
            self._std_weight_position * mean[3],
        ]
        std_vel = [
            self._std_weight_velocity * mean[3],
            self._std_weight_velocity * mean[3],
            1e-5,
            self._std_weight_velocity * mean[3],
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
        mean = self._motion_mat @ mean
        covariance = self._motion_mat @ covariance @ self._motion_mat.T + motion_cov
        return mean, covariance

    def project(self, mean, covariance):
        std = [
            self._std_weight_position * mean[3],
            self._std_weight_position * mean[3],
            1e-1,
            self._std_weight_position * mean[3],
        ]
        innovation_cov = np.diag(np.square(std))
        mean = self._update_mat @ mean
        covariance = self._update_mat @ covariance @ self._update_mat.T
        return mean, covariance + innovation_cov

    def update(self, mean, covariance, measurement):
        projected_mean, projected_cov = self.project(mean, covariance)
        chol, lower = cho_factor(projected_cov)
        kalman_gain = cho_solve(
            (chol, lower), (covariance @ self._update_mat.T).T
        ).T
        innovation = measurement - projected_mean
        new_mean = mean + innovation @ kalman_gain.T
        new_covariance = covariance - kalman_gain @ projected_cov @ kalman_gain.T
        return new_mean, new_covariance


def _xyxy_to_xyah(box: np.ndarray) -> np.ndarray:
    w = box[2] - box[0]
    h = box[3] - box[1]
    return np.array([box[0] + w / 2, box[1] + h / 2, w / max(h, 1e-6), max(h, 1.0)])


def _xyah_to_xyxy(m: np.ndarray) -> np.ndarray:
    w = m[2] * m[3]
    return np.array(
        [m[0] - w / 2, m[1] - m[3] / 2, m[0] + w / 2, m[1] + m[3] / 2]
    )


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between Nx4 and Mx4 xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(br - tl, 0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.clip(union, 1e-9, None)


@dataclass
class Track:
    """A tracked object. ``track_id`` is stable for the life of the track."""

    track_id: int
    class_id: int
    class_name: str
    mean: np.ndarray
    covariance: np.ndarray
    score: float
    frame_id: int
    start_frame: int
    hits: int = 1
    state: str = "tentative"  # tentative | confirmed | lost | removed
    time_since_update: int = 0
    history: list[tuple[int, float, float]] = field(default_factory=list)

    @property
    def xyxy(self) -> np.ndarray:
        return _xyah_to_xyxy(self.mean[:4])

    @property
    def bottom_center(self) -> tuple[float, float]:
        box = self.xyxy
        return ((box[0] + box[2]) / 2.0, box[3])

    def age(self, frame_id: int) -> int:
        return frame_id - self.start_frame


class ByteTracker:
    def __init__(
        self,
        *,
        high_threshold: float = 0.5,
        low_threshold: float = 0.1,
        match_threshold: float = 0.8,
        second_match_threshold: float = 0.5,
        confirm_hits: int = 2,
        max_lost_frames: int = 30,
    ):
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.match_threshold = match_threshold
        self.second_match_threshold = second_match_threshold
        self.confirm_hits = confirm_hits
        self.max_lost_frames = max_lost_frames
        self._kf = KalmanFilter()
        self._ids = itertools.count(1)
        self.frame_id = 0
        self.tracks: list[Track] = []

    # -- public API ---------------------------------------------------------

    def update(self, detections: list[Detection]) -> list[Track]:
        """Advance one frame; returns confirmed tracks visible this frame."""
        self.frame_id += 1
        high = [d for d in detections if d.score >= self.high_threshold]
        low = [d for d in detections if self.low_threshold <= d.score < self.high_threshold]

        active = [t for t in self.tracks if t.state in ("tentative", "confirmed")]
        lost = [t for t in self.tracks if t.state == "lost"]
        pool = active + lost
        for t in pool:
            t.mean, t.covariance = self._kf.predict(t.mean, t.covariance)
            t.time_since_update += 1

        # Stage 1: high-confidence detections vs all live/lost tracks.
        m1, u_tracks, u_high = self._associate(
            pool, high, self.match_threshold
        )
        for track, det in m1:
            self._update_track(track, det)
        unmatched_tracks = [pool[i] for i in u_tracks]

        # Stage 2: low-confidence detections vs tracks still unmatched
        # (ByteTrack's key idea; only confirmed tracks participate).
        recoverable = [t for t in unmatched_tracks if t.state == "confirmed"]
        m2, u_tracks2, _ = self._associate(
            recoverable, low, self.second_match_threshold
        )
        for track, det in m2:
            self._update_track(track, det)
        still_unmatched = [recoverable[i] for i in u_tracks2]

        # Mark unmatched tracks lost (tentative unmatched tracks are dropped).
        for track in still_unmatched:
            track.state = "lost"
        for track in unmatched_tracks:
            if track.state == "tentative":
                track.state = "removed"

        # Spawn new tracks from unmatched high-confidence detections.
        for i in u_high:
            det = high[i]
            mean, cov = self._kf.initiate(_xyxy_to_xyah(det.xyxy))
            track = Track(
                track_id=next(self._ids),
                class_id=det.class_id,
                class_name=det.class_name,
                mean=mean,
                covariance=cov,
                score=det.score,
                frame_id=self.frame_id,
                start_frame=self.frame_id,
            )
            if track.hits >= self.confirm_hits:
                track.state = "confirmed"
            self.tracks.append(track)

        # Age out long-lost tracks.
        for track in self.tracks:
            if track.state == "lost" and track.time_since_update > self.max_lost_frames:
                track.state = "removed"
        self.tracks = [t for t in self.tracks if t.state != "removed"]

        return [
            t
            for t in self.tracks
            if t.state == "confirmed" and t.time_since_update == 0
        ]

    # -- internals ----------------------------------------------------------

    def _associate(self, tracks: list[Track], detections: list[Detection], threshold: float):
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))
        track_boxes = np.stack([t.xyxy for t in tracks])
        det_boxes = np.stack([d.xyxy for d in detections])
        cost = 1.0 - _iou_matrix(track_boxes, det_boxes)
        rows, cols = linear_sum_assignment(cost)
        matches, u_tracks, u_dets = [], [], []
        matched_r, matched_c = set(), set()
        for r, c in zip(rows, cols):
            # ByteTrack semantics: match when (1 - IoU) <= threshold.
            if cost[r, c] > threshold:
                continue
            matches.append((tracks[r], detections[c]))
            matched_r.add(r)
            matched_c.add(c)
        u_tracks = [i for i in range(len(tracks)) if i not in matched_r]
        u_dets = [i for i in range(len(detections)) if i not in matched_c]
        return matches, u_tracks, u_dets

    def _update_track(self, track: Track, det: Detection) -> None:
        track.mean, track.covariance = self._kf.update(
            track.mean, track.covariance, _xyxy_to_xyah(det.xyxy)
        )
        track.score = det.score
        track.class_id = det.class_id
        track.class_name = det.class_name
        track.hits += 1
        track.time_since_update = 0
        track.frame_id = self.frame_id
        bc = track.bottom_center
        track.history.append((self.frame_id, bc[0], bc[1]))
        if track.hits >= self.confirm_hits:
            track.state = "confirmed"
