"""Camera-track <-> AIS-position association.

Published association rates for camera/AIS fusion are ~74.8% overall and
~85.1% for fixed cameras (CV_STACK_BRIEF §7) — the service is designed for
~80%. The rules are deliberately conservative:

- exactly one AIS target within the gate radius and time window -> MATCHED;
- zero AIS targets -> UNMATCHED (persistent unmatched tracks become
  "dark/unknown vessel" events — that is the IUU feature, not an error);
- two or more candidates, or a second candidate inside the ambiguity margin
  -> UNRESOLVED. We never guess an identity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from .homography import latlon_to_local


class AssociationStatus(str, Enum):
    MATCHED = "matched"
    UNMATCHED = "unmatched"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class AisTarget:
    """Latest verified AIS position for one vessel (local-plane metres)."""

    mmsi: str
    x: float
    y: float
    timestamp_epoch: float
    ship_name: str | None = None
    speed_over_ground_kn: float | None = None
    course_over_ground_deg: float | None = None

    @classmethod
    def from_latlon(
        cls,
        mmsi: str,
        lat: float,
        lon: float,
        timestamp_epoch: float,
        ref_lat: float,
        ref_lon: float,
        ship_name: str | None = None,
        speed_over_ground_kn: float | None = None,
        course_over_ground_deg: float | None = None,
    ) -> "AisTarget":
        x, y = latlon_to_local(lat, lon, ref_lat, ref_lon)
        return cls(
            mmsi=mmsi,
            x=x,
            y=y,
            timestamp_epoch=timestamp_epoch,
            ship_name=ship_name,
            speed_over_ground_kn=speed_over_ground_kn,
            course_over_ground_deg=course_over_ground_deg,
        )


@dataclass(frozen=True)
class AssociationResult:
    status: AssociationStatus
    mmsi: str | None
    distance_m: float | None
    candidate_count: int


class TrackAssociator:
    """Associates camera tracks (projected to the sea plane) with AIS."""

    def __init__(
        self,
        *,
        gate_radius_m: float = 150.0,
        ambiguity_margin_m: float = 75.0,
        max_time_skew_s: float = 30.0,
        unmatched_frames_for_dark: int = 20,
    ):
        self.gate_radius_m = gate_radius_m
        self.ambiguity_margin_m = ambiguity_margin_m
        self.max_time_skew_s = max_time_skew_s
        self.unmatched_frames_for_dark = unmatched_frames_for_dark
        self._unmatched_streak: dict[int, int] = {}
        self._matched: dict[int, str] = {}

    def associate(
        self,
        track_id: int,
        track_x: float,
        track_y: float,
        track_time_epoch: float,
        ais_targets: list[AisTarget],
    ) -> AssociationResult:
        """Associate one camera track position against current AIS targets.

        AIS targets stale beyond ``max_time_skew_s`` are ignored (a silent AIS
        feed must never produce false matches). Once matched, a track keeps
        its MMSI until it dies; identity never flips.
        """
        sticky = self._matched.get(track_id)
        if sticky is not None:
            return AssociationResult(AssociationStatus.MATCHED, sticky, None, 1)

        fresh = [
            t
            for t in ais_targets
            if abs(track_time_epoch - t.timestamp_epoch) <= self.max_time_skew_s
        ]
        distances = sorted(
            ((math.hypot(track_x - t.x, track_y - t.y), t) for t in fresh),
            key=lambda dt: dt[0],
        )
        within = [(d, t) for d, t in distances if d <= self.gate_radius_m]

        if len(within) == 0:
            self._unmatched_streak[track_id] = self._unmatched_streak.get(track_id, 0) + 1
            return AssociationResult(AssociationStatus.UNMATCHED, None, None, 0)

        best_d, best_t = within[0]
        second = distances[1] if len(distances) > 1 else None
        ambiguous = len(within) > 1 or (
            second is not None and second[0] <= best_d + self.ambiguity_margin_m
        )
        if ambiguous:
            return AssociationResult(
                AssociationStatus.UNRESOLVED, None, best_d, len(within)
            )

        self._matched[track_id] = best_t.mmsi
        self._unmatched_streak.pop(track_id, None)
        return AssociationResult(AssociationStatus.MATCHED, best_t.mmsi, best_d, 1)

    def is_dark_candidate(self, track_id: int) -> bool:
        """True when a track has stayed unmatched long enough to raise a
        dark/unknown-vessel event."""
        return (
            track_id not in self._matched
            and self._unmatched_streak.get(track_id, 0) >= self.unmatched_frames_for_dark
        )

    def drop_track(self, track_id: int) -> None:
        self._matched.pop(track_id, None)
        self._unmatched_streak.pop(track_id, None)
