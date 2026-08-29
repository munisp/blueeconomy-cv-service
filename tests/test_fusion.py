"""Homography + AIS association tests with synthetic geometry."""

import math

import numpy as np
import pytest

from cvservice.fusion.associate import (
    AisTarget,
    AssociationStatus,
    TrackAssociator,
)
from cvservice.fusion.homography import (
    CameraCalibration,
    latlon_to_local,
    local_to_latlon,
)

REF_LAT, REF_LON = 6.45, 3.40


def make_calibration():
    """Synthetic camera: sea plane mapped affinely to pixels.
    local (x_east, y_north) metres -> pixel (100 + 2*x, 900 - 2*y)."""
    world = [(0, 0), (100, 0), (0, 50), (100, 50), (50, 25), (200, 80)]
    latlon = [local_to_latlon(x, y, REF_LAT, REF_LON) for x, y in world]
    pixels = [(100 + 2 * x, 900 - 2 * y) for x, y in world]
    return CameraCalibration.from_control_points(
        "cam-test", pixels, latlon, REF_LAT, REF_LON
    )


def make_target(mmsi, x, y, t, name=None):
    return AisTarget(mmsi=mmsi, x=x, y=y, timestamp_epoch=t, ship_name=name)


class TestHomography:
    def test_projection_matches_synthetic_mapping(self):
        cal = make_calibration()
        x, y = cal.homography.pixel_to_local(100 + 2 * 123, 900 - 2 * 45)
        assert x == pytest.approx(123, abs=1e-6)
        assert y == pytest.approx(45, abs=1e-6)

    def test_latlon_round_trip(self):
        cal = make_calibration()
        lat, lon = cal.homography.pixel_to_latlon(500, 400)
        x, y = latlon_to_local(lat, lon, REF_LAT, REF_LON)
        px, py = cal.homography.pixel_to_local(500, 400)
        assert x == pytest.approx(px, abs=1e-3)
        assert y == pytest.approx(py, abs=1e-3)

    def test_local_projection_round_trip(self):
        lat, lon = 6.452, 3.403
        x, y = latlon_to_local(lat, lon, REF_LAT, REF_LON)
        lat2, lon2 = local_to_latlon(x, y, REF_LAT, REF_LON)
        assert lat2 == pytest.approx(lat, abs=1e-9)
        assert lon2 == pytest.approx(lon, abs=1e-9)

    def test_degenerate_points_fail_closed(self):
        with pytest.raises(ValueError):
            CameraCalibration.from_control_points(
                "cam-bad",
                [(0, 0), (1, 1), (2, 2)],  # < 4 points
                [(6.45, 3.40)] * 3,
                REF_LAT,
                REF_LON,
            )


class TestAssociation:
    def test_single_candidate_matched(self):
        assoc = TrackAssociator(gate_radius_m=150)
        result = assoc.associate(1, 100.0, 50.0, 1000.0, [make_target("657210300", 120, 60, 1000)])
        assert result.status == AssociationStatus.MATCHED
        assert result.mmsi == "657210300"
        assert result.distance_m == pytest.approx(math.hypot(20, 10))

    def test_no_candidate_unmatched_then_dark(self):
        assoc = TrackAssociator(unmatched_frames_for_dark=3)
        for _ in range(2):
            r = assoc.associate(1, 0.0, 0.0, 1000.0, [])
            assert r.status == AssociationStatus.UNMATCHED
            assert not assoc.is_dark_candidate(1)
        assoc.associate(1, 0.0, 0.0, 1001.0, [])
        assert assoc.is_dark_candidate(1)

    def test_two_candidates_unresolved_never_guesses(self):
        assoc = TrackAssociator(gate_radius_m=150, ambiguity_margin_m=75)
        targets = [make_target("111111111", 10, 0, 1000), make_target("222222222", -10, 0, 1000)]
        result = assoc.associate(1, 0.0, 0.0, 1000.0, targets)
        assert result.status == AssociationStatus.UNRESOLVED
        assert result.mmsi is None

    def test_second_candidate_within_margin_unresolved(self):
        assoc = TrackAssociator(gate_radius_m=150, ambiguity_margin_m=75)
        targets = [
            make_target("111111111", 100, 0, 1000),   # inside gate
            make_target("222222222", 170, 0, 1000),   # outside gate, within margin
        ]
        result = assoc.associate(1, 0.0, 0.0, 1000.0, targets)
        assert result.status == AssociationStatus.UNRESOLVED

    def test_stale_ais_ignored(self):
        assoc = TrackAssociator(max_time_skew_s=30)
        stale = [make_target("657210300", 0, 0, 900)]  # 100s old
        result = assoc.associate(1, 0.0, 0.0, 1000.0, stale)
        assert result.status == AssociationStatus.UNMATCHED

    def test_identity_sticky_once_matched(self):
        assoc = TrackAssociator(gate_radius_m=150)
        assoc.associate(1, 0.0, 0.0, 1000.0, [make_target("657210300", 0, 0, 1000)])
        # AIS target moves away / disappears: identity does not flip.
        result = assoc.associate(1, 5000.0, 5000.0, 1001.0, [])
        assert result.status == AssociationStatus.MATCHED
        assert result.mmsi == "657210300"

    def test_drop_track_resets(self):
        assoc = TrackAssociator(gate_radius_m=150)
        assoc.associate(1, 0.0, 0.0, 1000.0, [make_target("657210300", 0, 0, 1000)])
        assoc.drop_track(1)
        result = assoc.associate(1, 0.0, 0.0, 1001.0, [])
        assert result.status == AssociationStatus.UNMATCHED
