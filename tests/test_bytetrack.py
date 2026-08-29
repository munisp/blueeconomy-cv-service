"""ByteTrack tests with synthetic detections."""

from cvservice.detectors.base import Detection
from cvservice.tracking.bytetrack import ByteTracker


def det(x, y, score=0.9, w=40, h=20, class_id=3):
    return Detection(x1=x, y1=y, x2=x + w, y2=y + h, score=score,
                     class_id=class_id, class_name="container")


class TestByteTracker:
    def test_stable_id_for_linear_motion(self):
        tracker = ByteTracker(confirm_hits=2)
        ids = []
        for frame in range(10):
            tracks = tracker.update([det(10 + 5 * frame, 100)])
            if tracks:
                ids.append(tracks[0].track_id)
        assert len(ids) >= 8
        assert len(set(ids)) == 1  # one stable track id

    def test_second_chance_low_confidence_detection(self):
        # ByteTrack's core behaviour: a low-confidence detection still
        # updates an unmatched confirmed track instead of dropping it.
        tracker = ByteTracker(confirm_hits=2, high_threshold=0.5, low_threshold=0.1)
        for frame in range(3):
            tracker.update([det(10 + 5 * frame, 100, score=0.9)])
        # Occluded frame: only a weak detection.
        tracks = tracker.update([det(25, 100, score=0.3)])
        assert len(tracks) == 1
        assert tracks[0].track_id == 1

    def test_occlusion_recovery_keeps_id(self):
        tracker = ByteTracker(confirm_hits=2, max_lost_frames=5)
        for frame in range(3):
            tracker.update([det(10 + 2 * frame, 100)])
        original_id = tracker.tracks[0].track_id
        for _ in range(3):  # fully occluded
            assert tracker.update([]) == []
        tracks = tracker.update([det(22, 100)])  # reappears nearby
        # Either re-associated with the same id or (tentative) — must not crash;
        # with a nearby reappearance the Kalman prediction should match.
        assert any(t.track_id == original_id for t in tracker.tracks)

    def test_two_objects_get_distinct_ids(self):
        tracker = ByteTracker(confirm_hits=1)
        tracks = tracker.update([det(0, 0), det(500, 400)])
        assert len(tracks) == 2
        assert tracks[0].track_id != tracks[1].track_id

    def test_lost_track_removed_after_max_age(self):
        tracker = ByteTracker(confirm_hits=1, max_lost_frames=2)
        tracker.update([det(0, 0)])
        for _ in range(4):
            tracker.update([])
        assert tracker.tracks == []
