"""Fail-closed health monitoring tests."""

from cvservice.health import CameraState, HealthMonitor


def test_low_confidence_streak_degrades_and_recovers():
    monitor = HealthMonitor(low_conf_streak_threshold=3)
    monitor.register("cam-1")
    events = []
    monitor.on_transition(lambda cid, old, new, reason: events.append((new, reason)))

    for _ in range(2):
        monitor.note_frame("cam-1", mean_confidence=0.2, min_confidence=0.35)
    assert monitor.snapshot()["cam-1"]["state"] == "ok"

    monitor.note_frame("cam-1", mean_confidence=0.2, min_confidence=0.35)
    assert monitor.snapshot()["cam-1"]["state"] == "degraded"
    assert events and events[-1][0] == CameraState.DEGRADED
    assert "low-confidence streak" in events[-1][1]

    # Recovery: a good run of frames restores ok.
    for _ in range(2):
        monitor.note_frame("cam-1", mean_confidence=0.8, min_confidence=0.35)
    assert monitor.snapshot()["cam-1"]["state"] == "ok"


def test_stream_drop_and_model_failure_fail_closed():
    monitor = HealthMonitor()
    monitor.register("cam-2")
    monitor.note_stream_drop("cam-2", "read failed")
    assert monitor.snapshot()["cam-2"]["state"] == "degraded"
    monitor.note_model_failure("cam-2", "WEIGHTS_REQUIRED")
    assert "model failure" in monitor.snapshot()["cam-2"]["reason"]


def test_overall_rollup():
    monitor = HealthMonitor()
    monitor.register("a")
    monitor.register("b")
    assert monitor.overall() == "ok"
    monitor.mark_degraded("a", "x")
    assert monitor.overall() == "degraded"
    monitor.mark_down("b", "y")
    assert monitor.overall() == "down"
