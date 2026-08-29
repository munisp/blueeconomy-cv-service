"""Management/health API (FastAPI)."""

from __future__ import annotations

from fastapi import FastAPI

from . import __version__
from .config import ServiceConfig
from .health import CameraState, HealthMonitor


def create_app(config: ServiceConfig, health: HealthMonitor, ais_consumer=None) -> FastAPI:
    app = FastAPI(title="blueeconomy-cv-service", version=__version__)

    @app.get("/healthz")
    def healthz():
        overall = health.overall()
        return {
            "status": overall,
            "version": __version__,
            "cameras": health.snapshot(),
        }

    @app.get("/readyz")
    def readyz():
        # Ready only when no camera is down; degraded cameras still serve.
        down = [
            cid
            for cid, cam in health.snapshot().items()
            if cam["state"] == CameraState.DOWN.value
        ]
        return {"ready": not down, "down_cameras": down}

    @app.get("/cameras")
    def cameras():
        return health.snapshot()

    @app.get("/config-summary")
    def config_summary():
        # No secrets in the summary.
        return {
            "producer": config.producer,
            "sink": config.sink,
            "detection_enabled": config.detection_enabled,
            "vessel_model_version": config.vessel_model_version,
            "gate_model_version": config.gate_model_version,
            "detector_head": config.detector_head,
            "extended_classes": config.extended_classes,
            "ais_enabled": config.ais_enabled,
            "ais_envelopes_consumed": getattr(ais_consumer, "consumed_count", None),
            "ais_envelopes_rejected": getattr(ais_consumer, "rejected_count", None),
            "cameras": [
                {"id": c.camera_id, "role": c.role, "target_fps": c.target_fps}
                for c in config.cameras
            ],
        }

    return app
