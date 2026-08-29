"""Management/health API (FastAPI).

Management routes (``/cameras``, ``/config-summary``) require a verified
Keycloak RS256 bearer token. Health routes (``/healthz``, ``/readyz``) stay
public and are dependency-checked honest: ``/readyz`` answers 503 whenever
any camera is DOWN so orchestrators never see a healthy lie.
"""

from __future__ import annotations

from fastapi import Depends, FastAPI, Response, status

from . import __version__
from .auth import KeycloakAuthenticator, require_auth
from .config import BootError, ServiceConfig
from .health import CameraState, HealthMonitor


def create_app(
    config: ServiceConfig,
    health: HealthMonitor,
    ais_consumer=None,
    authenticator: KeycloakAuthenticator | None = None,
) -> FastAPI:
    if config.auth_configured and authenticator is None:
        # Fail closed: Keycloak coordinates configured but no verifier wired.
        raise BootError("management API authenticator is not wired")
    app = FastAPI(title="blueeconomy-cv-service", version=__version__)
    app.state.authenticator = authenticator
    # OTel: no-op when OTEL_EXPORTER_OTLP_ENDPOINT is unset (sanctioned
    # fail-open); otherwise OTLP exporters + tenant baggage hook.
    from .telemetry import init_telemetry

    init_telemetry(app, service_name="blueeconomy-cv-service", version=__version__)

    @app.get("/healthz")
    def healthz(response: Response):
        overall = health.overall()
        if overall == "down":
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {
            "status": overall,
            "version": __version__,
            "cameras": health.snapshot(),
        }

    @app.get("/readyz")
    def readyz(response: Response):
        # Ready only when no camera is down; degraded cameras still serve.
        down = [
            cid
            for cid, cam in health.snapshot().items()
            if cam["state"] == CameraState.DOWN.value
        ]
        if down:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"ready": not down, "down_cameras": down}

    @app.get("/cameras", dependencies=[Depends(require_auth)])
    def cameras():
        return health.snapshot()

    @app.get("/config-summary", dependencies=[Depends(require_auth)])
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
