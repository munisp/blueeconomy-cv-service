"""Service entrypoint: fail-closed boot, then pipelines + API."""

from __future__ import annotations

import logging
import os
import threading

from .api import create_app
from .auth import AuthError, KeycloakAuthenticator, KeycloakConfig
from .config import BootError, ServiceConfig, load_config
from .detectors.onnx_backend import OnnxDetector, VesselClassMap
from .events import EventEmitter
from .fusion.ais_consumer import AisPositionConsumer, AisTable
from .health import HealthMonitor
from .ocr.gate import GateOcrPipeline, RapidOcrRecognizer
from .ocr.hull import HullNameVoter
from .pipeline import GateCameraPipeline, VesselCameraPipeline
from .sink import build_sink
from .tracking.bytetrack import ByteTracker

log = logging.getLogger("cvservice")


def build_runtime(config: ServiceConfig):
    """Construct pipelines. Model-load failure here is fatal (fail closed)."""
    health = HealthMonitor(low_conf_streak_threshold=config.low_conf_streak_threshold)
    sink = build_sink(
        config.sink,
        kafka_bootstrap=config.kafka_bootstrap,
        spool_file=config.spool_file,
    )
    emitter = EventEmitter(config, sink)
    for cam in config.cameras:
        health.register(cam.camera_id)
    health.on_transition(
        lambda cid, old, new, reason: emitter.camera_health(
            camera_id=cid, state=new.value, reason=reason
        )
    )

    ais_table = AisTable()
    ais_consumer = None
    if config.ais_enabled:
        from .envelope import load_key_directory

        key_directory = load_key_directory(config.key_directory_path)
        ais_consumer = AisPositionConsumer(
            config.kafka_bootstrap,
            key_directory,
            ais_table,
            ref_lat=config.reference_lat,
            ref_lon=config.reference_lon,
        )

    threads = []
    vessel_cams, gate_cams = config.cameras_by_role

    if config.detection_enabled and vessel_cams:
        detector = OnnxDetector(
            os.path.join(config.weights_dir, config.vessel_model),
            VesselClassMap.with_extensions(config.extended_classes),
            head=config.detector_head,
            conf_threshold=config.min_confidence,
        )
        hull_ocr_engine = None
        if os.environ.get("CV_HULL_OCR_ENABLED", "true").lower() in ("1", "true", "yes"):
            hull_ocr_engine = RapidOcrRecognizer()
        for cam in vessel_cams:
            threads.append(
                VesselCameraPipeline(
                    cam,
                    detector,
                    ByteTracker(),
                    emitter,
                    health,
                    config,
                    ais_table=ais_table if config.ais_enabled else None,
                    hull_voter=HullNameVoter() if hull_ocr_engine else None,
                    hull_ocr=hull_ocr_engine.recognize if hull_ocr_engine else None,
                )
            )

    if config.detection_enabled and gate_cams:
        gate_detector = OnnxDetector(
            os.path.join(config.weights_dir, config.gate_model),
            VesselClassMap.gate(),
            head=config.detector_head,
            conf_threshold=config.min_confidence,
        )
        gate_ocr = GateOcrPipeline(gate_detector, RapidOcrRecognizer())
        for cam in gate_cams:
            threads.append(GateCameraPipeline(cam, gate_ocr, emitter, health))

    return health, emitter, ais_consumer, threads


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("CV_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    try:
        config = load_config()
    except BootError as exc:
        log.critical("boot refused: %s", exc)
        raise SystemExit(2) from exc

    authenticator = None
    if config.auth_configured:
        try:
            authenticator = KeycloakAuthenticator(
                KeycloakConfig(
                    jwks_url=config.keycloak_jwks_url,
                    issuer=config.keycloak_issuer,
                    audience=config.keycloak_audience,
                )
            )
        except (AuthError, ValueError) as exc:
            log.critical("keycloak authenticator init failed (fail closed): %s", exc)
            raise SystemExit(2) from exc
    else:
        log.warning(
            "management API running WITHOUT authentication — only valid on an "
            "explicit non-production profile (CV_ENV=%s)",
            config.cv_env,
        )

    try:
        health, emitter, ais_consumer, threads = build_runtime(config)
    except Exception as exc:
        log.critical("runtime init failed (fail closed): %s", exc)
        raise SystemExit(2) from exc

    if ais_consumer is not None:
        threading.Thread(
            target=ais_consumer.run_forever, daemon=True, name="ais-consumer"
        ).start()
    for thread in threads:
        thread.start()
    log.info("started %d camera pipelines", len(threads))

    import uvicorn

    uvicorn.run(
        create_app(config, health, ais_consumer, authenticator),
        host=config.api_host,
        port=config.api_port,
        log_level="warning",
    )
    # Graceful shutdown: flush buffered telemetry (bounded at <=5s).
    from .telemetry import shutdown_telemetry

    shutdown_telemetry()


if __name__ == "__main__":
    main()
