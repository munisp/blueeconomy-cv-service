"""blueeconomy-cv-service entrypoint.

Fail-closed startup: the service refuses to run unless the YOLOX-s ONNX
model, Kafka, and the Ed25519 signing key are all configured and loadable
(CV_MODEL_UNCONFIGURED / CV_MODEL_UNAVAILABLE / CV_KAFKA_UNCONFIGURED /
CV_SIGNING_KEY_UNCONFIGURED). It never emits synthetic detections.

Process layout: a FastAPI health server (/healthz always, /readyz only once
the model is loaded and the worker is running) plus the Kafka frame worker
on a background thread.
"""

from __future__ import annotations

import logging
import sys
import threading

from cvservice.config import load_settings
from cvservice.crypto.eddsa import load_signing_key
from cvservice.detector import VesselDetector
from cvservice.errors import CVServiceError

log = logging.getLogger("cvservice")


def create_app(ready: threading.Event):
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    app = FastAPI(title="blueeconomy-cv-service", version="0.1.0")

    from cvservice.telemetry import init_telemetry

    init_telemetry(app)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/readyz")
    def readyz():
        if ready.is_set():
            return {"status": "ready"}
        return JSONResponse({"status": "not-ready"}, status_code=503)

    return app


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    try:
        settings = load_settings()
        settings.require_operational()
        signing_key = load_signing_key(settings.signing_key_path, settings.signing_key_id)
        detector = VesselDetector(
            settings.model_path,
            input_size=settings.input_size,
            confidence_threshold=settings.confidence_threshold,
            nms_threshold=settings.nms_threshold,
        )
    except CVServiceError as exc:
        log.error("refusing to start: %s", exc)
        print(f"FATAL {exc}", file=sys.stderr)
        return 1

    # Container-code OCR pipeline: optional, but when enabled it must be
    # honestly operable — OCR runtime init failure aborts startup
    # (CV_CONTAINER_OCR_UNAVAILABLE), never a silently-dead pipeline.
    container_ocr = None
    if settings.container_ocr_enabled:
        from cvservice.container import RapidOcrEngine

        try:
            container_ocr = RapidOcrEngine()
        except CVServiceError as exc:
            log.error("refusing to start: %s", exc)
            print(f"FATAL {exc}", file=sys.stderr)
            return 1

    ready = threading.Event()
    stop = threading.Event()

    def _work() -> None:
        from cvservice.worker import run_worker

        ready.set()
        try:
            run_worker(settings, detector, signing_key, stop)
        except Exception:
            ready.clear()
            log.exception("cv worker terminated")

    worker_thread = threading.Thread(target=_work, name="cv-worker", daemon=True)
    worker_thread.start()

    container_thread = None
    if container_ocr is not None:
        def _container_work() -> None:
            from cvservice.container_worker import run_container_worker

            try:
                run_container_worker(settings, container_ocr, signing_key, stop)
            except Exception:
                log.exception("cv container-code worker terminated")

        container_thread = threading.Thread(
            target=_container_work, name="cv-container-worker", daemon=True
        )
        container_thread.start()

    import uvicorn

    try:
        uvicorn.run(create_app(ready), host=settings.http_host, port=settings.http_port)
    finally:
        stop.set()
        worker_thread.join(timeout=10)
        if container_thread is not None:
            container_thread.join(timeout=10)
    return 0


if __name__ == "__main__":
    sys.exit(main())
