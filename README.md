# blueeconomy-cv-service

CPU-only computer-vision service for the BlueEconomy PPP platform: vessel
detection from camera frames (YOLOX-s ONNX via onnxruntime — no
ultralytics), AIS-gap dark-vessel correlation, and signed platform event
envelopes (envelope v1.0: FHIR R4 message Bundle wrap, JWS-EdDSA over
RFC 8785 JCS, kid `<producer>-<epoch>`).

## What it produces

| Topic | Event type | Resource | Consumer |
|---|---|---|---|
| `cv.vessel-detection.v1` | `cv.vessel-detection.v1` | `blueeconomy.cv.v1.VesselDetected` | blueeconomy-maritime-intelligence `cmd/cv-consumer` |
| `cv.dark-vessel.v1` | `cv.dark-vessel.v1` | `blueeconomy.cv.v1.DarkVesselObserved` | blueeconomy-maritime-intelligence `cmd/cv-consumer` |

## What it consumes

Frame events on `CV_INPUT_TOPIC` (default `cv.frames.v1`), one camera frame
per Kafka record — see `src/cvservice/frames.py` for the full contract:
`frameId`, `cameraId`, `capturedAt`, `imageB64` (base64 JPEG/PNG), optional
frame `latitudeMicros`/`longitudeMicros`, and optional `aisContacts`
(`{mmsi, latitudeMicros, longitudeMicros}`).

**Dark-vessel doctrine (fail-closed):** a `cv.dark-vessel.v1` signal is
emitted only when the frame event carries the `aisContacts` key (an AIS
picture was consulted), the frame has a position, and no contact lies within
`CV_DARK_AIS_RADIUS_METERS`. Absent AIS context never produces a dark-vessel
judgement.

## Fail-closed posture

The service refuses to start unless the model file, Kafka, and the signing
key are all configured and loadable, exiting with an explicit code:
`CV_MODEL_UNCONFIGURED`, `CV_MODEL_UNAVAILABLE`,
`CV_KAFKA_UNCONFIGURED`, `CV_SIGNING_KEY_UNCONFIGURED`. It never emits
synthetic detections; inference errors abort the record, they are never
converted into fabricated output. Malformed frame records are rejected
(`CV_FRAME_INVALID`), logged, and the offset committed (poison records must
not stall the partition; a DLQ is platform infrastructure outside this
repo).

## Configuration (12-factor, env only)

Required:

- `CV_MODEL_PATH` — YOLOX-s ONNX model file (never bundled with the image)
- `CV_KAFKA_BOOTSTRAP_SERVERS` — comma-separated broker list
- `CV_SIGNING_KEY_PATH` — Ed25519 PKCS#8 PEM, file-mounted, `0600`, never
  committed

Optional:

- `CV_INPUT_TOPIC` (default `cv.frames.v1`)
- `CV_CONSUMER_GROUP` (default `blueeconomy-cv-service`)
- `CV_SIGNING_KEY_ID` (JWS kid, default `blueeconomy-cv-service-0`)
- `CV_MODEL_VERSION` (reported as `modelVersion`, default `yolox-s-onnx`)
- `CV_CLASSIFICATION` (envelope classification, default `RESTRICTED`)
- `CV_CONFIDENCE_THRESHOLD` (default `0.5`), `CV_NMS_THRESHOLD` (`0.45`),
  `CV_INPUT_SIZE` (`640`)
- `CV_DARK_AIS_RADIUS_METERS` (default `500`)
- `CV_HTTP_HOST` / `CV_HTTP_PORT` (default `0.0.0.0:8080`; `/healthz`,
  `/readyz` — ready only once the model is loaded and the worker running)
- `CV_PRINCIPAL_ID` / `CV_PRINCIPAL_ROLE` (envelope provenance)
- `CV_ALLOW_PERMISSIVE_KEY_FILE=1` — escape hatch for group/world-readable
  key files (default-deny; local dev only)

## Model

Standard YOLOX-s ONNX export (single `images` NCHW input, decoded
`[batch, proposals, 85]` output), run on `CPUExecutionProvider`. Detections
are filtered to the COCO `boat` class. Weights are operator-supplied via
`CV_MODEL_PATH`; this repo carries no weights.

## Development

```sh
pip install -e '.[dev]'
pytest            # unit tests only; no model, Kafka, or network needed
```

Unit tests replace the onnxruntime session with a synthetic proposal-emitting
fake and the Kafka producer with an in-memory fake — both seams are
test-only. Integration against real weights/Kafka is env-gated
(`pytest -m integration`, skipped by default).
