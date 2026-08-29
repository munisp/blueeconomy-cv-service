# blueeconomy-cv-service

CPU-only computer-vision service for the NewWave.io **BlueEconomy PPP
platform** (Nigerian maritime agencies): vessel detection/tracking from shore
cameras, container gate OCR, hull-name OCR + AIS-vision fusion, and signed
event envelopes with fail-closed health monitoring.

Everything here follows the evidence-backed stack decisions in the platform
CV brief: **no Ultralytics (AGPL), no YOLO-NAS (non-commercial weights), no
damage detection, no vessel Re-ID, no real-time VLM on CPU.**

## Components

| Component | What it does |
| --- | --- |
| Vessel pipeline | RTSP ingest (via MediaMTX) → adaptive 2–5 fps sampling → ONNX Runtime detector (YOLOX-s / DEIMv2-HGNetv2 / D-FINE, Apache-2.0) → ByteTrack (MIT) → vessel tracks with class |
| Gate OCR | Trigger burst → code-region detection → deskew → PP-OCRv4 EN via RapidOCR (ONNX, no Paddle) → regex `^[A-Z]{3}[UJZ]\d{7}$` → ISO 6346 check digit → **fail-closed** to human review |
| Hull-name OCR | Multi-frame OCR voting on tracked crops → Levenshtein match vs AIS name lexicon. Corroborates AIS, **never overrides** it |
| AIS-vision fusion | Per-camera image↔sea-plane homography (pier corners/levees/buildings) → associates camera tracks with `geo.vessel-position.v1` envelopes from Kafka. Unmatched → **dark/unknown vessel** event (the IUU feature); ambiguous → `unresolved`, never a guess |
| Signed envelopes | Every output is a signed envelope (envelope v1.0, JWS-EdDSA over RFC 8785 JCS — byte-compatible with `blueeconomy-contracts/docs/envelope-signature.md`) to Kafka topics `cv.vessel-detection.v1`, `cv.container-code.v1`, `cv.hull-name.v1`, `cv.dark-vessel.v1`, `cv.camera-health.v1` |
| Fail-closed health | Model-load failure / camera drop → camera `degraded` (no silent skips); low-confidence streaks (harmattan/rain) → health event, not junk detections; boot **refuses** placeholder secrets or missing weights (`WEIGHTS_REQUIRED`) |

## Honest performance expectations

Third-party CPU measurements from the CV brief (§6) — **validate on your own
hardware before committing to SLAs**:

| Hardware | nano/small detector, 640px, INT8 | Streams per gateway |
| --- | --- | --- |
| 4–8-core x86 | 10–25 fps | 1–2 |
| Intel N100 | ~8–10 fps | 1 |
| Raspberry Pi 5 (NCNN) | ~5–8 fps | 1 — **not enough for gate bursts; use x86 at gates** |

- Vessel cameras need only 2–5 fps (slow, roughly linear motion in fixed
  cams), so one 4–8-core x86 gateway handles 1–2 streams.
- Gate OCR target: **< 1 s/truck** on 4-core x86 (RapidOCR PP-OCRv4 EN is
  50–80 ms/region on Xeon). Gate cameras need controlled geometry and IR
  illumination; >95% read rates assume that control, not ad-hoc placement.
- AIS-vision association: published rates are ~74.8% overall / ~85.1% for
  fixed cameras. **Design for ~80%** — unmatched tracks are a feature
  (dark-vessel detection), not a bug.
- INT8 dynamic quantization: ~4× smaller, ~2pp mAP loss. **ARM caveat**:
  quantize MatMul *weights only* (`scripts/quantize_int8.py
  --arm-matmul-weights-only`); prefer NCNN on ARM/Pi.

## Quick start

```bash
# 1. Fetch weights (pinned URL + SHA256; never committed to git)
./scripts/fetch_weights.sh weights/

# 2. Optional: INT8-quantize for x86
python scripts/quantize_int8.py weights/yolox_s.onnx weights/yolox-s-int8.onnx

# 3. Generate a signing key (32-byte Ed25519 seed, base64url)
python -c "import sys; sys.path.insert(0,'src'); \
  from cvservice.envelope import SigningKey; \
  print(SigningKey.generate('blueeconomy-cv-service').seed_b64())"

# 4. Configure (env vars only) and run
export CV_SIGNING_KEY=<seed-from-step-3>
export CV_SINK=kafka KAFKA_BOOTSTRAP_SERVERS=localhost:9092
export CV_CAMERAS='[{"id":"cam-apapa-1","rtsp":"rtsp://localhost:8554/cam-apapa-1","role":"vessel","fps":3,"calibration":"config/cam-apapa-1.calibration.json"}]'
export KEY_DIRECTORY_PATH=/run/secrets/key-directory.json   # producer public keys
pip install -e ".[dev]"
cvservice
```

Local dev with MediaMTX + Kafka: `docker compose up` (see
`deployments/mediamtx.md`).

### Configuration (env vars only)

| Variable | Default | Meaning |
| --- | --- | --- |
| `CV_SIGNING_KEY` / `CV_SIGNING_KEY_PATH` | — | Ed25519 seed (base64url, 32 bytes). Placeholders refuse boot |
| `CV_PRODUCER_NAME` / `CV_KEY_EPOCH` | `blueeconomy-cv-service` / `0` | kid = `<producer>-<epoch>` |
| `KEY_DIRECTORY_PATH` | — | Producer public-key directory (required when AIS enabled) |
| `CV_ENV` | `production` | deployment profile; unset means **production** (fail-closed). In production `CV_SINK=file` refuses boot and the Keycloak triple is mandatory |
| `CV_SINK` | `kafka` | `kafka` or `file` (JSONL spool, store-and-forward — dev/edge only, refused in production) |
| `KAFKA_BOOTSTRAP_SERVERS` | — | required for `kafka` sink and AIS feed |
| `CV_SPOOL_FILE` | — | required for `file` sink |
| `KEYCLOAK_JWKS_URL` / `KEYCLOAK_ISSUER` / `KEYCLOAK_EXPECTED_AUDIENCE` | — | RS256 management-API token verification (realm JWKS, exact issuer, aud/azp match). Mandatory in production, all-or-nothing in every profile; JWKS must be reachable at boot |
| `CV_CAMERAS` | `[]` | JSON array of `{id, rtsp, role: vessel\|gate, fps, calibration}` |
| `CV_DETECTION_ENABLED` | `true` | when true, weights are required at boot (`WEIGHTS_REQUIRED`) |
| `CV_WEIGHTS_DIR` / `CV_VESSEL_MODEL` / `CV_GATE_MODEL` | `weights` / `yolox-s-int8.onnx` / — | model files (sidecar `.sha256` verified) |
| `CV_DETECTOR_HEAD` | `yolox` | `yolox` (decode+NMS) or `nmsfree` (DEIMv2/D-FINE) |
| `CV_EXTENDED_CLASSES` | `false` | add tug/tanker/naval/canoe-pirogue classes |
| `CV_MIN_CONFIDENCE` / `CV_LOW_CONF_STREAK` | `0.35` / `10` | health thresholds |
| `CV_AIS_ENABLED` | `true` | consume `geo.vessel-position.v1` |
| `CV_REFERENCE_LAT` / `CV_REFERENCE_LON` | `6.45` / `3.40` | local-plane origin (Lagos roads) |
| `CV_API_HOST` / `CV_API_PORT` | `0.0.0.0` / `8080` | management API |

The management routes (`/cameras`, `/config-summary`) require a verified
Keycloak RS256 bearer token; `/healthz` and `/readyz` stay public and are
honest (503 whenever any camera is DOWN).

### Camera calibration

Per-camera JSON: surveyed control points (pier corners, levees, buildings):

```json
{"camera_id": "cam-apapa-1",
 "reference": {"lat": 6.4490, "lon": 3.3950},
 "control_points": [
   {"pixel": [120, 780], "lat": 6.44910, "lon": 3.39520},
   {"pixel": [980, 720], "lat": 6.44935, "lon": 3.39680},
   {"pixel": [300, 540], "lat": 6.44955, "lon": 3.39545},
   {"pixel": [1240, 500], "lat": 6.44980, "lon": 3.39695}
 ]}
```

≥ 4 pairs required; degenerate geometry refuses boot. An example lives at
`config/cam-example.calibration.json` (synthetic coordinates — replace with
survey data).

## Testing

```bash
pytest tests                    # unit tests (always runnable; no weights/RTSP)
pytest tests -m integration     # needs CV_TEST_WEIGHTS / CV_TEST_RTSP_URL
```

## Dependency licenses

All permissive (MIT / Apache-2.0 / BSD). **Ultralytics is never imported
anywhere** (AGPL-3.0 covers code *and* trained weights; `from ultralytics
import RTDETR` would pull an Apache architecture through an AGPL package).

| Dependency | License | Role |
| --- | --- | --- |
| onnxruntime | MIT | detector + OCR inference (CPU) |
| rapidocr-onnxruntime | Apache-2.0 | PP-OCRv4 EN, no Paddle framework |
| opencv-python-headless | Apache-2.0 | RTSP ingest, image ops, NMS, homography |
| numpy | BSD-3-Clause | arrays |
| scipy | BSD-3-Clause | Hungarian assignment, Kalman solve (ByteTrack) |
| fastapi / uvicorn | MIT / BSD-3-Clause | management + health API |
| kafka-python | Apache-2.0 | Kafka producer/consumer |
| cryptography | Apache-2.0 / BSD | Ed25519 signing |
| pytest (dev) | MIT | tests |

Model/weights licenses are documented in [MODEL_CARDS.md](MODEL_CARDS.md);
deployed (not vendored) components: MediaMTX (MIT), Apache Kafka (Apache-2.0).

## Deliberately left out

Per the CV brief: Ultralytics (AGPL), YOLO-NAS (non-commercial), container
**damage detection** (no quality open dataset), **vessel Re-ID** (no
production-grade open model — identity = track → OCR corroboration → AIS
fusion), **real-time VLM** on CPU (offline human-reviewed drafting at most,
Phase 2), **SAR** dark-vessel detection (Phase 2 on xView3 + free Sentinel-1).
