"""Environment-variable configuration with fail-closed boot validation.

No config files for service settings — env vars only (calibration and key
material are *data* referenced by env-var paths). Boot REFUSES to start when:

- the signing key is missing or a placeholder (``changeme``, ``placeholder``,
  ``secret``, ``dev``, ``test``, ``none``, all-zeros, ...);
- detection is enabled but model weights are missing/empty/mismatched
  (``WEIGHTS_REQUIRED``);
- sink is Kafka but no bootstrap servers are set;
- a declared camera calibration file does not parse;
- the production profile (``CV_ENV=production`` or unset) selects the
  store-and-forward spool (``CV_SINK=file``) as its terminal event store;
- the production profile lacks the Keycloak management-API coordinates
  (``KEYCLOAK_JWKS_URL``/``KEYCLOAK_ISSUER``/``KEYCLOAK_EXPECTED_AUDIENCE``),
  or any profile configures only part of that triple.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from .detectors.onnx_backend import verify_weights
from .envelope import SigningKey, b64url_decode
from .fusion.homography import CameraCalibration


class BootError(RuntimeError):
    """Fatal configuration error. The process must refuse to start."""


PLACEHOLDER_SECRETS = frozenset(
    {
        "",
        "changeme",
        "change-me",
        "placeholder",
        "secret",
        "password",
        "dev",
        "test",
        "none",
        "todo",
        "xxx",
        "example",
    }
)

TOPIC_VESSEL_DETECTION = "cv.vessel-detection.v1"
TOPIC_CONTAINER_CODE = "cv.container-code.v1"
TOPIC_HULL_NAME = "cv.hull-name.v1"
TOPIC_DARK_VESSEL = "cv.dark-vessel.v1"
TOPIC_CAMERA_HEALTH = "cv.camera-health.v1"


@dataclass(frozen=True)
class CameraConfig:
    camera_id: str
    rtsp_url: str
    role: str  # "vessel" | "gate"
    target_fps: float = 3.0
    calibration_file: str | None = None


@dataclass
class ServiceConfig:
    producer: str
    key_epoch: int
    principal_id: str
    principal_role: str
    signing_key: SigningKey
    sink: str  # "kafka" | "file"
    kafka_bootstrap: str | None
    spool_file: str | None
    cameras: list[CameraConfig]
    detection_enabled: bool
    weights_dir: str
    vessel_model: str | None
    vessel_model_version: str | None
    gate_model: str | None
    gate_model_version: str | None
    detector_head: str
    extended_classes: bool
    min_confidence: float
    low_conf_streak_threshold: int
    ais_enabled: bool
    reference_lat: float
    reference_lon: float
    calibrations: dict[str, CameraCalibration] = field(default_factory=dict)
    key_directory_path: str | None = None
    api_host: str = "0.0.0.0"
    api_port: int = 8080
    # Deployment profile: "production" (also the fail-closed default when
    # CV_ENV is unset) or an explicitly non-production value such as
    # "development"/"test".
    cv_env: str = "production"
    # Keycloak RS256 verification coordinates for the management API. All
    # three are set together or not at all (enforced at boot).
    keycloak_jwks_url: str | None = None
    keycloak_issuer: str | None = None
    keycloak_audience: str | None = None

    @property
    def production(self) -> bool:
        return self.cv_env == "production"

    @property
    def auth_configured(self) -> bool:
        return self.keycloak_jwks_url is not None

    @property
    def cameras_by_role(self):
        vessel = [c for c in self.cameras if c.role == "vessel"]
        gate = [c for c in self.cameras if c.role == "gate"]
        return vessel, gate


def _getenv_required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise BootError(f"missing required env var {name}")
    return value


def load_signing_key(producer: str, epoch: int) -> SigningKey:
    """Load the Ed25519 signing key; refuse placeholder or missing secrets."""
    seed_b64 = os.environ.get("CV_SIGNING_KEY", "").strip()
    key_path = os.environ.get("CV_SIGNING_KEY_PATH", "").strip()
    if not seed_b64 and key_path:
        if not os.path.isfile(key_path) or os.path.islink(key_path):
            raise BootError(f"CV_SIGNING_KEY_PATH unreadable: {key_path}")
        with open(key_path, "r", encoding="utf-8") as fh:
            seed_b64 = fh.read().strip()
    if seed_b64.lower() in PLACEHOLDER_SECRETS:
        raise BootError("refusing placeholder signing secret")
    try:
        seed = b64url_decode(seed_b64)
    except ValueError as exc:
        raise BootError("CV_SIGNING_KEY is not base64url (no padding)") from exc
    if len(seed) != 32:
        raise BootError("CV_SIGNING_KEY must decode to a 32-byte Ed25519 seed")
    if not any(seed):
        raise BootError("refusing all-zeros signing seed")
    return SigningKey.from_seed_b64(producer, epoch, seed_b64)


def load_cameras() -> list[CameraConfig]:
    """CV_CAMERAS is a JSON array:
    ``[{"id":"cam-apapa-1","rtsp":"rtsp://...","role":"vessel","fps":3,
       "calibration":"calibration/cam-apapa-1.json"}]``"""
    raw = os.environ.get("CV_CAMERAS", "").strip()
    if not raw:
        return []
    try:
        items = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise BootError(f"CV_CAMERAS is not valid JSON: {exc}") from exc
    if not isinstance(items, list):
        raise BootError("CV_CAMERAS must be a JSON array")
    cameras = []
    for item in items:
        try:
            role = item["role"]
            if role not in ("vessel", "gate"):
                raise ValueError(f"bad role {role!r}")
            cameras.append(
                CameraConfig(
                    camera_id=item["id"],
                    rtsp_url=item["rtsp"],
                    role=role,
                    target_fps=float(item.get("fps", 3.0)),
                    calibration_file=item.get("calibration"),
                )
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise BootError(f"malformed camera entry {item!r}: {exc}") from exc
    return cameras


def load_config() -> ServiceConfig:
    # Fail-closed profile resolution: an unset CV_ENV is production.
    cv_env = os.environ.get("CV_ENV", "").strip().lower() or "production"
    production = cv_env == "production"

    producer = os.environ.get("CV_PRODUCER_NAME", "blueeconomy-cv-service")
    epoch = int(os.environ.get("CV_KEY_EPOCH", "0"))
    signing_key = load_signing_key(producer, epoch)

    sink = os.environ.get("CV_SINK", "kafka").lower()
    if sink not in ("kafka", "file"):
        raise BootError(f"CV_SINK must be kafka|file, got {sink!r}")
    if production and sink == "file":
        # The JSONL spool is a store-and-forward edge/dev sink, never the
        # terminal event store: in production events must reach Kafka.
        raise BootError(
            "CV_SINK=file is refused in the production profile (CV_ENV=production); "
            "configure CV_SINK=kafka with KAFKA_BOOTSTRAP_SERVERS"
        )
    kafka_bootstrap = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "").strip() or None
    spool_file = os.environ.get("CV_SPOOL_FILE", "").strip() or None
    if sink == "kafka" and not kafka_bootstrap:
        raise BootError("KAFKA_BOOTSTRAP_SERVERS required when CV_SINK=kafka")
    if sink == "file" and not spool_file:
        raise BootError("CV_SPOOL_FILE required when CV_SINK=file")

    keycloak_jwks_url = os.environ.get("KEYCLOAK_JWKS_URL", "").strip() or None
    keycloak_issuer = os.environ.get("KEYCLOAK_ISSUER", "").strip() or None
    keycloak_audience = os.environ.get("KEYCLOAK_EXPECTED_AUDIENCE", "").strip() or None
    keycloak_set = [
        v is not None
        for v in (keycloak_jwks_url, keycloak_issuer, keycloak_audience)
    ]
    if any(keycloak_set) and not all(keycloak_set):
        raise BootError(
            "KEYCLOAK_JWKS_URL, KEYCLOAK_ISSUER and KEYCLOAK_EXPECTED_AUDIENCE "
            "must be configured together"
        )
    if production and not all(keycloak_set):
        raise BootError(
            "production profile requires KEYCLOAK_JWKS_URL, KEYCLOAK_ISSUER and "
            "KEYCLOAK_EXPECTED_AUDIENCE for management-API authentication"
        )

    cameras = load_cameras()
    detection_enabled = os.environ.get("CV_DETECTION_ENABLED", "true").lower() in (
        "1", "true", "yes",
    )
    weights_dir = os.environ.get("CV_WEIGHTS_DIR", "weights")
    detector_head = os.environ.get("CV_DETECTOR_HEAD", "yolox")
    vessel_model = os.environ.get("CV_VESSEL_MODEL", "yolox-s-int8.onnx") or None
    gate_model = os.environ.get("CV_GATE_MODEL", "") or None

    vessel_version = gate_version = None
    if detection_enabled:
        if any(c.role == "vessel" for c in cameras):
            if not vessel_model:
                raise BootError("WEIGHTS_REQUIRED: CV_VESSEL_MODEL unset")
            vessel_path = os.path.join(weights_dir, vessel_model)
            # Raises DetectorError (WEIGHTS_REQUIRED ...) on failure -> boot refuses.
            vessel_version = verify_weights(vessel_path)
        if any(c.role == "gate" for c in cameras):
            if not gate_model:
                raise BootError("WEIGHTS_REQUIRED: CV_GATE_MODEL unset for gate cameras")
            gate_version = verify_weights(os.path.join(weights_dir, gate_model))

    calibrations: dict[str, CameraCalibration] = {}
    for cam in cameras:
        if cam.calibration_file:
            try:
                calibrations[cam.camera_id] = CameraCalibration.load(cam.calibration_file)
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                raise BootError(
                    f"calibration load failed for {cam.camera_id}: {exc}"
                ) from exc

    ais_enabled = os.environ.get("CV_AIS_ENABLED", "true").lower() in ("1", "true", "yes")
    key_directory_path = os.environ.get("KEY_DIRECTORY_PATH", "").strip() or None
    if ais_enabled and not key_directory_path:
        raise BootError("KEY_DIRECTORY_PATH required when CV_AIS_ENABLED=true")
    if ais_enabled and sink == "kafka" and not kafka_bootstrap:
        raise BootError("AIS consumption requires KAFKA_BOOTSTRAP_SERVERS")

    return ServiceConfig(
        producer=producer,
        key_epoch=epoch,
        principal_id=os.environ.get("CV_PRINCIPAL_ID", "cv-service"),
        principal_role=os.environ.get("CV_PRINCIPAL_ROLE", "cv-producer"),
        signing_key=signing_key,
        sink=sink,
        kafka_bootstrap=kafka_bootstrap,
        spool_file=spool_file,
        cameras=cameras,
        detection_enabled=detection_enabled,
        weights_dir=weights_dir,
        vessel_model=vessel_model,
        vessel_model_version=vessel_version,
        gate_model=gate_model,
        gate_model_version=gate_version,
        detector_head=detector_head,
        extended_classes=os.environ.get("CV_EXTENDED_CLASSES", "false").lower()
        in ("1", "true", "yes"),
        min_confidence=float(os.environ.get("CV_MIN_CONFIDENCE", "0.35")),
        low_conf_streak_threshold=int(os.environ.get("CV_LOW_CONF_STREAK", "10")),
        ais_enabled=ais_enabled,
        reference_lat=float(os.environ.get("CV_REFERENCE_LAT", "6.45")),
        reference_lon=float(os.environ.get("CV_REFERENCE_LON", "3.40")),
        calibrations=calibrations,
        key_directory_path=key_directory_path,
        api_host=os.environ.get("CV_API_HOST", "0.0.0.0"),
        api_port=int(os.environ.get("CV_API_PORT", "8080")),
        cv_env=cv_env,
        keycloak_jwks_url=keycloak_jwks_url,
        keycloak_issuer=keycloak_issuer,
        keycloak_audience=keycloak_audience,
    )
