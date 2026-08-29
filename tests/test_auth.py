"""Management-API authentication (Keycloak RS256) and production-profile
boot gates: CV_SINK=file refusal, mandatory Keycloak coordinates."""

import base64
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from fastapi.testclient import TestClient

from cvservice.auth import AuthError, KeycloakAuthenticator, KeycloakConfig
from cvservice.api import create_app
from cvservice.config import BootError, load_config
from cvservice.health import HealthMonitor

ISSUER = "https://keycloak.example/realms/blueeconomy"
AUDIENCE = "cv-service"


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _int_b64url(value: int) -> str:
    return _b64url(value.to_bytes((value.bit_length() + 7) // 8, "big"))


@pytest.fixture
def jwks_server():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    numbers = key.public_key().public_numbers()
    document = {
        "keys": [
            {
                "kid": "realm-key-1",
                "kty": "RSA",
                "alg": "RS256",
                "use": "sig",
                "n": _int_b64url(numbers.n),
                "e": _int_b64url(numbers.e),
            }
        ]
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps(document).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield key, f"http://127.0.0.1:{server.server_port}/jwks"
    server.shutdown()
    thread.join()


def _sign(key, claims: dict, kid: str = "realm-key-1", alg: str = "RS256") -> str:
    header = _b64url(json.dumps({"alg": alg, "kid": kid, "typ": "JWT"}).encode())
    payload = _b64url(json.dumps(claims).encode())
    signature = key.sign(
        f"{header}.{payload}".encode(), padding.PKCS1v15(), hashes.SHA256()
    )
    return f"{header}.{payload}.{_b64url(signature)}"


def _claims(**overrides):
    claims = {
        "iss": ISSUER,
        "sub": "service-account-cv-ops",
        "aud": [AUDIENCE],
        "exp": int(time.time()) + 300,
        "iat": int(time.time()),
    }
    claims.update(overrides)
    return claims


@pytest.fixture
def authenticator(jwks_server):
    _, jwks_url = jwks_server
    # The production URL gate (https-only) is validated separately; the
    # authenticator itself is URL-scheme agnostic so tests can use a local
    # cleartext fixture server.
    return KeycloakAuthenticator(
        KeycloakConfig(jwks_url=jwks_url, issuer=ISSUER, audience=AUDIENCE)
    )


def test_config_requires_https_coordinates():
    with pytest.raises(ValueError):
        KeycloakConfig(
            jwks_url="http://keys.example/jwks", issuer=ISSUER, audience=AUDIENCE
        ).validate()
    with pytest.raises(ValueError):
        KeycloakConfig(
            jwks_url="https://keys.example/jwks",
            issuer="http://insecure.example",
            audience=AUDIENCE,
        ).validate()


def test_valid_token_accepted(jwks_server, authenticator):
    key, _ = jwks_server
    authenticator.authenticate("Bearer " + _sign(key, _claims()))


def test_valid_token_via_azp_accepted(jwks_server, authenticator):
    key, _ = jwks_server
    authenticator.authenticate(
        "Bearer " + _sign(key, _claims(aud=["other"], azp=AUDIENCE))
    )


@pytest.mark.parametrize(
    "claims",
    [
        _claims(exp=int(time.time()) - 60),  # expired
        {k: v for k, v in _claims().items() if k != "exp"},  # no expiry
        _claims(aud=["someone-else"]),  # wrong audience
        _claims(iss="https://evil.example/realms/blueeconomy"),  # wrong issuer
        _claims(sub=""),  # empty subject
        _claims(nbf=int(time.time()) + 600),  # not yet valid
    ],
)
def test_bad_claims_rejected(jwks_server, authenticator, claims):
    key, _ = jwks_server
    with pytest.raises(AuthError):
        authenticator.authenticate("Bearer " + _sign(key, claims))


def test_garbage_tokens_rejected(authenticator):
    for header in (None, "", "Basic abc", "Bearer", "Bearer not-a-jwt",
                   "Bearer a.b.c", "Bearer .."):
        with pytest.raises(AuthError):
            authenticator.authenticate(header)


def test_unknown_key_rejected(jwks_server, authenticator):
    other_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    with pytest.raises(AuthError):
        authenticator.authenticate("Bearer " + _sign(other_key, _claims()))
    with pytest.raises(AuthError):
        key, _ = jwks_server
        authenticator.authenticate(
            "Bearer " + _sign(key, _claims(), kid="unknown-kid")
        )


def test_unreachable_jwks_refuses_startup():
    with pytest.raises(AuthError):
        KeycloakAuthenticator(
            KeycloakConfig(
                jwks_url="https://keys.invalid/jwks",
                issuer=ISSUER,
                audience=AUDIENCE,
            )
        )


def _config(authenticator_present: bool):
    from cvservice.config import ServiceConfig
    from cvservice.envelope import SigningKey

    return ServiceConfig(
        producer="blueeconomy-cv-service",
        key_epoch=0,
        principal_id="cv-service",
        principal_role="cv-producer",
        signing_key=SigningKey.generate("blueeconomy-cv-service", 0),
        sink="kafka",
        kafka_bootstrap="localhost:9092",
        spool_file=None,
        cameras=[],
        detection_enabled=False,
        weights_dir="weights",
        vessel_model=None,
        vessel_model_version=None,
        gate_model=None,
        gate_model_version=None,
        detector_head="yolox",
        extended_classes=False,
        min_confidence=0.35,
        low_conf_streak_threshold=10,
        ais_enabled=False,
        reference_lat=6.45,
        reference_lon=3.40,
        keycloak_jwks_url="https://keys.example/jwks" if authenticator_present else None,
        keycloak_issuer=ISSUER if authenticator_present else None,
        keycloak_audience=AUDIENCE if authenticator_present else None,
    )


def test_management_routes_require_token(jwks_server, authenticator):
    key, _ = jwks_server
    app = create_app(_config(True), HealthMonitor(), authenticator=authenticator)
    client = TestClient(app)
    assert client.get("/cameras").status_code == 401
    assert client.get("/config-summary").status_code == 401
    assert client.get("/cameras", headers={"Authorization": "Bearer garbage"}).status_code == 401
    token = _sign(key, _claims())
    assert client.get("/cameras", headers={"Authorization": f"Bearer {token}"}).status_code == 200
    assert client.get("/config-summary", headers={"Authorization": f"Bearer {token}"}).status_code == 200
    expired = _sign(key, _claims(exp=int(time.time()) - 60))
    assert client.get("/cameras", headers={"Authorization": f"Bearer {expired}"}).status_code == 401


def test_health_routes_public_and_honest(authenticator):
    health = HealthMonitor()
    app = create_app(_config(True), health, authenticator=authenticator)
    client = TestClient(app)
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200
    health.register("cam-1")
    health.mark_down("cam-1", "rtsp unreachable")
    response = client.get("/readyz")
    assert response.json()["ready"] is False
    assert response.status_code == 503
    assert client.get("/healthz").status_code == 503


def test_create_app_fail_closed_without_authenticator():
    with pytest.raises(BootError):
        create_app(_config(True), HealthMonitor(), authenticator=None)


def _base_env(tmp_path, **overrides):
    seed = base64.urlsafe_b64encode(os.urandom(32)).rstrip(b"=").decode()
    env = {
        "CV_SIGNING_KEY": seed,
        "CV_CAMERAS": "[]",
        "CV_AIS_ENABLED": "false",
        "CV_DETECTION_ENABLED": "false",
        "CV_SINK": "kafka",
        "KAFKA_BOOTSTRAP_SERVERS": "localhost:9092",
    }
    env.update(overrides)
    return env


@pytest.fixture
def hermetic_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith(("CV_", "KAFKA_", "KEY_DIRECTORY", "KEYCLOAK_")):
            monkeypatch.delenv(key, raising=False)
    return monkeypatch


def _setenv(monkeypatch, env):
    for key, value in env.items():
        monkeypatch.setenv(key, value)


def test_production_refuses_file_sink(tmp_path, hermetic_env):
    _setenv(
        hermetic_env,
        _base_env(tmp_path, CV_SINK="file", CV_SPOOL_FILE=str(tmp_path / "s.jsonl")),
    )
    # CV_ENV unset == production (fail-closed default).
    with pytest.raises(BootError, match="CV_SINK=file"):
        load_config()
    hermetic_env.setenv("CV_ENV", "production")
    with pytest.raises(BootError, match="CV_SINK=file"):
        load_config()


def test_production_requires_keycloak_coordinates(tmp_path, hermetic_env):
    _setenv(hermetic_env, _base_env(tmp_path))
    with pytest.raises(BootError, match="KEYCLOAK"):
        load_config()
    hermetic_env.setenv("CV_ENV", "production")
    with pytest.raises(BootError, match="KEYCLOAK"):
        load_config()


def test_partial_keycloak_coordinates_refused_everywhere(tmp_path, hermetic_env):
    _setenv(
        hermetic_env,
        _base_env(
            tmp_path,
            CV_ENV="development",
            KEYCLOAK_JWKS_URL="https://keys.example/jwks",
        ),
    )
    with pytest.raises(BootError, match="together"):
        load_config()


def test_production_boot_ok_with_kafka_and_keycloak(tmp_path, hermetic_env):
    _setenv(
        hermetic_env,
        _base_env(
            tmp_path,
            KEYCLOAK_JWKS_URL="https://keys.example/jwks",
            KEYCLOAK_ISSUER=ISSUER,
            KEYCLOAK_EXPECTED_AUDIENCE=AUDIENCE,
        ),
    )
    config = load_config()
    assert config.production
    assert config.auth_configured
    assert config.sink == "kafka"


def test_development_allows_file_spool_without_keycloak(tmp_path, hermetic_env):
    _setenv(
        hermetic_env,
        _base_env(
            tmp_path,
            CV_ENV="development",
            CV_SINK="file",
            CV_SPOOL_FILE=str(tmp_path / "s.jsonl"),
            KAFKA_BOOTSTRAP_SERVERS="",
        ),
    )
    config = load_config()
    assert not config.production
    assert not config.auth_configured
    assert config.sink == "file"
