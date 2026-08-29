"""Signed-envelope tests: JCS vectors, sign/verify round-trip, fail-closed
verification per envelope-signature.md §4."""

import copy
import json
import os

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from cvservice.envelope import (
    SignatureError,
    SigningKey,
    b64url_decode,
    build_envelope,
    sign_envelope,
    verify_envelope,
    _payload_bytes,
)
from cvservice import jcs

CONTRACTS_FIXTURE = (
    "/mnt/agents/output/blueeconomy-review/repos/"
    "blueeconomy-contracts/fixtures/geo/geo.vessel-position.v1.json"
)


def make_key(producer="blueeconomy-cv-service", epoch=0):
    return SigningKey.generate(producer, epoch)


def make_directory(key):
    return {
        key.kid: Ed25519PublicKey.from_public_bytes(b64url_decode(key.public_key_b64()))
    }


def make_envelope():
    return build_envelope(
        event_type="cv.vessel-detection.v1",
        resource_type="VesselDetected",
        resource={"cameraId": "cam-1", "confidence": 0.87, "trackId": "7"},
        producer="blueeconomy-cv-service",
        principal_id="p-1",
        principal_role="cv-producer",
    )


class TestJcs:
    @pytest.mark.parametrize(
        "value,expected",
        [
            ({"b": 1, "a": 2}, '{"a":2,"b":1}'),
            ({"x": [1.5, None, True, "a\nb"]}, '{"x":[1.5,null,true,"a\\nb"]}'),
            ({"n": 0.000001}, '{"n":0.000001}'),
            ({"n": 1.5e-7}, '{"n":1.5e-7}'),
            ({"n": 1e21}, '{"n":1e+21}'),
            ({"n": 42}, '{"n":42}'),
            ({"n": 100.0}, '{"n":100}'),
            ({"é": "ü"}, '{"é":"ü"}'),  # non-ASCII raw, never \u-escaped
            ({"s": 'q"u'}, '{"s":"q\\"u"}'),
        ],
    )
    def test_vectors(self, value, expected):
        assert jcs.canonicalize_str(value) == expected

    def test_utf16_sort_order(self):
        # UTF-16 code-unit order: 'Z'(0x5A) < 'a'(0x61) < astral char
        # (first surrogate 0xD800) < U+FFFF. Note U+FFFF sorts AFTER the
        # surrogate lead — this is where code-point ordering would diverge.
        assert jcs.canonicalize_str({"a": 1, "Z": 2, "\U00010000": 3, "￿": 4}) == (
            '{"Z":2,"a":1,"𐀀":3,"￿":4}'
        )

    def test_rejects_out_of_range(self):
        with pytest.raises(ValueError):
            jcs.canonicalize({"n": 2**60})
        with pytest.raises(ValueError):
            jcs.canonicalize({"n": float("nan")})

    @pytest.mark.skipif(
        not os.path.isfile(CONTRACTS_FIXTURE),
        reason="contracts fixture not available",
    )
    def test_interop_with_fleet_fixture(self):
        # Our JCS of the canonical geo.vessel-position.v1 fixture (minus
        # signature) must byte-equal the signed payload segment.
        envelope = json.load(open(CONTRACTS_FIXTURE))
        _, payload, _ = envelope["provenance"]["signature"].split(".")
        import base64

        expected = base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
        assert _payload_bytes(envelope) == expected


class TestSignVerify:
    def test_round_trip(self):
        key = make_key()
        signed = sign_envelope(make_envelope(), key)
        assert verify_envelope(signed, make_directory(key)) == key.kid

    def test_tampered_field_rejected_payload_mismatch(self):
        key = make_key()
        signed = sign_envelope(make_envelope(), key)
        bad = copy.deepcopy(signed)
        bad["classification"] = "SECRET"
        with pytest.raises(SignatureError, match="payload-mismatch"):
            verify_envelope(bad, make_directory(key))

    def test_tampered_provenance_member_rejected(self):
        key = make_key()
        signed = sign_envelope(make_envelope(), key)
        bad = copy.deepcopy(signed)
        bad["provenance"]["principalRole"] = "admin"
        with pytest.raises(SignatureError, match="payload-mismatch"):
            verify_envelope(bad, make_directory(key))

    def test_unknown_kid_rejected(self):
        key = make_key()
        other = make_key(producer="other-producer")  # different kid entirely
        signed = sign_envelope(make_envelope(), key)
        with pytest.raises(SignatureError, match="unknown-kid"):
            verify_envelope(signed, make_directory(other))

    def test_wrong_key_invalid_signature(self):
        key, other = make_key(), make_key()
        signed = sign_envelope(make_envelope(), key)
        directory = make_directory(other)
        directory[key.kid] = directory.pop(other.kid)  # same kid, wrong key
        with pytest.raises(SignatureError, match="invalid-signature"):
            verify_envelope(signed, directory)

    def test_malformed_jws_rejected(self):
        key = make_key()
        for bad_sig in ["", "a.b", "a.b.c.d", "a..c", "!!!.b.c"]:
            env = make_envelope()
            env["provenance"]["signature"] = bad_sig
            with pytest.raises(SignatureError, match="malformed-jws"):
                verify_envelope(env, make_directory(key))

    def test_unsupported_alg_rejected(self):
        key = make_key()
        signed = sign_envelope(make_envelope(), key)
        import base64, json as js

        h, p, s = signed["provenance"]["signature"].split(".")
        header = js.dumps({"alg": "HS256", "kid": key.kid}, separators=(",", ":")).encode()
        bad_h = base64.urlsafe_b64encode(header).rstrip(b"=").decode()
        env = copy.deepcopy(signed)
        env["provenance"]["signature"] = f"{bad_h}.{p}.{s}"
        with pytest.raises(SignatureError, match="unsupported-alg"):
            verify_envelope(env, make_directory(key))
