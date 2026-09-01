# Security Posture — blueeconomy-cv-service

Phase 11 security audit (branch `phase11/security`).

## Controls verified
- **Secrets**: working-tree scan clean.
- **HTTP surface**: only `/healthz` and `/readyz` (no mutating routes) — no authz surface; detections flow outbound via signed Kafka envelopes only.
- **Fail-closed**: refuses boot without model, Kafka, and Ed25519 signing key; never emits synthetic detections.
- **Key handling**: placeholder/permissive refusals as in sibling services.

## Fixes this phase
- **CRITICAL**: `CV_ALLOW_PERMISSIVE_KEY_FILE` escape hatch now hard-refuses when `ENV=production`. Regression test added.

## Residuals
- Model weights provenance verification is out of scope; run `pip-audit` in CI.
