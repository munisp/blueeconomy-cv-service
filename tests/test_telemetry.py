"""Phase-7 OTel tests: disabled-mode boot, propagation round-trip, tenant baggage."""

from __future__ import annotations

import pytest
from opentelemetry import baggage, context, trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from cvservice import telemetry
from cvservice.config import CameraConfig, ServiceConfig
from cvservice.health import HealthMonitor


@pytest.fixture()
def memory_exporter():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter, provider


def _app():
    from cvservice.api import create_app
    from cvservice.envelope import SigningKey

    config = ServiceConfig(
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
    )
    return create_app(config, HealthMonitor())


def test_disabled_by_default_without_endpoint(monkeypatch):
    monkeypatch.delenv(telemetry.ENDPOINT_ENV, raising=False)
    assert telemetry.telemetry_enabled() is False
    # Disabled init is a no-op and must not break app construction.
    assert telemetry.init_telemetry(_app(), service_name="t", version="0") is False
    # Tracers remain no-op and usable.
    with telemetry.get_tracer().start_as_current_span("noop") as span:
        assert span.is_recording() is False


def test_disabled_mode_requests_succeed(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.delenv(telemetry.ENDPOINT_ENV, raising=False)
    client = TestClient(_app())
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200


def test_propagation_round_trip(memory_exporter):
    exporter, provider = memory_exporter
    tracer = provider.get_tracer("test")
    with tracer.start_as_current_span("producer") as span:
        ctx = baggage.set_baggage("tenant.id", "tenant-42")
        ctx = baggage.set_baggage("agency", "NIWA", context=ctx)
        token = context.attach(ctx)
        try:
            carrier: dict[str, str] = {}
            telemetry.inject_context(carrier)
        finally:
            context.detach(token)
        expected_trace_id = span.get_span_context().trace_id

    assert "traceparent" in carrier
    assert "baggage" in carrier
    extracted = telemetry.extract_context(carrier)
    remote = trace.get_current_span(extracted).get_span_context()
    assert remote.trace_id == expected_trace_id
    assert baggage.get_baggage("tenant.id", context=extracted) == "tenant-42"
    assert baggage.get_baggage("agency", context=extracted) == "NIWA"
    # A child span created under the extracted context joins the same trace.
    with tracer.start_as_current_span("consumer", context=extracted) as child:
        assert child.get_span_context().trace_id == expected_trace_id


def test_tenant_baggage_becomes_span_attributes(memory_exporter):
    exporter, provider = memory_exporter
    from fastapi.testclient import TestClient
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    app = _app()
    FastAPIInstrumentor().instrument_app(
        app, server_request_hook=telemetry.tenant_server_request_hook
    )
    tracer_provider = trace.get_tracer_provider()
    trace.set_tracer_provider(provider)
    try:
        client = TestClient(app)
        response = client.get(
            "/healthz", headers={"baggage": "tenant.id=tenant-42,agency=NIWA"}
        )
        assert response.status_code == 200
    finally:
        FastAPIInstrumentor().uninstrument_app(app)
        trace.set_tracer_provider(tracer_provider)

    spans = exporter.get_finished_spans()
    server_spans = [s for s in spans if s.kind == trace.SpanKind.SERVER]
    assert server_spans, "server span expected"
    server_span = server_spans[0]
    assert server_span.attributes["tenant.id"] == "tenant-42"
    assert server_span.attributes["agency"] == "NIWA"


def test_no_baggage_no_attributes(memory_exporter):
    exporter, provider = memory_exporter
    span = provider.get_tracer("t").start_span("s")
    telemetry.tenant_server_request_hook(span, {"headers": []})
    assert not span.attributes


def test_drop_counting_exporter_never_raises():
    class FailingExporter:
        def export(self, spans):
            raise ConnectionError("collector down")

        def shutdown(self):
            pass

        def force_flush(self, timeout_millis=5000):
            return False

    counts = []

    class Counter:
        def add(self, n):
            counts.append(n)

    wrapped = telemetry._DropCountingSpanExporter(FailingExporter(), Counter())
    result = wrapped.export([object(), object()])
    from opentelemetry.sdk.trace.export import SpanExportResult

    assert result is SpanExportResult.FAILURE
    assert counts == [2]
