"""Optional OpenTelemetry tracing.

If the OpenTelemetry SDK is installed and OTEL_EXPORTER_OTLP_ENDPOINT is set, every pattern run,
retrieval and LLM call becomes a span (send them to the agent-observability-stack collector to see
them in Langfuse, Opik, MLflow, Laminar or Jaeger). Otherwise spans are no-ops.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

_tracer = None


def _init():
    global _tracer
    if _tracer is not None or not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        return
    provider = TracerProvider(resource=Resource.create({"service.name": os.getenv("OTEL_SERVICE_NAME", "rag-patterns-lab")}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer("rag_core")


@contextmanager
def span(name: str, attributes: dict | None = None):
    _init()
    if _tracer is None:
        yield None
        return
    with _tracer.start_as_current_span(name) as s:
        for k, v in (attributes or {}).items():
            if v is not None:
                s.set_attribute(k, v if isinstance(v, (str, bool, int, float)) else str(v))
        yield s


def flush():
    if _tracer is None:
        return
    from opentelemetry import trace
    provider = trace.get_tracer_provider()
    if hasattr(provider, "force_flush"):
        provider.force_flush()
