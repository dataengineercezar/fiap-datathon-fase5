"""Prometheus metrics with no-op fallback for local tests."""

from __future__ import annotations

from typing import Any


class _NoopMetric:
    def labels(self, **_: Any) -> _NoopMetric:
        return self

    def inc(self, _: float = 1.0) -> None:
        return None

    def observe(self, _: float) -> None:
        return None


try:
    from prometheus_client import Counter, Histogram

    REQUEST_COUNT: Any = Counter(
        "datathon_requests_total",
        "Total API requests",
        ["endpoint", "status"],
    )
    REQUEST_LATENCY: Any = Histogram(
        "datathon_request_latency_seconds",
        "API request latency in seconds",
        ["endpoint"],
    )
except ImportError:
    REQUEST_COUNT = _NoopMetric()
    REQUEST_LATENCY = _NoopMetric()
