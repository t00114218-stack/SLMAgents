"""
Plane 10: Observability, Hierarchical Span Tracer, Hardware Doctor & CPU Benchmark Suite.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "Span",
    "TraceRecord",
    "TraceStore",
    "get_trace_store",
    "run_benchmark",
    "run_doctor",
]


def __getattr__(name: str) -> Any:
    if name in ("run_benchmark", "run_doctor"):
        from . import doctor

        return getattr(doctor, name)
    if name in ("Span", "TraceRecord", "TraceStore", "get_trace_store"):
        from . import tracer

        return getattr(tracer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
