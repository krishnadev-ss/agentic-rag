from __future__ import annotations

from time import perf_counter
from typing import Any, Dict, Iterable, List, Optional

from app.core.utils import clamp, utc_now
from app.schemas.api import TraceEvent
from app.schemas.llm import UsageRecord


def start_timer() -> float:
    return perf_counter()


def elapsed_ms(started_at: float) -> float:
    return round((perf_counter() - started_at) * 1000, 2)


def build_trace_event(
    step: str,
    status: str,
    latency_ms: float = 0.0,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return TraceEvent(
        step=step,
        status=status,
        latency_ms=latency_ms,
        details=details or {},
        timestamp=utc_now(),
    ).model_dump()


def aggregate_usage(records: Iterable[UsageRecord]) -> Dict[str, Any]:
    usage_list: List[UsageRecord] = list(records)
    return {
        "calls": len(usage_list),
        "models": sorted({record.model for record in usage_list}),
        "input_tokens": sum(record.input_tokens for record in usage_list),
        "output_tokens": sum(record.output_tokens for record in usage_list),
        "total_tokens": sum(record.total_tokens for record in usage_list),
    }


def confidence_from_signals(*signals: float) -> float:
    if not signals:
        return 0.0
    return round(clamp(sum(signals) / len(signals), 0.0, 1.0), 3)
