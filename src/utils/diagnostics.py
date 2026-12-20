from __future__ import annotations

from concurrent.futures import Executor, Future
from contextvars import ContextVar, copy_context
from typing import Any, Callable


_case_id: ContextVar[str | None] = ContextVar("diagnostic_case_id", default=None)
_stage: ContextVar[str | None] = ContextVar("diagnostic_stage", default=None)
_events: ContextVar[list[dict[str, Any]] | None] = ContextVar("diagnostic_events", default=None)
_blocked: ContextVar[list[dict[str, Any]] | None] = ContextVar("blocked_requests", default=None)

# Statuses that mean the server refused the client, as opposed to failing on its own.
BLOCKING_HTTP_STATUSES = frozenset({401, 403, 407, 429, 451})


def start_diagnostics(case_id: str) -> None:
    _case_id.set(case_id)
    _stage.set(None)
    _events.set([])
    _blocked.set([])


def set_stage(stage: str | None) -> None:
    """Label the pipeline stage of the calls that follow (telemetry per stage)."""
    _stage.set(stage)


def current_case_id() -> str | None:
    return _case_id.get()


def current_stage() -> str | None:
    return _stage.get()


def submit_in_context(executor: Executor, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future:
    """Submit ``fn`` so that it records into the submitting case's diagnostics.

    Worker threads start with an empty context, so without this the per-case
    event lists are invisible to them and everything they record is dropped.
    """
    return executor.submit(copy_context().run, fn, *args, **kwargs)


def record_fallback(
    component: str,
    exception: BaseException,
    fallback_used: str,
    *,
    case_id: str | None = None,
    claim_id: str | None = None,
    uncertainty: bool = True,
) -> dict[str, Any]:
    event = {
        "component": component,
        "case_id": case_id or _case_id.get(),
        "claim_id": claim_id,
        "exception_category": type(exception).__name__,
        "fallback_used": fallback_used,
        "uncertainty": uncertainty,
    }
    status = http_status_of(exception)
    if status is not None:
        event["http_status"] = status
    events = _events.get()
    if events is not None:
        events.append(event)
    return event


def http_status_of(exception: BaseException | None) -> int | None:
    if exception is None:
        return None
    status = getattr(exception, "status_code", None)
    if status is None:
        status = getattr(getattr(exception, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def record_blocked_request(
    service: str,
    *,
    exception: BaseException | None = None,
    status: int | None = None,
    reason: str | None = None,
    target: str | None = None,
    query: str | None = None,
    claim_id: str | None = None,
    outcome: str | None = None,
) -> dict[str, Any] | None:
    """Record a request that an external service refused.

    A refusal is an HTTP status in ``BLOCKING_HTTP_STATUSES`` or a rate-limit
    exception. Any other failure is ignored and None is returned, so callers
    can pass every exception they catch. Pass ``reason`` explicitly to record a
    request that was never sent because of an earlier refusal.
    """
    if status is None:
        status = http_status_of(exception)
    if reason is None:
        reason = _block_reason(status, exception)
    if reason is None:
        return None
    event = {
        "service": service,
        "case_id": _case_id.get(),
        "claim_id": claim_id,
        "http_status": status,
        "reason": reason,
        "target": target,
        "query": query,
        "outcome": outcome,
    }
    events = _blocked.get()
    if events is not None:
        events.append(event)
    return event


def _block_reason(status: int | None, exception: BaseException | None) -> str | None:
    if status in BLOCKING_HTTP_STATUSES:
        return f"http_{status}"
    if exception is not None and "ratelimit" in type(exception).__name__.lower():
        return "rate_limited"
    return None


def diagnostic_events() -> list[dict[str, Any]]:
    return list(_events.get() or [])


def blocked_request_events() -> list[dict[str, Any]]:
    return list(_blocked.get() or [])


def diagnostic_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    for event in diagnostic_events():
        component = str(event["component"])
        counts[component] = counts.get(component, 0) + 1
    return counts
