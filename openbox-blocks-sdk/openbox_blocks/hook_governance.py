# openbox/hook_governance.py
"""Hook-level governance evaluation for all operation types.

Sends per-operation governance evaluations to OpenBox Core during activity
execution. Used by OTel hooks to evaluate each operation (HTTP, file I/O,
database, traced functions) at two stages: 'started' and 'completed'.

Architecture:
    1. Hook modules detect an operation and build a span_data dict
    2. Hook calls evaluate_sync() or evaluate_async()
    3. This module: looks up activity context, assembles payload, sends to API
    4. If verdict is BLOCK/HALT → raises GovernanceBlockedError
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import TYPE_CHECKING, Any

import httpx

from .client import build_auth_headers
from .identity import AgentIdentityConfig, parse_optional_agent_identity_config

if TYPE_CHECKING:
    from .span_processor import WorkflowSpanProcessor

logger = logging.getLogger(__name__)

# Error policy constants
FAIL_OPEN = "fail_open"
FAIL_CLOSED = "fail_closed"

# Module-level config (set once by configure())
_api_url: str = ""
_api_key: str = ""
_api_timeout: float = 30.0
_on_api_error: str = FAIL_OPEN
_span_processor: WorkflowSpanProcessor | None = None
_agent_identity: AgentIdentityConfig | None = None

# Persistent HTTP clients (lazy-init, thread-safe for requests)
_sync_client: httpx.Client | None = None
_async_client: httpx.AsyncClient | None = None
_async_client_loop: object | None = None


def configure(
    api_url: str,
    api_key: str,
    span_processor: WorkflowSpanProcessor,
    *,
    api_timeout: float = 30.0,
    on_api_error: str = "fail_open",
    agent_did: str | None = None,
    agent_private_key: str | None = None,
) -> None:
    """Set governance config. Called once by setup_opentelemetry_for_governance().

    Args:
        api_url: OpenBox Core API URL
        api_key: API key for authentication
        span_processor: WorkflowSpanProcessor for activity context lookup
        api_timeout: Timeout for governance API calls (seconds)
        on_api_error: Error policy — "fail_open" or "fail_closed"
        agent_did: Optional OpenBox agent DID for AIP request signing
        agent_private_key: Optional OpenBox agent private key for AIP request signing
    """
    global _api_url, _api_key, _api_timeout, _on_api_error
    global _span_processor, _sync_client, _async_client, _async_client_loop, _agent_identity
    _api_url = api_url.rstrip("/")
    _api_key = api_key
    _api_timeout = api_timeout
    _on_api_error = on_api_error
    _span_processor = span_processor
    _agent_identity = parse_optional_agent_identity_config(
        did=agent_did,
        private_key=agent_private_key,
    )
    # Reset persistent clients so they pick up new timeout/config
    _sync_client = None
    _async_client = None
    _async_client_loop = None
    logger.info("Hook-level governance configured")


def _get_sync_client() -> httpx.Client:
    """Get or create persistent sync HTTP client."""
    global _sync_client
    if _sync_client is None or _sync_client.is_closed:
        _sync_client = httpx.Client(timeout=_api_timeout)
    return _sync_client


def _get_async_client() -> httpx.AsyncClient:
    """Get or create persistent async HTTP client, bound to the current event loop.

    This module-level client can outlive a single asyncio.run() call — e.g.
    Blocks Network invokes handler(task, ctx) via a fresh asyncio.run() per
    incoming task, each getting its own event loop, while this module's
    global client persists across tasks in the same process. httpx.AsyncClient
    binds to whichever loop first uses it; reusing it from a different loop
    fails with "Event loop is closed" (observed in production on the
    second-or-later turn of a persistent session). Recreate whenever the
    running loop changed, mirroring GovernanceClient._get_client().
    """
    global _async_client, _async_client_loop
    current_loop = asyncio.get_running_loop()
    if _async_client is None or _async_client.is_closed:
        _async_client = httpx.AsyncClient(timeout=_api_timeout)
        _async_client_loop = current_loop
    elif _async_client_loop is None:
        _async_client_loop = current_loop
    elif _async_client_loop is not current_loop:
        _async_client = httpx.AsyncClient(timeout=_api_timeout)
        _async_client_loop = current_loop
    return _async_client


def is_configured() -> bool:
    """Check if hook-level governance is active."""
    return bool(_api_url and _span_processor is not None)


def get_span_processor() -> WorkflowSpanProcessor | None:
    """Return the configured span processor (or None)."""
    return _span_processor


def extract_span_context(span) -> tuple:
    """Extract (span_id_hex, trace_id_hex, parent_span_id_hex) from a span.

    Handles NonRecordingSpan, MagicMock, and missing attributes safely.
    Returns 16-char hex span_id, 32-char hex trace_id, and parent_span_id (or None).
    """
    span_ctx = (
        span.get_span_context()
        if hasattr(span, "get_span_context")
        else getattr(span, "context", None)
    )
    try:
        span_id = (
            format(span_ctx.span_id, "016x")
            if span_ctx and isinstance(span_ctx.span_id, int)
            else "0" * 16
        )
    except (AttributeError, TypeError):
        span_id = "0" * 16
    try:
        trace_id = (
            format(span_ctx.trace_id, "032x")
            if span_ctx and isinstance(span_ctx.trace_id, int)
            else "0" * 32
        )
    except (AttributeError, TypeError):
        trace_id = "0" * 32

    parent_span_id = None
    parent = getattr(span, 'parent', None)
    if parent and hasattr(parent, 'span_id') and isinstance(getattr(parent, 'span_id', None), int):
        parent_span_id = format(parent.span_id, "016x")

    return span_id, trace_id, parent_span_id


def _auth_headers(*, method: str, pathname: str, body: bytes | str | None) -> dict[str, str]:
    """Build auth headers for the exact outbound governance request."""
    return build_auth_headers(
        _api_key,
        method=method,
        pathname=pathname,
        body=body,
        agent_identity=_agent_identity,
    )


def _build_payload(
    span: Any,
    span_data: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Build governance evaluation payload from activity context + span data.

    Returns None if no activity context found (not inside a governed activity).

    Args:
        span: OTel span for the current operation
        span_data: Span data dict with hook_type, stage, and type-specific fields at root
    """
    if _span_processor is None:
        logger.debug("[GOV] _build_payload: span_processor is None — skipping")
        return None

    # Look up activity context by trace_id via SpanProcessor
    span_context = (
        span.get_span_context()
        if hasattr(span, "get_span_context")
        else getattr(span, "context", None)
    )
    if not span_context or not hasattr(span_context, "trace_id"):
        logger.debug("[GOV] _build_payload: no span context — skipping")
        return None
    if not span_data:
        # No real span content to report — sending anyway would fabricate a
        # payload that's just activity_context copied verbatim, labeled with
        # activity_context's own event_type (typically "ActivityStarted") and
        # spans=[]. Core has no way to distinguish that from a real duplicate
        # lifecycle event, and stores it as a second, contentless row.
        # Confirmed in production: get_current_time (a pure Python function
        # with zero HTTP/DB/file calls) got a phantom extra ActivityStarted
        # this way — a wrong span reached here (likely _get_httpx_http_span()
        # falling back to trace.get_current_span() across an asyncio.Task
        # boundary, per http_governance_hooks.py) whose span_data build
        # produced nothing usable.
        logger.debug("[GOV] _build_payload: no span_data — skipping (would fabricate an empty event)")
        return None

    trace_id = span_context.trace_id
    activity_context = _span_processor.get_activity_context_by_trace(trace_id)
    if activity_context is None:
        logger.debug(
            f"[GOV] _build_payload: no activity context for trace_id={trace_id} — skipping"
        )
        return None

    activity_id = activity_context.get("activity_id")

    # Tag span_data with activity_id for server-side correlation
    if activity_id and "activity_id" not in span_data:
        span_data["activity_id"] = activity_id

    # Assemble payload — send only the current span (server processes each individually)
    payload = dict(activity_context)
    payload["spans"] = [span_data]
    payload["span_count"] = 1
    payload["hook_trigger"] = True
    from .types import rfc3339_now
    payload["timestamp"] = rfc3339_now()

    # Sanitize non-serializable objects (Temporal Payload objects from activity_context)
    # Single pass: serialize with default=str and deserialize back to clean dict
    try:
        payload = json.loads(json.dumps(payload, default=str))
    except (TypeError, ValueError):
        pass

    return payload


def _resolve_activity_ids(span) -> tuple | None:
    """Resolve span → (workflow_id, activity_id) via trace_id lookup.

    Returns (workflow_id, activity_id) tuple or None if resolution fails.
    Handles NonRecordingSpan, MagicMock, and missing attributes safely.
    """
    if _span_processor is None:
        return None
    span_context = (
        span.get_span_context()
        if hasattr(span, "get_span_context")
        else getattr(span, "context", None)
    )
    if not span_context or not isinstance(getattr(span_context, "trace_id", None), int):
        return None
    activity_ctx = _span_processor.get_activity_context_by_trace(span_context.trace_id)
    if not activity_ctx or not isinstance(activity_ctx, dict):
        return None
    return activity_ctx.get("workflow_id", ""), activity_ctx.get("activity_id", "")


def _check_activity_abort(span) -> str | None:
    """Check if the activity owning this span has been aborted.

    Returns abort reason if aborted, None otherwise.
    """
    # Skip if span_processor lacks abort method (MagicMock/old processors)
    if not hasattr(_span_processor, "get_activity_abort") or not callable(
        getattr(_span_processor, "get_activity_abort", None)
    ):
        return None
    ids = _resolve_activity_ids(span)
    if not ids:
        return None
    result = _span_processor.get_activity_abort(ids[0], ids[1])
    # Ensure result is actually a string (not a MagicMock or other truthy object)
    return result if isinstance(result, str) else None


def _set_activity_abort(span, reason: str) -> None:
    """Set abort flag for the activity owning this span."""
    ids = _resolve_activity_ids(span)
    if not ids:
        return
    _span_processor.set_activity_abort(ids[0], ids[1], reason)


def _handle_verdict(data: dict[str, Any], identifier: str, span: Any = None) -> None:
    """Check API response verdict and raise GovernanceBlockedError if blocked.

    Args:
        data: Parsed JSON response from governance API
        identifier: Resource identifier for error context (URL or file path)
        span: OTel span (used to set abort flag on require_approval)
    """
    from openbox_blocks.errors import GovernanceBlockedError

    from .types import Verdict

    verdict = Verdict.from_string(data.get("verdict") or data.get("action", "continue"))
    if verdict.should_stop():
        if span:
            reason = data.get("reason", "Blocked by governance")
            ids = _resolve_activity_ids(span)
            if ids:
                _span_processor.set_activity_abort(ids[0], ids[1], reason)
                if verdict == Verdict.HALT and hasattr(_span_processor, 'set_halt_requested'):
                    _span_processor.set_halt_requested(ids[0], ids[1], reason)
        raise GovernanceBlockedError(
            verdict.value, data.get("reason", "Blocked by governance"), identifier
        )
    if verdict.requires_approval():
        if span:
            _set_activity_abort(span, data.get("reason", "Approval required"))
        raise GovernanceBlockedError(
            verdict.value,
            data.get("reason", "Approval required - blocked at hook level"),
            identifier,
        )


def _send_and_handle(response: Any, identifier: str, span: Any = None) -> None:
    """Handle governance API response (shared between sync/async).

    Args:
        response: httpx Response object
        identifier: Resource identifier for error context
        span: OTel span (passed to _handle_verdict for abort flag)
    """
    from openbox_blocks.errors import GovernanceBlockedError

    if response.status_code == 200:
        _handle_verdict(response.json(), identifier, span=span)
    elif response.status_code >= 400:
        logger.warning(f"Hook governance API error: HTTP {response.status_code}")
        if _on_api_error == FAIL_CLOSED:
            raise GovernanceBlockedError(
                "halt", f"Governance API error: HTTP {response.status_code}", identifier
            )


def evaluate_sync(
    span: Any,
    identifier: str,
    span_data: dict[str, Any] | None = None,
) -> None:
    """Synchronous governance evaluation. Blocks until verdict is received.

    Raises GovernanceBlockedError if verdict is BLOCK, HALT, or REQUIRE_APPROVAL.
    Short-circuits immediately if the activity has been aborted by a prior hook.

    Args:
        span: OTel span for the current operation
        identifier: Resource identifier (URL or file path) for error context
        span_data: Span data dict with hook_type and type-specific fields at root
    """
    if not is_configured():
        return

    from openbox_blocks.errors import GovernanceBlockedError

    # Short-circuit if activity already aborted by a prior hook verdict
    abort_reason = _check_activity_abort(span)
    if abort_reason:
        raise GovernanceBlockedError("require_approval", abort_reason, identifier)

    payload = _build_payload(span, span_data)
    if payload is None:
        return

    try:
        client = _get_sync_client()
        body = _json_body(payload)
        if os.environ.get("OPENBOX_DEBUG") == "1":
            print(
                f"[OpenBox Debug] hook request: {json.dumps(payload, indent=2, default=str)}"
            )
        response = client.post(
            f"{_api_url}/api/v1/governance/evaluate",
            content=body,
            headers=_auth_headers(
                method="POST",
                pathname="/api/v1/governance/evaluate",
                body=body,
            ),
        )
        _send_and_handle(response, identifier, span=span)

    except GovernanceBlockedError:
        raise
    except Exception as e:
        logger.warning(f"Hook governance evaluation failed: {e}")
        if _on_api_error == FAIL_CLOSED:
            raise GovernanceBlockedError(
                "halt", f"Governance evaluation error: {e}", identifier
            ) from e


async def evaluate_async(
    span: Any,
    identifier: str,
    span_data: dict[str, Any] | None = None,
) -> None:
    """Async governance evaluation. Awaits until verdict is received.

    Raises GovernanceBlockedError if verdict is BLOCK, HALT, or REQUIRE_APPROVAL.
    Short-circuits immediately if the activity has been aborted by a prior hook.

    Args:
        span: OTel span for the current operation
        identifier: Resource identifier (URL or file path) for error context
        span_data: Span data dict with hook_type and type-specific fields at root
    """
    if not is_configured():
        return

    from openbox_blocks.errors import GovernanceBlockedError

    # Short-circuit if activity already aborted by a prior hook verdict
    abort_reason = _check_activity_abort(span)
    if abort_reason:
        raise GovernanceBlockedError("require_approval", abort_reason, identifier)

    payload = _build_payload(span, span_data)
    if payload is None:
        return

    try:
        client = _get_async_client()
        body = _json_body(payload)
        if os.environ.get("OPENBOX_DEBUG") == "1":
            print(
                f"[OpenBox Debug] hook request: {json.dumps(payload, indent=2, default=str)}"
            )
        response = await client.post(
            f"{_api_url}/api/v1/governance/evaluate",
            content=body,
            headers=_auth_headers(
                method="POST",
                pathname="/api/v1/governance/evaluate",
                body=body,
            ),
        )
        _send_and_handle(response, identifier, span=span)

    except GovernanceBlockedError:
        raise
    except Exception as e:
        logger.warning(f"Hook governance evaluation failed: {e}")
        if _on_api_error == FAIL_CLOSED:
            raise GovernanceBlockedError(
                "halt", f"Governance evaluation error: {e}", identifier
            ) from e


def _json_body(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, separators=(",", ":"), default=str).encode("utf-8")
