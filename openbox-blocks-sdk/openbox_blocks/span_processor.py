# openbox/span_processor.py
"""
OpenTelemetry SpanProcessor for workflow governance.

WorkflowSpanProcessor manages activity context, trace mappings, and governance
state (verdicts, abort/halt flags) for hook-level governance. Forwards spans
to fallback exporters (Jaeger, OTLP, etc.) without buffering.
"""

import contextvars
import logging
import threading
from typing import TYPE_CHECKING, Optional

from .types import Verdict, WorkflowSpanBuffer

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor

_logger = logging.getLogger(__name__)

# sync_mode's "most recently registered activity" fallback must be scoped to
# the CALLING TASK-TREE, not the whole process. A single WorkflowSpanProcessor
# is now shared by every session in a long-running agent (see
# otel_setup.ensure_opentelemetry_for_governance) — a plain instance attribute
# for "last activity key" would let one session's in-flight activity get
# picked up by a completely different, concurrently-running session's hook
# whose own trace_id didn't resolve. Confirmed in production: under real
# concurrent load, a single HTTP span's "started" stage landed on one
# session's activity while its "completed" stage landed on another's.
# A ContextVar is isolated per asyncio-Task lineage (asyncio.create_task()
# copies the current context), so two sessions started as sibling top-level
# tasks never see each other's value — unlike a shared dict/attribute.
_current_activity_key: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_current_activity_key", default=None
)


class WorkflowSpanProcessor:
    """
    SpanProcessor that manages governance state and forwards spans to exporters.

    Responsibilities:
    - Activity context storage (for hook-level governance payload building)
    - Trace → workflow/activity ID resolution (for hook → activity linkage)
    - Workflow buffer management (verdicts, approvals, abort/halt flags)
    - Span forwarding to fallback exporter (Jaeger, OTLP, etc.)

    Thread-safe via _lock for all shared state.
    """

    def __init__(
        self,
        fallback_processor: Optional["SpanProcessor"] = None,
        ignored_url_prefixes: list | None = None,
    ):
        self.fallback = fallback_processor
        self._ignored_url_prefixes = set(ignored_url_prefixes or [])
        self._buffers: dict[str, WorkflowSpanBuffer] = {}  # workflow_id -> buffer
        self._trace_to_workflow: dict[int, str] = {}  # trace_id (int) -> workflow_id
        self._trace_to_activity: dict[int, str] = {}  # trace_id (int) -> activity_id
        self._verdicts: dict[str, dict] = {}  # workflow_id -> {"verdict": Verdict, "reason": str}
        self._activity_context: dict[str, dict] = {}  # "{workflow_id}:{activity_id}" -> event data
        # "{workflow_id}:{activity_id}" -> abort reason
        self._aborted_activities: dict[str, str] = {}
        self._halt_requests: dict[str, str] = {}  # "{workflow_id}:{activity_id}" -> halt reason
        self._sync_mode: bool = False  # Set by middleware when using sync invoke()
        self._lock = threading.Lock()

    def _should_ignore_span(self, span: "ReadableSpan") -> bool:
        """Check if span should be ignored based on URL.

        Substring match rather than strict prefix — see
        http_governance_hooks._should_ignore_url for why.
        """
        if not self._ignored_url_prefixes:
            return False
        url = span.attributes.get("http.url") if span.attributes else None
        if url:
            for prefix in self._ignored_url_prefixes:
                if prefix in url:
                    return True
        return False

    # ═══════════════════════════════════════════════════════════════════════════
    # Workflow Buffer Management
    # ═══════════════════════════════════════════════════════════════════════════

    def register_workflow(self, workflow_id: str, buffer: WorkflowSpanBuffer) -> None:
        """Register buffer for a workflow."""
        with self._lock:
            self._buffers[workflow_id] = buffer

    def register_trace(
        self, trace_id: int, workflow_id: str, activity_id: str | None = None
    ) -> None:
        """Register trace_id → workflow_id (and activity_id) mapping for hook lookups."""
        with self._lock:
            self._trace_to_workflow[trace_id] = workflow_id
            if activity_id:
                self._trace_to_activity[trace_id] = activity_id

    def get_buffer(self, workflow_id: str) -> WorkflowSpanBuffer | None:
        """Retrieve buffer without removing it."""
        with self._lock:
            return self._buffers.get(workflow_id)

    def remove_buffer(self, workflow_id: str) -> WorkflowSpanBuffer | None:
        """Remove and return buffer."""
        with self._lock:
            return self._buffers.pop(workflow_id, None)

    def unregister_workflow(self, workflow_id: str) -> None:
        """Clean all state associated with a workflow to prevent memory leaks."""
        with self._lock:
            self._buffers.pop(workflow_id, None)
            self._verdicts.pop(workflow_id, None)
            for store in (self._aborted_activities, self._halt_requests, self._activity_context):
                stale = [k for k in store if k.startswith(f"{workflow_id}:")]
                for k in stale:
                    del store[k]
            stale_traces = [t for t, w in self._trace_to_workflow.items() if w == workflow_id]
            for t in stale_traces:
                del self._trace_to_workflow[t]
                self._trace_to_activity.pop(t, None)

    # ═══════════════════════════════════════════════════════════════════════════
    # Verdict Storage (workflow interceptor → activity interceptor)
    # ═══════════════════════════════════════════════════════════════════════════

    def set_verdict(
        self,
        workflow_id: str,
        verdict: Verdict,
        reason: str | None = None,
        run_id: str | None = None,
    ) -> None:
        """Store governance verdict. Called when SignalReceived returns BLOCK/HALT."""
        with self._lock:
            self._verdicts[workflow_id] = {"verdict": verdict, "reason": reason, "run_id": run_id}
            if workflow_id in self._buffers:
                self._buffers[workflow_id].verdict = verdict
                self._buffers[workflow_id].verdict_reason = reason

    def get_verdict(self, workflow_id: str) -> dict | None:
        """Get stored verdict for a workflow."""
        with self._lock:
            return self._verdicts.get(workflow_id)

    def clear_verdict(self, workflow_id: str) -> None:
        """Clear stored verdict for a workflow."""
        with self._lock:
            self._verdicts.pop(workflow_id, None)

    # ═══════════════════════════════════════════════════════════════════════════
    # Activity Context Storage (for hook-level governance)
    # ═══════════════════════════════════════════════════════════════════════════

    def set_sync_mode(self, enabled: bool) -> None:
        """Enable/disable sync mode for fallback activity context resolution."""
        with self._lock:
            self._sync_mode = enabled

    def set_activity_context(self, workflow_id: str, activity_id: str, context: dict) -> None:
        """Store ActivityStarted event data for hook-level governance payload building."""
        with self._lock:
            key = f"{workflow_id}:{activity_id}"
            self._activity_context[key] = context
        _current_activity_key.set(key)

    def get_activity_context_by_trace(self, trace_id: int) -> dict | None:
        """Look up activity context using trace_id from a child span (hook → activity linkage).

        LangGraph adaptation: when trace_id lookup fails (asyncio.Task spawns new
        OTel trace contexts), falls back to the most recently set activity context.

        Fallback strategies (in order):
        1. Primary: trace_id → workflow_id/activity_id → context (works in async mode)
        2. Single-activity: exactly one active context PROCESS-WIDE → return it
           (safe regardless of session/task boundaries — with only one candidate
           in flight anywhere, there is no other activity this trace could belong to)
        3. Sync mode: return the calling task-tree's most recently set context
           (via a ContextVar, NOT a shared attribute — see module docstring on
           _current_activity_key for why this must be task-scoped, not global)
        """
        with self._lock:
            workflow_id = self._trace_to_workflow.get(trace_id)
            activity_id = self._trace_to_activity.get(trace_id)
            if workflow_id and activity_id:
                ctx = self._activity_context.get(f"{workflow_id}:{activity_id}")
                if ctx:
                    return ctx

            # Fallback: LangGraph spawns asyncio.Tasks with new trace contexts
            if len(self._activity_context) == 1:
                last_key = list(self._activity_context.keys())[-1]
                return self._activity_context[last_key]

            # Sync mode fallback: trace_id fragments across thread pool boundary.
            # Safe under concurrent sessions because the key comes from a
            # ContextVar scoped to the calling task-tree, not a shared attribute.
            if self._sync_mode:
                current_key = _current_activity_key.get(None)
                if current_key:
                    return self._activity_context.get(current_key)
            return None

    def clear_activity_context(self, workflow_id: str, activity_id: str) -> None:
        """Clear buffered activity context after activity completes."""
        with self._lock:
            self._activity_context.pop(f"{workflow_id}:{activity_id}", None)

    # ═══════════════════════════════════════════════════════════════════════════
    # Activity Abort Signal (block subsequent hooks after BLOCK/HALT/REQUIRE_APPROVAL)
    # ═══════════════════════════════════════════════════════════════════════════

    def set_activity_abort(self, workflow_id: str, activity_id: str, reason: str) -> None:
        """Set abort flag for an activity. Subsequent hooks will raise immediately."""
        with self._lock:
            self._aborted_activities[f"{workflow_id}:{activity_id}"] = reason

    def get_activity_abort(self, workflow_id: str, activity_id: str) -> str | None:
        """Check if activity is aborted. Returns reason string or None."""
        with self._lock:
            return self._aborted_activities.get(f"{workflow_id}:{activity_id}")

    def clear_activity_abort(self, workflow_id: str, activity_id: str) -> None:
        """Clear abort flag for an activity (on retry or completion)."""
        with self._lock:
            self._aborted_activities.pop(f"{workflow_id}:{activity_id}", None)

    # ═══════════════════════════════════════════════════════════════════════════
    # Halt Request (hook → activity interceptor for HALT verdict)
    # ═══════════════════════════════════════════════════════════════════════════

    def set_halt_requested(self, workflow_id: str, activity_id: str, reason: str) -> None:
        """Hook sets this when HALT verdict received. Activity interceptor calls terminate()."""
        with self._lock:
            self._halt_requests[f"{workflow_id}:{activity_id}"] = reason

    def get_halt_requested(self, workflow_id: str, activity_id: str) -> str | None:
        """Check if HALT was requested by a hook. Returns reason or None."""
        with self._lock:
            return self._halt_requests.get(f"{workflow_id}:{activity_id}")

    def clear_halt_requested(self, workflow_id: str, activity_id: str) -> None:
        """Clear halt request flag."""
        with self._lock:
            self._halt_requests.pop(f"{workflow_id}:{activity_id}", None)

    # ═══════════════════════════════════════════════════════════════════════════
    # SpanProcessor Interface
    # ═══════════════════════════════════════════════════════════════════════════

    def on_start(self, span, parent_context=None) -> None:
        """Called when span starts. No-op."""

    def _on_ending(self, span) -> None:
        """Called when span is ending (before on_end). Required by newer OTel SDK."""

    def on_end(self, span: "ReadableSpan") -> None:
        """Called when span ends. Forward to fallback exporter only."""
        if self._should_ignore_span(span):
            if self.fallback:
                self.fallback.on_end(span)
            return

        if self.fallback:
            self.fallback.on_end(span)

    def shutdown(self) -> None:
        """Shutdown the processor."""
        if self.fallback:
            self.fallback.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """Force flush any buffered spans."""
        if self.fallback:
            return self.fallback.force_flush(timeout_millis)
        return True
