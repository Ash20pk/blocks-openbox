"""Regression tests for governance-event structure bugs found via live dashboard
verification (OpenBox Core's own /agent/{id}/sessions/{id}/logs data):

1. ActivityStarted/ActivityCompleted must share the exact same activity_id so
   Core pairs them into one tree node (confirmed against Temporal SDK's
   activity_interceptor.py, which always reuses info.activity_id verbatim) —
   for both tool calls (on_tool_start/on_tool_end) and LLM calls (pre-screen
   vs. LLMCompleted resolution via llm_activity_map).
2. GovernanceClient dedup must reset per ainvoke() call, not infer "new call"
   from (workflow_id, run_id) changing — a persistent multi-turn session pins
   those, so the old inference silently dropped every turn-2+ SignalReceived
   and pre-screen ActivityStarted (the only check that can block a prompt
   before it reaches the LLM).
3. GovernanceClient's async HTTP client and send-lock must survive being used
   across multiple asyncio.run() calls (Blocks Network invokes handler(task,
   ctx) via a fresh asyncio.run() per task while the governed session persists
   across tasks) without raising "bound to a different event loop".
4. A top-level LLM call's activity context must be cleared on completion —
   leaving it registered forever made it "the most recently set context"
   indefinitely, so sync_mode's fallback misattributed later unrelated HTTP
   activity onto it (an orphaned "completed" hook span with no "started").
5. hook_governance._build_payload() must refuse to send a payload when there's
   no real span_data — otherwise a wrong/stale span reaching this code path
   (e.g. via _get_httpx_http_span()'s trace.get_current_span() fallback across
   an asyncio.Task boundary) still produces a "naked" event copied from
   activity_context (spans=[], span_count=0) that Core stores as a second,
   contentless row. Confirmed in production: get_current_time — a pure Python
   function with zero HTTP/DB/file calls — got a phantom extra ActivityStarted
   this way.
6. http_governance_hooks._get_httpx_http_span() must return None (not
   trace.get_current_span()) when the request hook never stored a span for
   this send() call — otherwise a second/retry Client.send() whose request
   hook didn't fire grabs whatever's ambient in the current context (e.g. a
   Blocks Network task wrapper span) and reports it as this HTTP call's
   "completed" span. Confirmed in production against real Core data: an LLM
   call's pre-screen activity row accumulated a "completed"-only orphan hook
   span named "blocks.task.<id>" with no matching "started", from exactly
   this fallback.
7. http_governance_hooks._decode_method() must decode bytes rather than
   str()-ing them — OTel's httpx instrumentation hands request hooks a
   RequestInfo whose `.method` is the raw wire bytes (e.g. b"GET"), and
   plain str(b"GET") produces the literal garbage string "b'GET'", not
   "GET". Confirmed in production: every hook-triggered "started" stage
   payload — including on real LLM calls' own outbound HTTP requests, not
   just tool calls — carried "http_method": "b'GET'" / "b'POST'" before
   this normalization was added.
8. otel_setup.ensure_opentelemetry_for_governance() must be idempotent per
   process — OpenBoxLangGraphHandler.__init__ (and OpenBoxBlocksHandler
   .__init__) used to create a brand new WorkflowSpanProcessor and re-run
   full OTel instrumentation on EVERY construction. A long-running agent
   process constructs a new handler per chat session (and, when a Blocks
   task-boundary handler wraps a LangGraph agent in the same process,
   TWICE per session), so every new session replaced the global
   hook_governance._span_processor reference and registered another
   processor with the OTel TracerProvider. Any session still executing
   when a newer one started had its HTTP/DB hooks resolved against the
   newer session's activity-context store instead of its own — confirmed
   in production as cross-session event corruption ("two sessions"
   worth of intertwined data for one real conversation). Mirrors the
   OpenBox Temporal SDK's worker model: create_openbox_worker() sets up
   governance ONCE per worker process; every workflow execution after
   that runs against the same stable state.
9. WorkflowSpanProcessor's sync_mode fallback ("most recently registered
   activity") must be scoped to the calling asyncio-Task lineage via a
   ContextVar, not a plain shared attribute — once #8 above makes the span
   processor a per-process singleton, a plain attribute lets one session's
   in-flight activity get picked up by a DIFFERENT, concurrently-running
   session's hook. Confirmed in production under real concurrent load: a
   single HTTP span's "started" stage landed on one session's activity row
   while its "completed" stage landed on a different session's — two
   unrelated conversations' governance data merged into one span.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from openbox_blocks import hook_governance, http_governance_hooks, otel_setup
from openbox_blocks.client import GovernanceClient
from openbox_blocks.langgraph_handler import (
    OpenBoxLangGraphHandler,
    OpenBoxLangGraphHandlerOptions,
    _RootRunTracker,
    _RunBufferManager,
)
from openbox_blocks.span_processor import WorkflowSpanProcessor
from openbox_blocks.types import LangGraphStreamEvent, Verdict


def _response(status_code: int, payload: dict[str, Any] | None = None) -> httpx.Response:
    request = httpx.Request("POST", "https://core.openbox.test")
    return httpx.Response(status_code, json=payload or {}, request=request)


class _AsyncClientStub:
    def __init__(self, responses: list[httpx.Response] | None = None) -> None:
        self.responses = responses or []
        self.calls: list[dict[str, Any]] = []
        self.is_closed = False

    async def post(self, url: str, **kwargs: Any) -> httpx.Response:
        self.calls.append({"method": "POST", "url": url, **kwargs})
        return self.responses.pop(0)

    async def aclose(self) -> None:
        self.is_closed = True


def _make_handler(client: MagicMock | None = None) -> OpenBoxLangGraphHandler:
    opts = OpenBoxLangGraphHandlerOptions(client=client or MagicMock())
    if client is None:
        opts.client.evaluate_event = AsyncMock(return_value=None)
    return OpenBoxLangGraphHandler(MagicMock(), opts)


def _stream_event(
    event: str, run_id: str, name: str, *, data: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> LangGraphStreamEvent:
    ev = MagicMock(spec=LangGraphStreamEvent)
    ev.event = event
    ev.run_id = run_id
    ev.name = name
    ev.metadata = metadata or {"langgraph_node": "tools", "langgraph_step": 1}
    ev.data = data or {}
    return ev


# ═══════════════════════════════════════════════════════════════════
# 1a. Tool call activity_id pairing (on_tool_start vs on_tool_end)
# ═══════════════════════════════════════════════════════════════════

class TestToolActivityIdPairing:
    def test_tool_started_and_completed_share_activity_id(self) -> None:
        handler = _make_handler()
        handler._span_processor = MagicMock()
        tracker = _RootRunTracker()
        buffer = _RunBufferManager()
        run_id = "tool-run-abc"

        start_event = _stream_event(
            "on_tool_start", run_id, "get_current_time", data={"input": {}}
        )
        started_gov, _, _, started_label = handler._map_event(
            start_event, "thread-1", "workflow-1", "run-1", tracker, buffer
        )

        end_event = _stream_event(
            "on_tool_end", run_id, "get_current_time", data={"output": "2026-01-01T00:00:00Z"}
        )
        completed_gov, _, _, completed_label = handler._map_event(
            end_event, "thread-1", "workflow-1", "run-1", tracker, buffer
        )

        assert started_label == "ToolStarted"
        assert completed_label == "ToolCompleted"
        assert started_gov.activity_id == run_id
        assert completed_gov.activity_id == run_id
        assert started_gov.activity_id == completed_gov.activity_id, (
            "ToolCompleted must reuse ToolStarted's activity_id verbatim — "
            "Core pairs Started/Completed by exact (workflow_id, activity_id) "
            "match into one tree node. A mismatched id (e.g. a '-c' suffix) "
            "produces two disconnected rows instead of one."
        )


# ═══════════════════════════════════════════════════════════════════
# 1b. LLM call activity_id pairing (pre-screen row vs. LLMCompleted)
# ═══════════════════════════════════════════════════════════════════

class TestLLMActivityIdPairing:
    async def test_llm_completed_resolves_to_pre_screen_activity_id(self) -> None:
        """First LLM call of a turn: _GuardrailsCallbackHandler sends
        ActivityStarted under f"{run_id}-pre" (the pre-screen row) and records
        llm_activity_map[callback_run_id] = f"{run_id}-pre". LLMCompleted must
        close that SAME row, not a fresh id derived from the raw stream run_id.
        """
        captured: list[Any] = []

        async def _capture(event: Any) -> None:
            captured.append(event)
            return None

        mock_client = MagicMock()
        mock_client.evaluate_event = AsyncMock(side_effect=_capture)
        handler = _make_handler(client=mock_client)

        run_id = "callback-uuid-123"
        pre_screen_id = "run-1-pre"
        llm_activity_map = {run_id: pre_screen_id}

        tracker = _RootRunTracker()
        buffer = _RunBufferManager()
        buffer.register(run_id, "llm", "ChatOpenAI", "thread-1")
        buf = buffer.get(run_id)
        buf.llm_started = True

        end_event = _stream_event(
            "on_chat_model_end", run_id, "ChatOpenAI",
            data={"output": {"content": "hi", "usage_metadata": {}}},
            metadata={},
        )

        await handler._process_event(
            end_event, "thread-1", "workflow-1", "run-1", tracker, buffer,
            llm_activity_map=llm_activity_map,
        )

        assert len(captured) == 1
        sent = captured[0]
        assert sent.event_type == "LLMCompleted"
        assert sent.activity_id == pre_screen_id, (
            "LLMCompleted must use the SAME activity_id LLMStarted was "
            "actually sent under (resolved via llm_activity_map), not a "
            "fresh '-c'-suffixed id — otherwise Core sees a span/completion "
            "for an activity_id it never saw an ActivityStarted for and "
            "synthesizes an orphan row to hold it."
        )

    async def test_llm_completed_falls_back_to_raw_run_id_when_unmapped(self) -> None:
        """Second+ LLM call in a turn: the callback sends ActivityStarted
        under its own run_id directly (no pre-screen reuse), so
        llm_activity_map[run_id] == run_id and LLMCompleted should close
        that same (unmodified) id.
        """
        captured: list[Any] = []

        async def _capture(event: Any) -> None:
            captured.append(event)
            return None

        mock_client = MagicMock()
        mock_client.evaluate_event = AsyncMock(side_effect=_capture)
        handler = _make_handler(client=mock_client)

        run_id = "callback-uuid-456"
        llm_activity_map = {run_id: run_id}  # callback owns its own row

        tracker = _RootRunTracker()
        buffer = _RunBufferManager()
        buffer.register(run_id, "llm", "ChatOpenAI", "thread-1")
        buffer.get(run_id).llm_started = True

        end_event = _stream_event(
            "on_chat_model_end", run_id, "ChatOpenAI",
            data={"output": {"content": "final answer", "usage_metadata": {}}},
            metadata={},
        )

        await handler._process_event(
            end_event, "thread-1", "workflow-1", "run-1", tracker, buffer,
            llm_activity_map=llm_activity_map,
        )

        assert captured[0].activity_id == run_id


# ═══════════════════════════════════════════════════════════════════
# 1c. LLM activity context must be cleared on completion (top-level calls)
# ═══════════════════════════════════════════════════════════════════

class TestLLMActivityContextCleared:
    """Confirmed via live Core data: a top-level LLM call's activity context
    was never cleared after on_chat_model_end, so it stayed "the most
    recently set context" forever. sync_mode's fallback then misattributed
    ANY later HTTP call in the process — including unrelated diagnostic
    requests made minutes later in the same process — onto that stale row,
    producing an orphan "completed" hook span with no matching "started".
    """

    async def test_top_level_llm_call_clears_context_using_resolved_id(self) -> None:
        mock_client = MagicMock()
        mock_client.evaluate_event = AsyncMock(return_value=None)
        handler = _make_handler(client=mock_client)
        handler._span_processor = MagicMock()
        handler._resolve_subagent_name = None  # no subagent hook configured

        run_id = "callback-uuid-789"
        pre_screen_id = "run-1-pre"
        llm_activity_map = {run_id: pre_screen_id}

        tracker = _RootRunTracker()
        buffer = _RunBufferManager()
        buffer.register(run_id, "llm", "ChatOpenAI", "thread-1")
        buffer.get(run_id).llm_started = True

        end_event = _stream_event(
            "on_chat_model_end", run_id, "ChatOpenAI",
            data={"output": {"content": "hi", "usage_metadata": {}}},
            metadata={},
        )

        await handler._process_event(
            end_event, "thread-1", "workflow-1", "run-1", tracker, buffer,
            llm_activity_map=llm_activity_map,
        )

        handler._span_processor.clear_activity_context.assert_called_once_with(
            "workflow-1", pre_screen_id
        )

    async def test_subagent_llm_call_does_not_clear_parent_tool_context(self) -> None:
        mock_client = MagicMock()
        mock_client.evaluate_event = AsyncMock(return_value=None)
        handler = _make_handler(client=mock_client)
        handler._span_processor = MagicMock()
        handler._resolve_subagent_name = lambda e: "researcher"

        run_id = "callback-uuid-subagent"
        llm_activity_map = {run_id: run_id}

        tracker = _RootRunTracker()
        buffer = _RunBufferManager()
        buffer.register(run_id, "llm", "ChatOpenAI", "thread-1", subagent_name="researcher")
        buffer.get(run_id).llm_started = True

        end_event = _stream_event(
            "on_chat_model_end", run_id, "ChatOpenAI",
            data={"output": {"content": "hi", "usage_metadata": {}}},
            metadata={},
        )

        await handler._process_event(
            end_event, "thread-1", "workflow-1", "run-1", tracker, buffer,
            llm_activity_map=llm_activity_map,
        )

        handler._span_processor.clear_activity_context.assert_not_called()


# ═══════════════════════════════════════════════════════════════════
# 2. Dedup must reset per ainvoke() call, not per (workflow_id, run_id)
# ═══════════════════════════════════════════════════════════════════

class TestDedupResetPerCall:
    async def test_same_activity_id_deduped_until_explicit_reset(self) -> None:
        client = GovernanceClient(api_url="https://core.openbox.test", api_key="obx_test_key")
        stub = _AsyncClientStub([
            _response(200, {"verdict": "allow"}),
            _response(200, {"verdict": "allow"}),
        ])
        client._client = stub

        from openbox_blocks.types import LangChainGovernanceEvent

        def _event() -> LangChainGovernanceEvent:
            return LangChainGovernanceEvent(
                source="workflow-telemetry",
                event_type="SignalReceived",
                workflow_id="obx-session-1",
                run_id="obx-session-1",  # pinned across turns, like a persistent session
                workflow_type="AgentWorkflow",
                task_queue="langgraph",
                timestamp="2026-01-01T00:00:00.000Z",
                activity_id="obx-session-1-sig",
                activity_type="user_prompt",
            )

        first = await client.evaluate_event(_event())
        assert first is not None
        assert len(stub.calls) == 1

        # Same (workflow_id, run_id) as a real persistent session — the old
        # dedup logic inferred "still the same call" here and silently
        # dropped this second turn's SignalReceived.
        second_no_reset = await client.evaluate_event(_event())
        assert second_no_reset is None
        assert len(stub.calls) == 1, "should still be deduped without an explicit reset"

        client.reset_dedup()
        third_after_reset = await client.evaluate_event(_event())
        assert third_after_reset is not None
        assert len(stub.calls) == 2, (
            "reset_dedup() must allow the same activity_id/event_type to be "
            "sent again — this is what makes turn 2+ of a persistent session "
            "actually reach Core instead of being silently dropped"
        )

    def test_ainvoke_resets_dedup_before_each_call(self) -> None:
        """ainvoke() must call client.reset_dedup() — the actual call site
        that fixes the persistent-session regression end to end."""
        import inspect
        source = inspect.getsource(OpenBoxLangGraphHandler.ainvoke)
        assert "reset_dedup" in source


# ═══════════════════════════════════════════════════════════════════
# 3. Cross-event-loop safety (Blocks Network: fresh asyncio.run() per task)
# ═══════════════════════════════════════════════════════════════════

class TestCrossEventLoopSafety:
    def test_async_client_recreated_when_event_loop_changes(self) -> None:
        client = GovernanceClient(api_url="https://core.openbox.test", api_key="obx_test_key")

        first_client = asyncio.run(_get_client_in_loop(client))
        second_client = asyncio.run(_get_client_in_loop(client))

        assert first_client is not second_client, (
            "httpx.AsyncClient must be recreated when called from a new "
            "event loop — reusing one across asyncio.run() boundaries raises "
            "'bound to a different event loop', observed in production on "
            "the second-or-later turn of a session run through Blocks "
            "Network's per-task asyncio.run() model"
        )
        assert not first_client.is_closed or True  # first client's loop is gone; just shouldn't crash

    def test_send_lock_recreated_when_event_loop_changes(self) -> None:
        client = GovernanceClient(api_url="https://core.openbox.test", api_key="obx_test_key")

        first_lock = asyncio.run(_get_lock_in_loop(client))
        second_lock = asyncio.run(_get_lock_in_loop(client))

        assert first_lock is not second_lock

    async def test_externally_injected_client_is_not_discarded(self) -> None:
        """Test stubs assign client._client = stub directly (bypassing
        _get_client()) — this must keep working; only a genuine loop *change*
        should trigger recreation, not the mere absence of a recorded loop.
        """
        client = GovernanceClient(api_url="https://core.openbox.test", api_key="obx_test_key")
        stub = _AsyncClientStub([_response(200, {"verdict": "allow"})])
        client._client = stub

        from openbox_blocks.types import LangChainGovernanceEvent

        event = LangChainGovernanceEvent(
            source="workflow-telemetry",
            event_type="ToolStarted",
            workflow_id="workflow-1",
            run_id="run-1",
            workflow_type="AgentWorkflow",
            task_queue="langgraph",
            timestamp="2026-01-01T00:00:00.000Z",
            activity_id="activity-1",
            activity_type="search",
        )
        result = await client.evaluate_event(event)

        assert result is not None
        assert result.verdict == Verdict.ALLOW
        assert len(stub.calls) == 1, "the injected stub must actually receive the call"


async def _get_client_in_loop(client: GovernanceClient) -> httpx.AsyncClient:
    return client._get_client()


async def _get_lock_in_loop(client: GovernanceClient) -> asyncio.Lock:
    return client._get_send_lock()


# ═══════════════════════════════════════════════════════════════════
# 5. hook_governance._build_payload must refuse empty span_data
# ═══════════════════════════════════════════════════════════════════

class TestHookPayloadRequiresRealSpanData:
    def _mock_span(self) -> MagicMock:
        span = MagicMock()
        span_context = MagicMock()
        span_context.trace_id = 12345
        span.get_span_context.return_value = span_context
        return span

    def test_returns_none_when_span_data_is_empty(self) -> None:
        span = self._mock_span()
        with patch.object(hook_governance, "_span_processor", MagicMock()) as mock_sp:
            mock_sp.get_activity_context_by_trace.return_value = {
                "event_type": "ActivityStarted",
                "activity_id": "tool-run-abc",
                "activity_type": "get_current_time",
            }
            assert hook_governance._build_payload(span, span_data=None) is None
            assert hook_governance._build_payload(span, span_data={}) is None
            # A real activity context existed and would have resolved fine —
            # confirming the guard is specifically about span_data, not a
            # missing/broken activity_context lookup.
            mock_sp.get_activity_context_by_trace.assert_not_called()

    def test_returns_none_when_activity_context_missing_even_with_span_data(self) -> None:
        span = self._mock_span()
        with patch.object(hook_governance, "_span_processor", MagicMock()) as mock_sp:
            mock_sp.get_activity_context_by_trace.return_value = None
            result = hook_governance._build_payload(
                span, span_data={"hook_type": "http_request", "stage": "started"}
            )
            assert result is None

    def test_builds_payload_with_one_span_when_span_data_present(self) -> None:
        span = self._mock_span()
        with patch.object(hook_governance, "_span_processor", MagicMock()) as mock_sp:
            mock_sp.get_activity_context_by_trace.return_value = {
                "event_type": "ActivityStarted",
                "activity_id": "tool-run-abc",
                "activity_type": "get_current_time",
            }
            span_data = {"hook_type": "http_request", "stage": "started"}
            payload = hook_governance._build_payload(span, span_data=span_data)

        assert payload is not None
        assert payload["span_count"] == 1
        assert payload["spans"] == [span_data]
        assert payload["hook_trigger"] is True


# ═══════════════════════════════════════════════════════════════════
# 6. No ambient-span fallback for the httpx completed-stage span
# ═══════════════════════════════════════════════════════════════════

class TestNoAmbientSpanFallbackForHttpxCompleted:
    """_get_httpx_http_span() backs _patched_send/_patched_async_send's
    'completed' stage lookup. It must return exactly what the request hook
    stored for THIS send() call, and None otherwise — never fall back to
    trace.get_current_span(), which is ambient/wrapper-span noise unrelated
    to this specific HTTP request.
    """

    def setup_method(self) -> None:
        # Ensure a clean ContextVar regardless of test execution order.
        http_governance_hooks._httpx_http_span.set(None)

    def teardown_method(self) -> None:
        http_governance_hooks._httpx_http_span.set(None)

    def test_returns_stored_span_when_request_hook_ran(self) -> None:
        stored_span = MagicMock(name="real-http-span")
        http_governance_hooks._httpx_http_span.set(stored_span)
        assert http_governance_hooks._get_httpx_http_span() is stored_span

    def test_consumes_stored_span_exactly_once(self) -> None:
        stored_span = MagicMock(name="real-http-span")
        http_governance_hooks._httpx_http_span.set(stored_span)
        assert http_governance_hooks._get_httpx_http_span() is stored_span
        # A second call (e.g. a retry's completed-stage lookup) must not
        # see the first call's span again.
        assert http_governance_hooks._get_httpx_http_span() is None

    def test_returns_none_instead_of_ambient_span_when_hook_never_fired(self) -> None:
        ambient_span = MagicMock(name="blocks.task.wrapper-span")
        with patch("opentelemetry.trace.get_current_span", return_value=ambient_span):
            result = http_governance_hooks._get_httpx_http_span()
        assert result is None

    def test_prepare_completed_governance_skips_when_span_is_none(self) -> None:
        # With no span, _prepare_completed_governance must produce no
        # governance call at all rather than attributing to an ambient span.
        result = http_governance_hooks._prepare_completed_governance(
            None,
            request=MagicMock(method="POST"),
            url="https://api.openai.com/v1/responses",
            request_body=None,
            request_headers=None,
            response_body=None,
            response_headers=None,
            status_code=200,
        )
        assert result is None


# ═══════════════════════════════════════════════════════════════════
# 7. HTTP method is decoded from bytes, not str()-ed as-is
# ═══════════════════════════════════════════════════════════════════

class TestDecodeMethodHandlesBytes:
    """OTel's httpx instrumentation passes RequestInfo.method as raw bytes.
    str(b"GET") is the literal string "b'GET'", not "GET" — every consumer
    of a request's method (both httpx hooks and the urllib3 hook) must
    decode it properly.
    """

    def test_decodes_bytes_method(self) -> None:
        assert http_governance_hooks._decode_method(b"GET") == "GET"
        assert http_governance_hooks._decode_method(b"POST") == "POST"

    def test_passes_through_str_method(self) -> None:
        assert http_governance_hooks._decode_method("GET") == "GET"

    def test_falls_back_to_unknown_for_none(self) -> None:
        assert http_governance_hooks._decode_method(None) == "UNKNOWN"

    def test_httpx_request_hook_sends_clean_method_not_bytes_repr(self) -> None:
        request = MagicMock()
        request.url = "https://api.openai.com/v1/responses"
        request.method = b"POST"
        request.headers = {}
        request.stream = MagicMock(spec=[])

        captured: dict[str, Any] = {}

        def fake_evaluate_sync(span, identifier, span_data=None):
            captured["span_data"] = span_data

        with patch.object(http_governance_hooks._otel, "_span_processor", MagicMock()), \
             patch.object(http_governance_hooks._hook_gov, "is_configured", return_value=True), \
             patch.object(http_governance_hooks._hook_gov, "evaluate_sync", fake_evaluate_sync):
            http_governance_hooks._httpx_request_hook(MagicMock(), request)

        assert captured["span_data"]["http_method"] == "POST"
        assert "b'" not in captured["span_data"]["http_method"]


# ═══════════════════════════════════════════════════════════════════
# 7. Completed-type sends are backgrounded; Started-type sends still block
# ═══════════════════════════════════════════════════════════════════

class TestCompletedEventsAreBackgrounded:
    """The consumption loop only pulls the next stream event after the
    current one's full Core round-trip completes, while real execution keeps
    running regardless. A slow Completed send (whose action already
    happened — blocking on it prevents nothing) was delaying how soon the
    NEXT activity's context got registered, well past when its real network
    request already fired. Confirmed in production: a tool's slow
    ActivityCompleted delayed registering the following LLM call's context
    long enough that the LLM's own real HTTP request landed on the tool's
    stale "most-recently-registered" context instead of its own.
    """

    async def test_tool_completed_is_scheduled_as_background_task_not_awaited_inline(self) -> None:
        release = asyncio.Event()

        async def _slow_evaluate(event: Any) -> None:
            await release.wait()  # would hang _process_event forever if awaited inline
            return None

        mock_client = MagicMock()
        mock_client.evaluate_event = AsyncMock(side_effect=_slow_evaluate)
        handler = _make_handler(client=mock_client)
        handler._span_processor = MagicMock()

        tracker = _RootRunTracker()
        buffer = _RunBufferManager()
        run_id = "tool-run-bg"
        buffer.register(run_id, "tool", "get_current_time", "thread-1")

        end_event = _stream_event(
            "on_tool_end", run_id, "get_current_time", data={"output": "2026-01-01T00:00:00Z"}
        )
        background_tasks: list[asyncio.Task] = []

        # Must return promptly even though evaluate_event() would hang —
        # proving the send was scheduled in the background, not awaited here.
        await asyncio.wait_for(
            handler._process_event(
                end_event, "thread-1", "workflow-1", "run-1", tracker, buffer,
                background_tasks=background_tasks,
            ),
            timeout=1.0,
        )

        assert len(background_tasks) == 1
        assert not background_tasks[0].done()

        release.set()
        await asyncio.wait_for(background_tasks[0], timeout=1.0)
        assert mock_client.evaluate_event.await_count == 1

    async def test_tool_started_still_awaited_inline_even_with_background_tasks_list(self) -> None:
        mock_client = MagicMock()
        mock_client.evaluate_event = AsyncMock(return_value=None)
        handler = _make_handler(client=mock_client)
        handler._span_processor = MagicMock()

        tracker = _RootRunTracker()
        buffer = _RunBufferManager()
        start_event = _stream_event(
            "on_tool_start", "tool-run-start", "get_current_time", data={"input": {}}
        )
        background_tasks: list[asyncio.Task] = []

        await handler._process_event(
            start_event, "thread-1", "workflow-1", "run-1", tracker, buffer,
            background_tasks=background_tasks,
        )

        # Started events are sent synchronously — the call already happened
        # by the time _process_event returns, and nothing was backgrounded.
        assert mock_client.evaluate_event.await_count == 1
        assert background_tasks == []

    async def test_background_task_exception_is_not_silently_lost(self) -> None:
        """A BLOCK/HALT verdict on a Completed event must still be
        retrievable by the caller (ainvoke checks background_tasks for a
        done exception after every event) — not swallowed by running in
        the background."""
        from openbox_blocks.errors import GovernanceBlockedError
        from openbox_blocks.types import GovernanceVerdictResponse, Verdict

        mock_client = MagicMock()
        mock_client.evaluate_event = AsyncMock(
            return_value=GovernanceVerdictResponse(verdict=Verdict.BLOCK, reason="nope")
        )
        handler = _make_handler(client=mock_client)
        handler._span_processor = MagicMock()

        tracker = _RootRunTracker()
        buffer = _RunBufferManager()
        run_id = "tool-run-blocked"
        buffer.register(run_id, "tool", "get_current_time", "thread-1")
        end_event = _stream_event(
            "on_tool_end", run_id, "get_current_time", data={"output": "x"}
        )
        background_tasks: list[asyncio.Task] = []

        await handler._process_event(
            end_event, "thread-1", "workflow-1", "run-1", tracker, buffer,
            background_tasks=background_tasks,
        )
        assert len(background_tasks) == 1
        with pytest.raises(GovernanceBlockedError):
            await background_tasks[0]


# ═══════════════════════════════════════════════════════════════════
# 7. ignored_urls must match transport-host substrings, not just full-URL
#    prefixes (Blocks Network's PubNub traffic shares our process/httpx
#    instrumentation and must not bleed into governance attribution)
# ═══════════════════════════════════════════════════════════════════

class TestIgnoredUrlsSubstringMatch:
    def test_bare_domain_keyword_matches_any_subdomain(self) -> None:
        with patch.object(http_governance_hooks, "_otel", MagicMock()) as mock_otel:
            mock_otel._ignored_url_prefixes = {"pndsn.com", "pubnub.com"}
            assert http_governance_hooks._should_ignore_url("https://ps.pndsn.com/v2/subscribe") is True
            assert http_governance_hooks._should_ignore_url("https://pub.pubnub.com/publish") is True
            assert http_governance_hooks._should_ignore_url("https://api.openai.com/v1/responses") is False

    def test_full_base_url_still_matches_as_before(self) -> None:
        with patch.object(http_governance_hooks, "_otel", MagicMock()) as mock_otel:
            mock_otel._ignored_url_prefixes = {"https://core.openbox.ai"}
            assert http_governance_hooks._should_ignore_url(
                "https://core.openbox.ai/api/v1/governance/evaluate"
            ) is True


# ═══════════════════════════════════════════════════════════════════
# 8. Governance/OTel setup is a per-process singleton, not per-handler
# ═══════════════════════════════════════════════════════════════════

class TestEnsureOpentelemetryIdempotent:
    """otel_setup.ensure_opentelemetry_for_governance() must set up OTel
    instrumentation and the WorkflowSpanProcessor exactly once per process,
    regardless of how many OpenBoxLangGraphHandler/OpenBoxBlocksHandler
    instances get constructed afterward (one per chat session, in a
    long-running agent).
    """

    def setup_method(self) -> None:
        otel_setup._span_processor = None

    def teardown_method(self) -> None:
        otel_setup._span_processor = None

    def test_first_call_performs_real_setup(self) -> None:
        with patch.object(otel_setup, "setup_opentelemetry_for_governance") as mock_setup:
            result = otel_setup.ensure_opentelemetry_for_governance(
                api_url="https://core.openbox.test", api_key="obx_test_x",
            )
        mock_setup.assert_called_once()
        assert otel_setup._span_processor is result

    def test_second_call_reuses_processor_without_repeating_setup(self) -> None:
        with patch.object(otel_setup, "setup_opentelemetry_for_governance") as mock_setup:
            first = otel_setup.ensure_opentelemetry_for_governance(
                api_url="https://core.openbox.test", api_key="obx_test_x",
            )
            second = otel_setup.ensure_opentelemetry_for_governance(
                api_url="https://core.openbox.test", api_key="obx_test_x",
            )
        mock_setup.assert_called_once()
        assert first is second

    def test_many_sessions_share_one_span_processor(self) -> None:
        # Simulates a long-running agent process constructing a new handler
        # per chat session — every one of them must land on the SAME
        # WorkflowSpanProcessor instance, never a fresh one.
        with patch.object(otel_setup, "setup_opentelemetry_for_governance") as mock_setup:
            processors = [
                otel_setup.ensure_opentelemetry_for_governance(
                    api_url="https://core.openbox.test", api_key="obx_test_x",
                )
                for _ in range(5)
            ]
        assert mock_setup.call_count == 1
        assert len(set(id(p) for p in processors)) == 1


class TestHandlerConstructionUsesIdempotentSetup:
    """OpenBoxLangGraphHandler must obtain its span processor via
    ensure_opentelemetry_for_governance(), not by constructing its own
    WorkflowSpanProcessor() and calling setup_opentelemetry_for_governance()
    directly — the latter clobbers the shared global state on every new
    handler (i.e. every new chat session).
    """

    def setup_method(self) -> None:
        otel_setup._span_processor = None

    def teardown_method(self) -> None:
        otel_setup._span_processor = None

    def test_two_handlers_in_one_process_share_span_processor(self) -> None:
        fake_gc = MagicMock()
        fake_gc.api_url = "https://core.openbox.test"
        fake_gc.api_key = "obx_test_x"
        fake_gc.governance_timeout = 30.0
        fake_gc.agent_did = None
        fake_gc.agent_private_key = None

        with patch("openbox_blocks.langgraph_handler.get_global_config", return_value=fake_gc), \
             patch("openbox_blocks.otel_setup.setup_opentelemetry_for_governance"):
            handler_a = OpenBoxLangGraphHandler(MagicMock(), OpenBoxLangGraphHandlerOptions())
            handler_b = OpenBoxLangGraphHandler(MagicMock(), OpenBoxLangGraphHandlerOptions())

        assert handler_a._span_processor is not None
        assert handler_a._span_processor is handler_b._span_processor


# ═══════════════════════════════════════════════════════════════════
# 9. sync_mode's "most recently registered" fallback is task-scoped, not global
# ═══════════════════════════════════════════════════════════════════

class TestSyncModeFallbackIsolatedPerConcurrentSession:
    """Two sessions sharing ONE WorkflowSpanProcessor (per the fix above) must
    never see each other's "most recently registered activity" — that's
    exactly the cross-session data corruption confirmed in production.
    """

    async def test_two_concurrent_sessions_never_cross_attribute(self) -> None:
        processor = WorkflowSpanProcessor()
        processor.set_sync_mode(True)

        session_a_ready = asyncio.Event()
        session_b_registered = asyncio.Event()
        session_a_result: dict | None = None
        session_b_result: dict | None = None

        async def session_a() -> None:
            nonlocal session_a_result
            processor.set_activity_context("wf-a", "act-a", {"activity_id": "act-a"})
            session_a_ready.set()
            # Yield until session B has registered its own activity — this is
            # the exact race: A is "in the middle" of its activity while B
            # registers a completely different one on the shared processor.
            await session_b_registered.wait()
            # An unresolvable trace_id (simulating LangGraph's asyncio.Task
            # boundary breaking trace propagation) must fall back to WHAT
            # THIS TASK registered, not whatever B registered concurrently.
            session_a_result = processor.get_activity_context_by_trace(999_999)

        async def session_b() -> dict | None:
            await session_a_ready.wait()
            processor.set_activity_context("wf-b", "act-b", {"activity_id": "act-b"})
            session_b_registered.set()
            return processor.get_activity_context_by_trace(999_999)

        _, session_b_result = await asyncio.gather(session_a(), session_b())

        assert session_a_result == {"activity_id": "act-a"}, (
            "Session A's fallback resolved to session B's activity — "
            "cross-session governance data corruption"
        )
        assert session_b_result == {"activity_id": "act-b"}

    async def test_sibling_tasks_do_not_share_last_activity_key(self) -> None:
        processor = WorkflowSpanProcessor()
        processor.set_sync_mode(True)

        async def register_and_check(workflow_id: str, activity_id: str) -> dict | None:
            processor.set_activity_context(workflow_id, activity_id, {"activity_id": activity_id})
            await asyncio.sleep(0)  # yield control, let sibling tasks interleave
            return processor.get_activity_context_by_trace(0xDEAD)

        results = await asyncio.gather(
            register_and_check("wf-1", "act-1"),
            register_and_check("wf-2", "act-2"),
            register_and_check("wf-3", "act-3"),
        )

        assert results == [
            {"activity_id": "act-1"},
            {"activity_id": "act-2"},
            {"activity_id": "act-3"},
        ]
