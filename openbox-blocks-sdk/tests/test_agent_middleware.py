"""Regression tests for openbox_blocks.agent_middleware — the AgentMiddleware-
based interceptor that replaces astream_events() consumption.

Covers, in order:
1. per_turn_config()/_extract_workflow_run_ids() — deterministic derivation
   from configurable, with a documented fallback when the seed is missing.
2. abefore_agent/aafter_agent — SignalReceived/WorkflowStarted/WorkflowCompleted
   event construction.
3. awrap_model_call/awrap_tool_call — activity lifecycle events, BLOCK/HALT
   short-circuiting before handler() runs, skip_tool_types.
4. _run_with_activity_context — the actual fix: wraps handler() in a real
   OTel span and calls register_trace() so hook attribution resolves via
   the SDK's primary trace_id lookup, not any fallback heuristic.
5. Concurrency isolation — two "invocations" (different thread_id/seed
   pairs) sharing ONE middleware instance must never cross-attribute
   activity context, even when processed truly concurrently. This is the
   exact bug class this module exists to eliminate for good.
"""

from __future__ import annotations

import asyncio
import contextvars
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from openbox_blocks.agent_middleware import (
    OpenBoxAgentMiddleware,
    OpenBoxAgentMiddlewareOptions,
    _extract_thread_id,
    _extract_workflow_run_ids,
    per_turn_config,
)
from openbox_blocks.span_processor import WorkflowSpanProcessor
from openbox_blocks.types import GovernanceVerdictResponse, Verdict


# ═══════════════════════════════════════════════════════════════════
# Test doubles
# ═══════════════════════════════════════════════════════════════════


def _fake_config(thread_id: str, seed: str | None) -> dict[str, Any]:
    configurable = {"thread_id": thread_id}
    if seed is not None:
        configurable["openbox_run_seed"] = seed
    return {"configurable": configurable}


def _allow_response() -> GovernanceVerdictResponse:
    return GovernanceVerdictResponse(verdict=Verdict.ALLOW, reason=None, policy_id=None, risk_score=None, guardrails_result=None)


def _block_response(reason: str = "nope") -> GovernanceVerdictResponse:
    return GovernanceVerdictResponse(verdict=Verdict.BLOCK, reason=reason, policy_id=None, risk_score=None, guardrails_result=None)


def _make_middleware(client: AsyncMock | None = None) -> tuple[OpenBoxAgentMiddleware, AsyncMock, MagicMock]:
    client = client or AsyncMock()
    client.evaluate_event = AsyncMock(return_value=_allow_response())
    span_processor = MagicMock(spec=WorkflowSpanProcessor)
    with patch.object(OpenBoxAgentMiddleware, "__init__", lambda self, options=None: None):
        mw = OpenBoxAgentMiddleware()
    mw._client = client
    mw._span_processor = span_processor
    from openbox_blocks.config import merge_config
    mw._config = merge_config({"agent_name": "test-agent", "task_queue": "test-queue"})
    mw._hitl_poll_interval_ms = 1
    return mw, client, span_processor


class _FakeToolCall:
    """Minimal stand-in for ToolCallRequest — only what awrap_tool_call reads."""

    def __init__(self, name: str, args: dict[str, Any]) -> None:
        self.tool_call = {"name": name, "args": args, "id": "call-1"}

    def override(self, **overrides: Any) -> "_FakeToolCall":
        new = _FakeToolCall(self.tool_call["name"], self.tool_call["args"])
        if "tool_call" in overrides:
            new.tool_call = overrides["tool_call"]
        return new


class _FakeModelRequest:
    def __init__(self, messages: list[Any]) -> None:
        self.messages = messages
        self.model = MagicMock(model_name="gpt-test")

    def override(self, **overrides: Any) -> "_FakeModelRequest":
        new = _FakeModelRequest(overrides.get("messages", self.messages))
        return new


class _FakeMessage:
    def __init__(self, content: str, msg_type: str = "human") -> None:
        self.content = content
        self.type = msg_type
        self.usage_metadata = None
        self.tool_calls = None

    def model_copy(self, update: dict[str, Any]) -> "_FakeMessage":
        return _FakeMessage(update.get("content", self.content), self.type)


# ═══════════════════════════════════════════════════════════════════
# 1. per_turn_config / _extract_workflow_run_ids
# ═══════════════════════════════════════════════════════════════════


class TestPerTurnConfig:
    def test_generates_fresh_seed_each_call(self) -> None:
        c1 = per_turn_config("thread-a")
        c2 = per_turn_config("thread-a")
        assert c1["configurable"]["thread_id"] == "thread-a"
        assert c1["configurable"]["openbox_run_seed"] != c2["configurable"]["openbox_run_seed"]

    def test_passes_through_extra_configurable(self) -> None:
        c = per_turn_config("thread-a", user_id="u1")
        assert c["configurable"]["user_id"] == "u1"


class TestExtractWorkflowRunIds:
    def test_deterministic_for_same_seed(self) -> None:
        with patch("openbox_blocks.agent_middleware.get_config", return_value=_fake_config("t1", "abcd1234efgh5678")):
            wf1, run1 = _extract_workflow_run_ids("t1")
            wf2, run2 = _extract_workflow_run_ids("t1")
        assert wf1 == wf2
        assert run1 == run2
        assert wf1.startswith("t1-")

    def test_different_seeds_give_different_workflow_ids(self) -> None:
        with patch("openbox_blocks.agent_middleware.get_config", return_value=_fake_config("t1", "seed-one-value")):
            wf1, _ = _extract_workflow_run_ids("t1")
        with patch("openbox_blocks.agent_middleware.get_config", return_value=_fake_config("t1", "seed-two-value")):
            wf2, _ = _extract_workflow_run_ids("t1")
        assert wf1 != wf2

    def test_missing_seed_warns_and_falls_back(self) -> None:
        with patch("openbox_blocks.agent_middleware.get_config", return_value=_fake_config("t1", None)):
            with pytest.warns(UserWarning, match="openbox_run_seed"):
                wf, run = _extract_workflow_run_ids("t1")
        assert wf == "t1-persiste"[:len(wf)] or wf.startswith("t1-")

    def test_extract_thread_id_defaults_when_no_config(self) -> None:
        with patch("openbox_blocks.agent_middleware.get_config", side_effect=RuntimeError("no context")):
            assert _extract_thread_id() == "default"


# ═══════════════════════════════════════════════════════════════════
# 2. before_agent / after_agent
# ═══════════════════════════════════════════════════════════════════


class TestBeforeAfterAgent:
    async def test_before_agent_sends_signal_and_workflow_started(self) -> None:
        mw, client, _ = _make_middleware()
        state = {"messages": [_FakeMessage("hello there")]}
        with patch("openbox_blocks.agent_middleware.get_config", return_value=_fake_config("t1", "seedseed12345678")):
            await mw.abefore_agent(state, runtime=MagicMock())

        event_types = [call.args[0].event_type for call in client.evaluate_event.call_args_list]
        assert event_types == ["SignalReceived", "WorkflowStarted"]
        sig_event = client.evaluate_event.call_args_list[0].args[0]
        assert sig_event.signal_args == ["hello there"]

    async def test_after_agent_sends_workflow_completed(self) -> None:
        mw, client, _ = _make_middleware()
        with patch("openbox_blocks.agent_middleware.get_config", return_value=_fake_config("t1", "seedseed12345678")):
            await mw.aafter_agent({"messages": []}, runtime=MagicMock())

        client.evaluate_event.assert_awaited_once()
        event = client.evaluate_event.call_args.args[0]
        assert event.event_type == "WorkflowCompleted"
        assert event.status == "completed"

    async def test_after_agent_noop_when_chain_end_disabled(self) -> None:
        mw, client, _ = _make_middleware()
        mw._config.send_chain_end_event = False
        await mw.aafter_agent({"messages": []}, runtime=MagicMock())
        client.evaluate_event.assert_not_awaited()


# ═══════════════════════════════════════════════════════════════════
# 3 & 4. awrap_model_call / awrap_tool_call + real span wrapping
# ═══════════════════════════════════════════════════════════════════


class TestWrapToolCall:
    async def test_calls_handler_and_sends_started_completed(self) -> None:
        mw, client, span_processor = _make_middleware()
        request = _FakeToolCall("get_weather", {"city": "SF"})
        handler = AsyncMock(return_value=MagicMock(content="sunny"))

        with patch("openbox_blocks.agent_middleware.get_config", return_value=_fake_config("t1", "seedseed12345678")):
            result = await mw.awrap_tool_call(request, handler)

        handler.assert_awaited_once_with(request)
        assert result.content == "sunny"
        event_types = [c.args[0].event_type for c in client.evaluate_event.call_args_list]
        assert event_types == ["ToolStarted", "ToolCompleted"]
        # Same activity_id used for both start and end (Core pairing requirement)
        started, completed = (c.args[0] for c in client.evaluate_event.call_args_list)
        assert started.activity_id == completed.activity_id

    async def test_skip_tool_types_bypasses_governance_entirely(self) -> None:
        mw, client, span_processor = _make_middleware()
        mw._config.skip_tool_types = {"noop_tool"}
        request = _FakeToolCall("noop_tool", {})
        handler = AsyncMock(return_value=MagicMock(content="done"))

        result = await mw.awrap_tool_call(request, handler)

        handler.assert_awaited_once_with(request)
        client.evaluate_event.assert_not_awaited()
        span_processor.set_activity_context.assert_not_called()

    async def test_block_verdict_raises_before_handler_runs(self) -> None:
        mw, client, _ = _make_middleware()
        client.evaluate_event = AsyncMock(return_value=_block_response("blocked tool"))
        request = _FakeToolCall("dangerous_tool", {})
        handler = AsyncMock()

        from openbox_blocks.errors import GovernanceBlockedError
        with patch("openbox_blocks.agent_middleware.get_config", return_value=_fake_config("t1", "seedseed12345678")):
            with pytest.raises(GovernanceBlockedError):
                await mw.awrap_tool_call(request, handler)

        handler.assert_not_awaited()

    async def test_wraps_handler_in_span_and_registers_trace(self) -> None:
        # Uses a REAL WorkflowSpanProcessor (not a mock) to prove the actual
        # attribution mechanism: register_trace() + set_activity_context()
        # inside a real OTel span means get_activity_context_by_trace()
        # resolves via the PRIMARY trace_id path, no fallback needed.
        mw, client, _ = _make_middleware()
        real_processor = WorkflowSpanProcessor()
        mw._span_processor = real_processor
        request = _FakeToolCall("http_tool", {})

        resolved_during_call = {}

        async def handler(_req: Any) -> Any:
            from opentelemetry import trace as otel_trace
            span = otel_trace.get_current_span()
            trace_id = span.get_span_context().trace_id
            resolved_during_call["ctx"] = real_processor.get_activity_context_by_trace(trace_id)
            return MagicMock(content="ok")

        with patch("openbox_blocks.agent_middleware.get_config", return_value=_fake_config("t1", "seedseed12345678")):
            await mw.awrap_tool_call(request, handler)

        assert resolved_during_call["ctx"] is not None
        assert resolved_during_call["ctx"]["activity_type"] == "http_tool"
        # Cleared after the call — no leaked activity context.
        assert real_processor._activity_context == {}


class TestWrapModelCall:
    async def test_calls_handler_and_sends_llm_started_completed(self) -> None:
        mw, client, _ = _make_middleware()
        request = _FakeModelRequest([_FakeMessage("what is 2+2?")])
        response = MagicMock(result=[_FakeMessage("4", msg_type="ai")])
        handler = AsyncMock(return_value=response)

        with patch("openbox_blocks.agent_middleware.get_config", return_value=_fake_config("t1", "seedseed12345678")):
            result = await mw.awrap_model_call(request, handler)

        assert result is response
        event_types = [c.args[0].event_type for c in client.evaluate_event.call_args_list]
        assert event_types == ["LLMStarted", "LLMCompleted"]

    async def test_halt_verdict_raises_before_handler_runs(self) -> None:
        mw, client, _ = _make_middleware()
        halt_response = GovernanceVerdictResponse(
            verdict=Verdict.HALT, reason="stop", policy_id=None, risk_score=None, guardrails_result=None
        )
        client.evaluate_event = AsyncMock(return_value=halt_response)
        request = _FakeModelRequest([_FakeMessage("bad prompt")])
        handler = AsyncMock()

        from openbox_blocks.errors import GovernanceHaltError
        with patch("openbox_blocks.agent_middleware.get_config", return_value=_fake_config("t1", "seedseed12345678")):
            with pytest.raises(GovernanceHaltError):
                await mw.awrap_model_call(request, handler)

        handler.assert_not_awaited()


# ═══════════════════════════════════════════════════════════════════
# 5. Concurrency isolation — the whole point of this module
# ═══════════════════════════════════════════════════════════════════


class TestConcurrentInvocationIsolation:
    """Two invocations of ONE shared middleware instance, running truly
    concurrently (via asyncio.gather), must never see each other's
    workflow_id or activity context. This is the exact bug class fixed by
    replacing astream_events() consumption with direct AgentMiddleware
    interception + register_trace()-backed primary resolution.
    """

    async def test_two_concurrent_tool_calls_never_cross_attribute(self) -> None:
        # unittest.mock.patch mutates a module attribute GLOBALLY — applying
        # it independently inside two truly-concurrent coroutines (via
        # asyncio.gather) would race, whichever patch lands last winning for
        # BOTH. A ContextVar, set once per invocation's own Task, is what
        # actually gives per-invocation isolation — the same mechanism
        # LangGraph's real get_config() uses (var_child_runnable_config).
        mw, client, _ = _make_middleware()
        real_processor = WorkflowSpanProcessor()
        mw._span_processor = real_processor

        config_var: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar("test_config")
        seen_contexts: dict[str, Any] = {}

        async def run_invocation(thread_id: str, seed: str, tool_name: str) -> None:
            config_var.set(_fake_config(thread_id, seed))
            request = _FakeToolCall(tool_name, {})

            async def handler(_req: Any) -> Any:
                from opentelemetry import trace as otel_trace
                span = otel_trace.get_current_span()
                trace_id = span.get_span_context().trace_id
                ctx = real_processor.get_activity_context_by_trace(trace_id)
                seen_contexts[thread_id] = ctx
                await asyncio.sleep(0.01)  # let the other invocation interleave
                return MagicMock(content="done")

            await mw.awrap_tool_call(request, handler)

        with patch("openbox_blocks.agent_middleware.get_config", side_effect=lambda: config_var.get()):
            await asyncio.gather(
                run_invocation("thread-A", "seed-aaaa-1111", "tool_a"),
                run_invocation("thread-B", "seed-bbbb-2222", "tool_b"),
            )

        assert seen_contexts["thread-A"]["activity_type"] == "tool_a"
        assert seen_contexts["thread-A"]["workflow_id"].startswith("thread-A-")
        assert seen_contexts["thread-B"]["activity_type"] == "tool_b"
        assert seen_contexts["thread-B"]["workflow_id"].startswith("thread-B-")
        # No leaked state after both complete.
        assert real_processor._activity_context == {}
