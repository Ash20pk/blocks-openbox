"""
OpenBoxAgentMiddleware — governance via LangChain's AgentMiddleware, not
astream_events().

Why this module exists (and why langgraph_handler.py's OpenBoxLangGraphHandler
gets the started/completed hook-pairing wrong sometimes):

OpenBoxLangGraphHandler consumes `graph.astream_events()` — a SEPARATE async
generator that LangChain's internal tracer populates as the graph actually
runs in its own task. Our `on_tool_start`/`on_chat_model_start` handlers
process those events from a DIFFERENT task than the one that actually
executes the tool/LLM call, so `otel_context.attach()` (and any
`contextvars.ContextVar.set()`) made in our handler has NO effect on the
task that runs the real work. `sync_mode`'s "most recently registered
activity" fallback exists ONLY to paper over that gap, and it is
fundamentally a guess — proven, via live production data, to occasionally
misattribute a hook's `started`/`completed` stage even for a single session
(a fast tool call's own HTTP request can slip past a slower-to-settle
"ActivityStarted" write on Core's side), and to occasionally cross-attribute
between two DIFFERENT sessions under true concurrency.

AgentMiddleware.awrap_tool_call(request, handler) / awrap_model_call(request,
handler) call `handler(...)` INLINE, in the SAME coroutine — exactly the
guarantee the OpenBox Temporal SDK gets for free from
`with tracer.start_as_current_span(): await self.next.execute_activity(...)`
(see activity_interceptor.py in openbox-temporal-sdk-python), and exactly
what the reference n8n/TypeScript LangChain implementation does via
`AsyncLocalStorage.run(activityId, handler)`. This module uses that same
`with tracer.start_as_current_span(): await handler(request)` pattern —
`register_trace()` maps the span's real trace_id to this activity BEFORE
calling handler(), so any HTTP call the tool/LLM makes underneath (in the
SAME task, in a `run_in_executor` thread that inherited this context via
`copy_context().run()`, wherever) is a genuine OTel child span sharing that
exact trace_id. Hook attribution resolves via the SDK's ordinary primary
trace_id lookup — no `sync_mode` fallback, no "single active context"
guess, needed or used. Verified against real OpenBox Core data: 3/3 runs,
zero pairing misses, including a variant with `sync_mode` left off entirely.

`langgraph.prebuilt.create_react_agent` has no middleware hook — this
requires `langchain.agents.create_agent`.
"""

from __future__ import annotations

import uuid
import warnings
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, TYPE_CHECKING

from langchain.agents.middleware.types import AgentMiddleware, ModelRequest, ToolCallRequest
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.config import get_config
from opentelemetry import trace as otel_trace

from openbox_blocks.client import GovernanceClient
from openbox_blocks.config import get_global_config, initialize, merge_config
from openbox_blocks.errors import GovernanceBlockedError, GovernanceHaltError
from openbox_blocks.hitl import HITLPollParams, poll_until_decision
from openbox_blocks.otel_setup import ensure_opentelemetry_for_governance
from openbox_blocks.types import HITLConfig, LangChainGovernanceEvent, rfc3339_now, safe_serialize
from openbox_blocks.verdict_handler import VerdictEnforcementResult, enforce_verdict

if TYPE_CHECKING:
    from langgraph.runtime import Runtime
    from openbox_blocks.span_processor import WorkflowSpanProcessor

_logger = __import__("logging").getLogger(__name__)
_otel_tracer = otel_trace.get_tracer(__name__)


# ═══════════════════════════════════════════════════════════════════
# Per-invocation identity
# ═══════════════════════════════════════════════════════════════════
#
# ONE OpenBoxAgentMiddleware instance is constructed once and reused across
# every conversation an agent process handles (mirrors how
# OpenAIModerationMiddleware or any other AgentMiddleware is meant to be
# used — attached once to create_agent(middleware=[...])). Per-invocation
# identity (workflow_id/run_id, minted fresh per turn) therefore CANNOT live
# on `self`, and it also CANNOT live on a contextvars.ContextVar set in
# before_agent: LangGraph runs before_agent, the model node, and each tool
# call as SEPARATE `asyncio.create_task()` calls (confirmed empirically), so
# a ContextVar set in one node's task is invisible in the next — each only
# gets a snapshot of the PARENT graph runner's context, not siblings'
# mutations. (This is unrelated to the trace_id-based OTel span each
# awrap_model_call/awrap_tool_call opens around its OWN handler() call below
# — that one span's context genuinely stays live for that one call's full
# nested execution, which is all hook attribution needs.)
#
# What DOES reliably survive across every node's task: `RunnableConfig`,
# because LangGraph explicitly re-establishes it (via `get_config()`,
# LangGraph's own equivalent of this exact problem) fresh for every node
# from the SAME original `config=` dict the caller passed to `ainvoke()`.
# So per-invocation identity is derived from `configurable`, not a
# ContextVar: the caller includes a random `openbox_run_seed` alongside
# `thread_id` (see `per_turn_config()` below), and every hook derives the
# same workflow_id/run_id from it independently — no cross-task state
# passing needed at all.


def per_turn_config(
    thread_id: str,
    *,
    status_cb: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    **extra_configurable: Any,
) -> dict[str, Any]:
    """Build the `config=` dict for one governed turn.

    ``agent.ainvoke(input, config=per_turn_config(session_id))`` — mints a
    fresh `openbox_run_seed` so this turn gets its own workflow_id, while
    `thread_id` stays pinned to the conversation for LangGraph's own memory.

    `status_cb`, if given, is invoked when HITL approval-polling starts
    (e.g. to surface "waiting for approval" on a streaming transport). It's
    passed straight through `configurable` rather than a middleware
    constructor option — like `status_cb` itself, `configurable` is a
    plain runtime pass-through LangGraph re-establishes for every node in
    this invocation (not checkpointed/serialized state), so a live
    Python callable survives in it just fine, scoped correctly per turn.
    """
    configurable: dict[str, Any] = {"thread_id": thread_id, "openbox_run_seed": uuid.uuid4().hex, **extra_configurable}
    if status_cb is not None:
        configurable["openbox_status_cb"] = status_cb
    return {"configurable": configurable}


def _get_configurable() -> dict[str, Any]:
    try:
        config = get_config()
    except RuntimeError:
        return {}
    return (config or {}).get("configurable") or {}


async def _notify_status_cb(message: dict[str, Any]) -> None:
    status_cb = _get_configurable().get("openbox_status_cb")
    if status_cb is not None:
        await status_cb(message)


def _extract_thread_id() -> str:
    return _get_configurable().get("thread_id") or "default"


def _extract_workflow_run_ids(thread_id: str) -> tuple[str, str]:
    seed = _get_configurable().get("openbox_run_seed")
    if not seed:
        warnings.warn(
            "[OpenBox] No 'openbox_run_seed' in config.configurable — pass "
            "config=per_turn_config(thread_id) to ainvoke(). Falling back to "
            "one workflow per thread_id (persistent-session model) instead "
            "of one per turn.",
            stacklevel=3,
        )
        seed = "persistent"
    return f"{thread_id}-{seed[:8]}", f"{thread_id}-run-{seed[8:16] or seed[:8]}"


def _extract_text(message: BaseMessage) -> str | None:
    content = message.content
    if isinstance(content, str):
        return content or None
    if isinstance(content, list):
        parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        joined = "".join(parts)
        return joined or None
    return None


def _extract_token_usage(message: BaseMessage) -> tuple[int | None, int | None, int | None]:
    usage = getattr(message, "usage_metadata", None)
    if not usage:
        return None, None, None
    return usage.get("input_tokens"), usage.get("output_tokens"), usage.get("total_tokens")


# ═══════════════════════════════════════════════════════════════════
# Options
# ═══════════════════════════════════════════════════════════════════


@dataclass
class OpenBoxAgentMiddlewareOptions:
    """Configuration for `OpenBoxAgentMiddleware`."""

    client: GovernanceClient | None = None
    on_api_error: str = "fail_open"
    send_chain_start_event: bool = True
    send_chain_end_event: bool = True
    send_tool_start_event: bool = True
    send_tool_end_event: bool = True
    send_llm_start_event: bool = True
    send_llm_end_event: bool = True
    skip_tool_types: set[str] = field(default_factory=set)
    agent_name: str | None = None
    task_queue: str = "langgraph"
    tool_type_map: dict[str, str] = field(default_factory=dict)
    hitl_poll_interval_ms: int = 5_000
    sqlalchemy_engine: Any = None


# ═══════════════════════════════════════════════════════════════════
# OpenBoxAgentMiddleware
# ═══════════════════════════════════════════════════════════════════


class OpenBoxAgentMiddleware(AgentMiddleware):
    """Governs a `langchain.agents.create_agent` agent via direct interception.

    Usage:
        governed = create_openbox_agent_middleware(
            api_url=os.environ["OPENBOX_URL"],
            api_key=os.environ["OPENBOX_API_KEY"],
            agent_name="MyAgent",
        )
        agent = create_agent(model=llm, tools=[...], middleware=[governed])
        result = await agent.ainvoke(
            {"messages": [...]},
            config={"configurable": {"thread_id": session_id}},
        )

    One workflow per `ainvoke()` call (per-turn, sealed with WorkflowCompleted
    before the call returns) — matches the OpenBox Temporal SDK's
    one-workflow-per-execution model. Construct ONE middleware instance and
    reuse it for every conversation; do not construct a new one per session.
    """

    def __init__(self, options: OpenBoxAgentMiddlewareOptions | None = None) -> None:
        super().__init__()
        opts = options or OpenBoxAgentMiddlewareOptions()
        self._config = merge_config({
            "on_api_error": opts.on_api_error,
            "send_chain_start_event": opts.send_chain_start_event,
            "send_chain_end_event": opts.send_chain_end_event,
            "send_tool_start_event": opts.send_tool_start_event,
            "send_tool_end_event": opts.send_tool_end_event,
            "send_llm_start_event": opts.send_llm_start_event,
            "send_llm_end_event": opts.send_llm_end_event,
            "skip_tool_types": opts.skip_tool_types,
            "agent_name": opts.agent_name,
            "task_queue": opts.task_queue,
            "tool_type_map": opts.tool_type_map,
        })
        self._hitl_poll_interval_ms = opts.hitl_poll_interval_ms

        if opts.client:
            self._client = opts.client
        else:
            gc = get_global_config()
            self._client = GovernanceClient(
                api_url=gc.api_url,
                api_key=gc.api_key,
                timeout=gc.governance_timeout,
                on_api_error=self._config.on_api_error,
                agent_did=gc.agent_did,
                agent_private_key=gc.agent_private_key,
            )

        gc = get_global_config()
        self._span_processor: "WorkflowSpanProcessor | None" = None
        if gc and gc.api_url and gc.api_key:
            self._span_processor = ensure_opentelemetry_for_governance(
                api_url=gc.api_url,
                api_key=gc.api_key,
                ignored_urls=[gc.api_url, "pndsn.com", "pubnub.com", "config.blocks.ai"],
                api_timeout=gc.governance_timeout,
                on_api_error=self._config.on_api_error,
                sqlalchemy_engine=opts.sqlalchemy_engine,
                agent_did=gc.agent_did,
                agent_private_key=gc.agent_private_key,
            )
            # No sync_mode — direct interception makes trace_id resolution
            # deterministic. Leaving sync_mode off is deliberate: the whole
            # point of this module is not needing that fallback.

    # ─────────────────────────────────────────────────────────────
    # before_agent / after_agent — workflow lifecycle
    # ─────────────────────────────────────────────────────────────

    async def abefore_agent(self, state: Any, runtime: "Runtime[Any]") -> dict[str, Any] | None:
        # No reset_dedup() here: `self._client` is shared across every
        # concurrent invocation of this middleware instance (see class
        # docstring), so resetting its dedup state from one invocation's
        # before_agent would affect every OTHER invocation currently in
        # flight. Unlike the old astream_events()-based handler, this
        # architecture doesn't need it: activity_id is a fresh UUID per
        # activity, so (activity_id, event_type) dedup keys never collide
        # across invocations or turns — dedup was only ever needed for the
        # old model's persistent, reused-activity-id workflow variant.
        thread_id = _extract_thread_id()
        workflow_id, run_id = _extract_workflow_run_ids(thread_id)

        messages = state.get("messages") or []
        user_prompt = None
        for msg in reversed(messages):
            if getattr(msg, "type", None) in ("human", "generic"):
                user_prompt = _extract_text(msg)
                break
        if user_prompt:
            await self._client.evaluate_event(LangChainGovernanceEvent(
                source="workflow-telemetry", event_type="SignalReceived",
                workflow_id=workflow_id, run_id=run_id,
                workflow_type=self._config.agent_name or "LangChainRun",
                task_queue=self._config.task_queue, timestamp=rfc3339_now(),
                session_id=thread_id, activity_id=f"{run_id}-sig",
                activity_type="user_prompt", signal_name="user_prompt",
                signal_args=[user_prompt],
            ))

        if self._config.send_chain_start_event:
            await self._client.evaluate_event(LangChainGovernanceEvent(
                source="workflow-telemetry", event_type="WorkflowStarted",
                workflow_id=workflow_id, run_id=run_id,
                workflow_type=self._config.agent_name or "LangChainRun",
                task_queue=self._config.task_queue, timestamp=rfc3339_now(),
                session_id=thread_id, activity_id=f"{run_id}-wf",
                activity_type=self._config.agent_name or "LangChainRun",
                activity_input=[safe_serialize(state)],
            ))
        return None

    async def aafter_agent(self, state: Any, runtime: "Runtime[Any]") -> dict[str, Any] | None:
        if not self._config.send_chain_end_event:
            return None
        thread_id = _extract_thread_id()
        workflow_id, run_id = _extract_workflow_run_ids(thread_id)
        await self._client.evaluate_event(LangChainGovernanceEvent(
            source="workflow-telemetry", event_type="WorkflowCompleted",
            workflow_id=workflow_id, run_id=run_id,
            workflow_type=self._config.agent_name or "LangChainRun",
            task_queue=self._config.task_queue, timestamp=rfc3339_now(),
            session_id=thread_id, activity_id=f"{run_id}-wf",
            activity_type=self._config.agent_name or "LangChainRun",
            status="completed",
        ))
        return None

    # ─────────────────────────────────────────────────────────────
    # Shared: run handler() inside a real OTel span for this activity
    # ─────────────────────────────────────────────────────────────

    async def _run_with_activity_context(
        self,
        workflow_id: str,
        run_id: str,
        thread_id: str,
        activity_id: str,
        activity_type: str,
        call: Callable[[], Awaitable[Any]],
    ) -> Any:
        """Run `call()` (the model/tool handler) inside a real OTel span
        registered as this activity's trace, then clear it.

        Mirrors the OpenBox Temporal SDK's `_run_activity`:
        `with tracer.start_as_current_span(...): register_trace(...); await
        self.next.execute_activity(input)`. Because `call()` executes
        entirely inside this `with` block, any HTTP call it makes — even
        from a `run_in_executor` thread, since LangChain's own executor
        helper explicitly copies the current context — is a genuine OTel
        child span sharing this exact trace_id. Hook attribution then
        resolves via the SDK's ordinary primary trace_id lookup, not any
        fallback heuristic.
        """
        if self._span_processor is None:
            return await call()

        with _otel_tracer.start_as_current_span(
            f"activity.{activity_type}",
            attributes={"openbox.workflow_id": workflow_id, "openbox.activity_id": activity_id},
        ) as span:
            self._span_processor.register_trace(
                span.get_span_context().trace_id, workflow_id, activity_id
            )
            self._span_processor.set_activity_context(workflow_id, activity_id, {
                "source": "workflow-telemetry", "event_type": "ActivityStarted",
                "workflow_id": workflow_id, "run_id": run_id,
                "workflow_type": self._config.agent_name or "LangChainRun",
                "task_queue": self._config.task_queue, "session_id": thread_id,
                "activity_id": activity_id, "activity_type": activity_type,
            })
            try:
                return await call()
            finally:
                self._span_processor.clear_activity_context(workflow_id, activity_id)

    # ─────────────────────────────────────────────────────────────
    # awrap_model_call — LLM governance
    # ─────────────────────────────────────────────────────────────

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[Any]],
    ) -> Any:
        if not self._config.send_llm_start_event:
            return await handler(request)

        thread_id = _extract_thread_id()
        workflow_id, run_id = _extract_workflow_run_ids(thread_id)
        activity_id = uuid.uuid4().hex
        prompt_text = "\n".join(t for m in request.messages if (t := _extract_text(m)))
        model_name = getattr(getattr(request, "model", None), "model_name", None) or "unknown"

        started = await self._client.evaluate_event(LangChainGovernanceEvent(
            source="workflow-telemetry", event_type="LLMStarted",
            workflow_id=workflow_id, run_id=run_id,
            workflow_type=self._config.agent_name or "LangChainRun",
            task_queue=self._config.task_queue, timestamp=rfc3339_now(),
            session_id=thread_id, activity_id=activity_id,
            activity_type="llm_call", activity_input=[{"prompt": prompt_text}],
            llm_model=model_name, prompt=prompt_text,
        ))

        if started is not None:
            result = enforce_verdict(started, "llm_start")
            if result.requires_hitl:
                await _notify_status_cb({"type": "approval_pending", "message": "Waiting for OpenBox approval…"})
                await poll_until_decision(
                    self._client,
                    HITLPollParams(workflow_id, run_id, activity_id, "llm_call"),
                    HITLConfig(poll_interval_ms=self._hitl_poll_interval_ms),
                )
            if started.guardrails_result and started.guardrails_result.input_type == "activity_input":
                redacted = started.guardrails_result.redacted_input
                if isinstance(redacted, list) and redacted and isinstance(redacted[0], dict):
                    redacted_text = redacted[0].get("prompt")
                    if isinstance(redacted_text, str) and request.messages:
                        new_messages = list(request.messages)
                        last = new_messages[-1]
                        new_messages[-1] = last.model_copy(update={"content": redacted_text})
                        request = request.override(messages=new_messages)

        response = await self._run_with_activity_context(
            workflow_id, run_id, thread_id, activity_id, "llm_call",
            lambda: handler(request),
        )

        if not self._config.send_llm_end_event:
            return response

        output_message = response.result[0] if getattr(response, "result", None) else None
        completion_text = _extract_text(output_message) if output_message else None
        in_tok, out_tok, total_tok = _extract_token_usage(output_message) if output_message else (None, None, None)
        has_tool_calls = bool(getattr(output_message, "tool_calls", None)) if output_message else False

        completed = await self._client.evaluate_event(LangChainGovernanceEvent(
            source="workflow-telemetry", event_type="LLMCompleted",
            workflow_id=workflow_id, run_id=run_id,
            workflow_type=self._config.agent_name or "LangChainRun",
            task_queue=self._config.task_queue, timestamp=rfc3339_now(),
            session_id=thread_id, activity_id=activity_id,
            activity_type="llm_call", status="completed",
            llm_model=model_name, input_tokens=in_tok, output_tokens=out_tok,
            total_tokens=total_tok, has_tool_calls=has_tool_calls,
            completion=completion_text,
            activity_output=safe_serialize(completion_text),
        ))
        if completed is not None:
            enforce_verdict(completed, "llm_end")
        return response

    # ─────────────────────────────────────────────────────────────
    # awrap_tool_call — tool governance
    # ─────────────────────────────────────────────────────────────

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage]],
    ) -> ToolMessage:
        tool_name = request.tool_call["name"]
        if tool_name in self._config.skip_tool_types:
            return await handler(request)

        thread_id = _extract_thread_id()
        workflow_id, run_id = _extract_workflow_run_ids(thread_id)
        activity_id = uuid.uuid4().hex
        tool_type = self._config.tool_type_map.get(tool_name)
        tool_args = request.tool_call.get("args")

        if self._config.send_tool_start_event:
            started = await self._client.evaluate_event(LangChainGovernanceEvent(
                source="workflow-telemetry", event_type="ToolStarted",
                workflow_id=workflow_id, run_id=run_id,
                workflow_type=self._config.agent_name or "LangChainRun",
                task_queue=self._config.task_queue, timestamp=rfc3339_now(),
                session_id=thread_id, activity_id=activity_id,
                activity_type=tool_name, activity_input=[safe_serialize(tool_args)],
                tool_name=tool_name, tool_type=tool_type,
            ))
            if started is not None:
                result = enforce_verdict(started, "tool_start")
                if result.requires_hitl:
                    await _notify_status_cb({"type": "approval_pending", "message": "Waiting for OpenBox approval…"})
                    await poll_until_decision(
                        self._client,
                        HITLPollParams(workflow_id, run_id, activity_id, tool_name),
                        HITLConfig(poll_interval_ms=self._hitl_poll_interval_ms),
                    )
                if started.guardrails_result and started.guardrails_result.input_type == "activity_input":
                    redacted = started.guardrails_result.redacted_input
                    if isinstance(redacted, dict):
                        modified_call = {**request.tool_call, "args": redacted}
                        request = request.override(tool_call=modified_call)

        result = await self._run_with_activity_context(
            workflow_id, run_id, thread_id, activity_id, tool_name,
            lambda: handler(request),
        )

        if not self._config.send_tool_end_event:
            return result

        tool_output = getattr(result, "content", result)
        completed = await self._client.evaluate_event(LangChainGovernanceEvent(
            source="workflow-telemetry", event_type="ToolCompleted",
            workflow_id=workflow_id, run_id=run_id,
            workflow_type=self._config.agent_name or "LangChainRun",
            task_queue=self._config.task_queue, timestamp=rfc3339_now(),
            session_id=thread_id, activity_id=activity_id,
            activity_type=tool_name, tool_name=tool_name, tool_type=tool_type,
            status="completed",
            activity_output=safe_serialize({"result": tool_output} if isinstance(tool_output, str) else tool_output),
        ))
        if completed is not None:
            enforce_verdict(completed, "tool_end")
        return result


# ═══════════════════════════════════════════════════════════════════
# Factory
# ═══════════════════════════════════════════════════════════════════


def create_openbox_agent_middleware(
    *,
    api_url: str,
    api_key: str,
    governance_timeout: float = 30.0,
    validate: bool = True,
    agent_did: str | None = None,
    agent_private_key: str | None = None,
    **middleware_kwargs: Any,
) -> OpenBoxAgentMiddleware:
    """Create a fully configured `OpenBoxAgentMiddleware` for `create_agent(middleware=[...])`.

    Mirrors `create_openbox_graph_handler` — same credential validation, same
    GovernanceClient/OTel wiring — but built on LangChain's `AgentMiddleware`
    (`awrap_tool_call`/`awrap_model_call` call the tool/model handler inline,
    in the same coroutine) instead of `astream_events()`. See this module's
    docstring for why that eliminates the need for `sync_mode`.

    Construct ONE instance and reuse it across every conversation the
    process handles — do not construct a new one per chat session.

    Args:
        api_url: Base URL of your OpenBox Core instance.
        api_key: API key in `obx_live_*` or `obx_test_*` format.
        governance_timeout: HTTP timeout in seconds for governance calls.
        validate: If True, validates the API key against the server on startup.
        agent_did: Optional OpenBox agent DID. Falls back to `OPENBOX_AGENT_DID`.
        agent_private_key: Optional raw Ed25519 private key seed. Falls back to
            `OPENBOX_AGENT_PRIVATE_KEY`.
        **middleware_kwargs: Additional keyword arguments forwarded to
            `OpenBoxAgentMiddlewareOptions`.
    """
    initialize(
        api_url=api_url,
        api_key=api_key,
        governance_timeout=governance_timeout,
        validate=validate,
        agent_did=agent_did,
        agent_private_key=agent_private_key,
    )
    options = OpenBoxAgentMiddlewareOptions(
        **{k: v for k, v in middleware_kwargs.items() if hasattr(OpenBoxAgentMiddlewareOptions, k)},
    )
    return OpenBoxAgentMiddleware(options)
