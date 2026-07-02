"""
OpenBox Governed Chat Agent — Blocks Network handler.

Architecture
────────────
Blocks Network calls handler(task, ctx) for every incoming request task.

Inside the handler we:
  1. Parse the Blocks request (text + optional sessionId).
  2. Build / reuse a per-session LangGraph ReAct agent wrapped in OpenBox governance.
  3. Invoke governed.ainvoke(…) — this streams every LLM call, tool invocation,
     chain start/end through OpenBox Core, creating a full audit span for the session.
  4. Return the reply + sessionId back to Blocks as a JSON artifact.

OpenBox governance layers active on every turn
────────────────────────────────────────────────
  • Layer 1  — LangGraph event stream: WorkflowStarted, LLMStarted/Completed,
               ActivityStarted/Completed (tool calls), WorkflowCompleted.
  • Layer 2  — HTTP hook governance: any outbound HTTP made by tools is
               intercepted via httpx instrumentation before it executes.
  • Layer 3  — Activity context: every hook-level span is linked back to the
               tool call that triggered it via trace_id → activity_id mapping.

Session management
──────────────────
Sessions are kept in an in-process dict keyed by sessionId (the LangGraph
thread_id).  The governed handler is created once per session and reused,
so OpenBox sees a continuous workflow for the lifetime of the conversation.
For production, persist sessions externally (Redis / Postgres) and reconstruct
the governed handler from the stored thread_id.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import logging
import os
import re
import uuid
import time
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

# ── Blocks SDK imports ────────────────────────────────────────────────────────
from blocks_network.types import StartTaskMessage, TaskContext

# ── LangGraph / LangChain imports ─────────────────────────────────────────────
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

# ── OpenBox LangGraph SDK ─────────────────────────────────────────────────────
from openbox_langgraph import create_openbox_graph_handler
from openbox_langgraph.types import (
    LangChainGovernanceEvent,
    rfc3339_now,
    LangGraphStreamEvent,
)
from openbox_langgraph.langgraph_handler import (
    _RootRunTracker,
    _RunBufferManager,
    _GuardrailsCallbackHandler,
)
from openbox_langgraph.errors import (
    GovernanceBlockedError,
    GovernanceHaltError,
    GuardrailsValidationError,
    ApprovalRejectedError,
    ApprovalExpiredError,
)
from openbox_langgraph.hitl import poll_until_decision, HITLPollParams

# ── OpenTelemetry (custom spans) ───────────────────────────────────────────────
from opentelemetry import trace
from langchain_core.callbacks.base import AsyncCallbackHandler

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
_log = logging.getLogger("openbox_blocks_agent")
_tracer = trace.get_tracer("openbox_blocks_agent")

# ═══════════════════════════════════════════════════════════════════════════════
# Session registry
# key: sessionId (str)  →  value: {"handler": OpenBoxLangGraphHandler, "turns": int}
# ═══════════════════════════════════════════════════════════════════════════════
_sessions: Dict[str, Dict[str, Any]] = {}


def _blocked_output(err: "GovernanceBlockedError") -> Dict[str, Any]:
    """Build a graceful 'blocked' result when a policy BLOCK/HALT verdict fires.

    Instead of surfacing a 500 error (or worse, letting the LLM answer anyway),
    we return a synthetic assistant message so the UI shows a clear policy
    notice and no model-generated content is ever produced.
    """
    reason = (str(err) or "").strip()
    verdict = getattr(err, "verdict", "block")
    if reason and reason.lower() not in ("block", "halt"):
        message = f"Blocked by OpenBox policy: {reason}"
    else:
        message = "Blocked by OpenBox policy."
    return {
        "messages": [AIMessage(content=message)],
        "openbox_blocked": True,
        "openbox_verdict": verdict,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Tools available to the governed agent
# ═══════════════════════════════════════════════════════════════════════════════

@tool
def get_current_time() -> str:
    """Return the current UTC time in ISO-8601 format."""
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


@tool
def calculate(expression: str) -> str:
    """
    Safely evaluate a basic mathematical expression and return the result.

    Args:
        expression: A mathematical expression string, e.g. '2 + 2' or '(10 * 3) / 2'.
    """
    # Allow only safe characters
    allowed = re.compile(r"^[\d\s\+\-\*\/\(\)\.\%\*\*]+$")
    if not allowed.match(expression):
        return "Error: expression contains invalid characters."
    try:
        result = eval(expression, {"__builtins__": {}})  # noqa: S307 (sandboxed)
        return str(result)
    except Exception as exc:
        return f"Error: {exc}"


@tool
def get_agent_info() -> str:
    """Return information about this governed agent and its OpenBox governance configuration."""
    agent_did = os.getenv("OPENBOX_AGENT_DID", "not configured")
    openbox_url = os.getenv("OPENBOX_URL", "not configured")
    return json.dumps({
        "agent": "OpenBox Governed Chat Agent",
        "framework": "LangGraph + Blocks Network",
        "governance": "OpenBox AI",
        "openbox_url": openbox_url,
        "agent_did": agent_did,
        "tools": ["get_current_time", "calculate", "get_agent_info"],
    }, indent=2)


TOOLS = [get_current_time, calculate, get_agent_info]


# ═══════════════════════════════════════════════════════════════════════════════
# Governed handler factory
# ═══════════════════════════════════════════════════════════════════════════════

async def _create_governed_handler(session_id: str):
    """
    Build a LangGraph ReAct agent and wrap it with OpenBox governance.

    The thread_id passed to ainvoke() is the Blocks sessionId, so OpenBox
    can correlate all turns of a conversation into a single workflow.
    """
    api_key = os.environ["OPENBOX_API_KEY"]
    openbox_url = os.environ["OPENBOX_URL"]
    agent_did = os.getenv("OPENBOX_AGENT_DID")
    agent_private_key = os.getenv("OPENBOX_AGENT_PRIVATE_KEY")

    # Build the LangGraph ReAct agent.
    # Use the OpenAI Responses API so each LLM turn is captured as a single
    # `llm_completion` activity with exactly two spans (started + completed),
    # matching the OpenBox reference. Native ChatOpenAI keeps real tool binding.
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=os.environ["OPENAI_API_KEY"],
        use_responses_api=True,
    )
    # MemorySaver stores conversation history per thread_id (= sessionId)
    memory = MemorySaver()
    graph = create_react_agent(
        model=llm,
        tools=TOOLS,
        checkpointer=memory,
    )

    _log.info("Creating OpenBox governed handler for session %s", session_id)

    governed = create_openbox_graph_handler(
        graph=graph,
        api_url=openbox_url,
        api_key=api_key,
        agent_did=agent_did,
        agent_private_key=agent_private_key,
        agent_name="openbox_governed_chat",   # must match dashboard agent name
        session_id=session_id,
        task_queue="blocks-network",
        on_api_error="fail_open",             # allow through if OpenBox unreachable
        send_chain_start_event=False,
        send_chain_end_event=False,
        send_tool_start_event=True,
        send_tool_end_event=True,
        # Disable pre-screen LLMStarted so the guardrails callback's LLMStarted
        # (activity_id=callback run_id) is the single ActivityStarted row. This
        # ensures both HTTP spans (started/completed) attach under the same row.
        send_llm_start_event=True,
        send_llm_end_event=True,
        enable_telemetry=True,
    )

    # Enable sync-mode activity-context resolution on the span processor.
    # LangGraph runs each LLM/tool call in a fresh asyncio.Task, so the OTel
    # trace_id of an outbound HTTP request rarely matches the activity's
    # registered trace_id. Without this, the SDK's "started" + "completed"
    # HTTP governance spans only resolve when exactly one activity context
    # exists (first simple turn) and are dropped on tool/multi-turn calls.
    # Sync mode resolves every HTTP hook to the most-recent activity context,
    # which is correct for a sequential ReAct chat agent and yields the two
    # llm_completion spans (started + completed) per LLM call expected by OpenBox.
    sp = getattr(governed, "_span_processor", None)
    if sp is not None and hasattr(sp, "set_sync_mode"):
        sp.set_sync_mode(True)
        _log.info("Enabled sync-mode activity-context resolution for HTTP spans")

    class _LastHumanGuardrailsCallback(AsyncCallbackHandler):
        def __init__(
            self,
            *,
            client,
            config,
            workflow_id: str,
            run_id: str,
            thread_id: str,
            llm_activity_map: dict[str, str] | None = None,
            status_cb=None,
        ) -> None:
            super().__init__()
            self._client = client
            self._config = config
            self._workflow_id = workflow_id
            self._run_id = run_id
            self._thread_id = thread_id
            self._llm_activity_map = llm_activity_map if llm_activity_map is not None else {}
            self._status_cb = status_cb
            # Track the latest governance decision so we can surface it in the result
            self._last_verdict: str | None = None
            self._last_reason: str | None = None

        async def on_chat_model_start(
            self,
            serialized: dict[str, Any],
            messages: list[list[Any]],
            *,
            run_id,  # UUID
            parent_run_id=None,
            tags=None,
            metadata=None,
            **kwargs: Any,
        ) -> None:
            # Extract ONLY the latest human/user message across all groups
            last_human: str | None = None
            for group in reversed(messages or []):
                for msg in reversed(group or []):
                    role = getattr(msg, "type", None) or getattr(msg, "role", None) or ""
                    if role in ("human", "user", "generic"):
                        content = getattr(msg, "content", None)
                        if isinstance(content, str) and content.strip():
                            last_human = content
                            break
                        if isinstance(content, list):
                            for part in reversed(content):
                                if isinstance(part, dict) and part.get("type") == "text" and part.get("text", "").strip():
                                    last_human = part.get("text")
                                    break
                    if last_human:
                        break
                if last_human:
                    break

            if not last_human:
                return

            model_name = (
                serialized.get("name")
                or (serialized.get("id") or [None])[-1]
                or "LLM"
            )
            event_run_id = str(run_id)

            gov = LangChainGovernanceEvent(
                source="workflow-telemetry",
                event_type="LLMStarted",
                workflow_id=self._workflow_id,
                run_id=self._run_id,
                workflow_type=self._config.agent_name or "LangGraphRun",
                task_queue=self._config.task_queue,
                timestamp=rfc3339_now(),
                session_id=self._config.session_id,
                activity_id=event_run_id,
                activity_type="llm_call",
                activity_input=[{"prompt": last_human}],
                llm_model=model_name,
                prompt=last_human,
            )

            response = await self._client.evaluate_event(gov)
            self._llm_activity_map[event_run_id] = event_run_id
            if response is None:
                return

            verdict = getattr(response, "verdict", None) or getattr(response, "decision", None)
            verdict = verdict.lower() if isinstance(verdict, str) else verdict
            reason = getattr(response, "reason", None)
            # Persist the latest decision for this turn
            self._last_verdict = verdict
            self._last_reason = reason

            # Always log the live OpenBox verdict for this prompt so it is clear
            # whether a turn was allowed, blocked, or sent for approval.
            _log.info(
                "[OpenBox] llm_call verdict=%s reason=%s prompt=%r",
                verdict, reason, (last_human or "")[:100],
            )

            # Enforce BLOCK / HALT verdicts: stop the LLM call entirely so no
            # model output is ever produced for a policy-blocked prompt.
            if verdict in ("block", "halt"):
                _log.info("[OpenBox] %s verdict on llm_call; stopping turn. reason=%s", verdict, reason)
                raise GovernanceBlockedError(
                    verdict,
                    reason or "Blocked by OpenBox policy",
                    "llm_call",
                )

            if verdict == "require_approval":
                # Notify the UI that this turn is waiting on a human approval.
                if self._status_cb is not None:
                    try:
                        await self._status_cb({
                            "type": "approval_pending",
                            "message": "Your request requires approval from OpenBox. Waiting for a decision\u2026",
                        })
                    except Exception:
                        pass
                try:
                    await poll_until_decision(
                        self._client,
                        HITLPollParams(
                            workflow_id=self._workflow_id,
                            run_id=self._run_id,
                            activity_id=event_run_id,
                            activity_type="llm_call",
                        ),
                        self._config.hitl,
                    )
                except GovernanceBlockedError:
                    raise
                except (ApprovalRejectedError, ApprovalExpiredError) as _e:
                    # Not approved -> fail closed: stop the turn, no LLM output.
                    raise GovernanceBlockedError(
                        "block",
                        str(_e) or "Request was not approved by OpenBox",
                        "llm_call",
                    )

            # Apply PII redaction to the LAST human message only
            gr = getattr(response, "guardrails_result", None)
            if gr and getattr(gr, "input_type", None) == "activity_input" and getattr(gr, "redacted_input", None) is not None:
                redacted = gr.redacted_input
                red_text: str | None = None
                if isinstance(redacted, list) and redacted:
                    first = redacted[0]
                    if isinstance(first, dict):
                        red_text = first.get("prompt")
                    elif isinstance(first, str):
                        red_text = first
                elif isinstance(redacted, str):
                    red_text = redacted
                if red_text and red_text != last_human:
                    for group in reversed(messages or []):
                        for msg in reversed(group or []):
                            role = getattr(msg, "type", None) or getattr(msg, "role", None) or ""
                            if role in ("human", "user", "generic"):
                                try:
                                    if isinstance(getattr(msg, "content", None), str):
                                        msg.content = red_text  # type: ignore[attr-defined]
                                        return
                                except Exception:
                                    return

    async def _ainvoke_persistent(input: dict[str, Any], *, config: dict[str, Any] | None = None, status_cb=None, **kwargs: Any) -> dict[str, Any]:
        cfg = dict(config or {})
        conf = cfg.get("configurable") or {}
        thread_id = conf.get("thread_id") or session_id
        workflow_id = session_id
        run_id = session_id
        root_tracker = _RootRunTracker()
        buffer = _RunBufferManager()
        final_output: dict[str, Any] = {}

        # ── SignalReceived (first turn only) — attach first user prompt to the live session
        try:
            sess = _sessions.get(session_id)
            if sess is not None and not sess.get("signal_sent", False):
                _sig_messages = input.get("messages") or []
                _user_prompt: str | None = None
                for _msg in reversed(_sig_messages):
                    if isinstance(_msg, dict):
                        if _msg.get("role") in ("user", "human"):
                            _user_prompt = _msg.get("content") or None
                            break
                    elif hasattr(_msg, "type") and getattr(_msg, "type", None) in ("human", "generic"):
                        _c = _msg.content
                        _user_prompt = _c if isinstance(_c, str) else None
                        break
                if _user_prompt:
                    sig_event = LangChainGovernanceEvent(
                        source="workflow-telemetry",
                        event_type="SignalReceived",
                        workflow_id=workflow_id,
                        run_id=run_id,
                        workflow_type=getattr(governed, "_config").agent_name or "LangGraphRun",
                        task_queue=getattr(governed, "_config").task_queue,
                        timestamp=rfc3339_now(),
                        session_id=getattr(governed, "_config").session_id,
                        activity_id=f"{run_id}-sig-{uuid.uuid4().hex[:6]}",
                        activity_type="user_prompt",
                        signal_name="user_prompt",
                        signal_args=[_user_prompt],
                    )
                    await getattr(governed, "_client").evaluate_event(sig_event)
                    sess["signal_sent"] = True
        except Exception as _e:
            _log.debug("SignalReceived emit skipped: %s", _e)

        llm_activity_map: dict[str, str] = {}
        guardrails_cb = _LastHumanGuardrailsCallback(
            client=getattr(governed, "_client"),
            config=getattr(governed, "_config"),
            workflow_id=workflow_id,
            run_id=run_id,
            thread_id=thread_id,
            llm_activity_map=llm_activity_map,
            status_cb=status_cb,
        )
        cfg["callbacks"] = [*list(cfg.get("callbacks") or []), guardrails_cb]

        try:
            async for event in governed._graph.astream_events(input, config=cfg, version="v2", **kwargs):
                stream_event = LangGraphStreamEvent.from_dict(event)
                await governed._process_event(
                    stream_event, thread_id, workflow_id, run_id, root_tracker, buffer,
                    workflow_started_sent=False, llm_activity_map=llm_activity_map,
                )
                if (
                    stream_event.event == "on_chain_end"
                    and root_tracker.root_run_id == stream_event.run_id
                ):
                    output = stream_event.data.get("output")
                    if isinstance(output, dict):
                        final_output = output
        except GovernanceBlockedError as hook_err:
            if hook_err.verdict in ("block", "halt"):
                return _blocked_output(hook_err)
            if hook_err.verdict != "require_approval":
                raise
            _log.info("[OpenBox] Hook REQUIRE_APPROVAL during ainvoke, polling")
            if status_cb is not None:
                try:
                    await status_cb({
                        "type": "approval_pending",
                        "message": "Your request requires approval from OpenBox. Waiting for a decision\u2026",
                    })
                except Exception:
                    pass
            try:
                await poll_until_decision(
                    getattr(governed, "_client"),
                    HITLPollParams(workflow_id=workflow_id, run_id=run_id, activity_id=f"{run_id}-hook", activity_type="hook"),
                    getattr(governed, "_config").hitl,
                )
            except (ApprovalRejectedError, ApprovalExpiredError) as _e:
                return _blocked_output(GovernanceBlockedError("block", str(_e) or "Request was not approved by OpenBox", "hook"))
            except GovernanceBlockedError as _be:
                return _blocked_output(_be)
            _log.info("[OpenBox] Approval granted, retrying ainvoke")
            final_output = await governed._graph.ainvoke(input, config=cfg, **kwargs)
        except Exception as exc:
            hook_err = None
            try:
                from openbox_langgraph.langgraph_handler import _extract_governance_blocked as _egb
                hook_err = _egb(exc)
            except Exception:
                hook_err = None
            if hook_err is not None and hook_err.verdict in ("block", "halt"):
                return _blocked_output(hook_err)
            if hook_err is None or hook_err.verdict != "require_approval":
                raise
            _log.info("[OpenBox] Hook REQUIRE_APPROVAL (wrapped) during ainvoke, polling")
            if status_cb is not None:
                try:
                    await status_cb({
                        "type": "approval_pending",
                        "message": "Your request requires approval from OpenBox. Waiting for a decision\u2026",
                    })
                except Exception:
                    pass
            try:
                await poll_until_decision(
                    getattr(governed, "_client"),
                    HITLPollParams(workflow_id=workflow_id, run_id=run_id, activity_id=f"{run_id}-hook", activity_type="hook"),
                    getattr(governed, "_config").hitl,
                )
            except (ApprovalRejectedError, ApprovalExpiredError) as _e:
                return _blocked_output(GovernanceBlockedError("block", str(_e) or "Request was not approved by OpenBox", "hook"))
            except GovernanceBlockedError as _be:
                return _blocked_output(_be)
            final_output = await governed._graph.ainvoke(input, config=cfg, **kwargs)

        # Surface the last verdict/reason if not already present (e.g., allow case)
        if isinstance(final_output, dict) and "openbox_verdict" not in final_output:
            try:
                final_output["openbox_verdict"] = getattr(guardrails_cb, "_last_verdict", None)
                final_output["openbox_reason"] = getattr(guardrails_cb, "_last_reason", None)
            except Exception:
                pass

        return final_output

    setattr(governed, "ainvoke", _ainvoke_persistent)

    return governed


# ═══════════════════════════════════════════════════════════════════════════════
# Session helpers
# ═══════════════════════════════════════════════════════════════════════════════

async def _get_or_create_session(session_id: str) -> Dict[str, Any]:
    if session_id not in _sessions:
        governed = await _create_governed_handler(session_id)
        _sessions[session_id] = {
            "handler": governed,
            "turns": 0,
            "created_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
            "created_t0": time.monotonic(),
        }
        _log.info("New governed session created: %s", session_id)
        client = getattr(governed, "_client", None)
        cfg = getattr(governed, "_config", None)
        if client is not None and cfg is not None:
            ev = LangChainGovernanceEvent(
                source="workflow-telemetry",
                event_type="WorkflowStarted",
                workflow_id=session_id,
                run_id=session_id,
                workflow_type=cfg.agent_name or "LangGraphRun",
                task_queue=cfg.task_queue,
                timestamp=rfc3339_now(),
                session_id=cfg.session_id,
                activity_id=f"{session_id}-wf",
                activity_type=cfg.agent_name or "LangGraphRun",
                activity_input=[{"session": session_id}],
            )
            await client.evaluate_event(ev)
    return _sessions[session_id]


async def end_session(session_id: str) -> None:
    """Send WorkflowCompleted for a live session and remove it from the registry."""
    sess = _sessions.get(session_id)
    if not sess:
        return
    governed = sess.get("handler")
    if governed is None:
        _sessions.pop(session_id, None)
        return
    client = getattr(governed, "_client", None)
    cfg = getattr(governed, "_config", None)
    try:
        if client is not None and cfg is not None:
            elapsed_ms = int((time.monotonic() - sess.get("created_t0", time.monotonic())) * 1000)
            ev = LangChainGovernanceEvent(
                source="workflow-telemetry",
                event_type="WorkflowCompleted",
                workflow_id=session_id,
                run_id=session_id,
                workflow_type=cfg.agent_name or "LangGraphRun",
                task_queue=cfg.task_queue,
                timestamp=rfc3339_now(),
                session_id=cfg.session_id,
                activity_id=f"{session_id}-wf",
                activity_type=cfg.agent_name or "LangGraphRun",
                status="completed",
                duration_ms=float(elapsed_ms),
                workflow_output={"closed": True},
            )
            await client.evaluate_event(ev)
    finally:
        _sessions.pop(session_id, None)


def end_all_sessions_sync() -> None:
    """Synchronously emit WorkflowCompleted for all live sessions.

    Invoked at process shutdown via atexit so Ctrl+C (KeyboardInterrupt)
    still results in a sealed session on the dashboard.
    """
    try:
        for session_id, sess in list(_sessions.items()):
            governed = sess.get("handler")
            if governed is None:
                _sessions.pop(session_id, None)
                continue
            client = getattr(governed, "_client", None)
            cfg = getattr(governed, "_config", None)
            if client is None or cfg is None:
                _sessions.pop(session_id, None)
                continue
            elapsed_ms = int((time.monotonic() - sess.get("created_t0", time.monotonic())) * 1000)
            ev = LangChainGovernanceEvent(
                source="workflow-telemetry",
                event_type="WorkflowCompleted",
                workflow_id=session_id,
                run_id=session_id,
                workflow_type=cfg.agent_name or "LangGraphRun",
                task_queue=cfg.task_queue,
                timestamp=rfc3339_now(),
                session_id=cfg.session_id,
                activity_id=f"{session_id}-wf",
                activity_type=cfg.agent_name or "LangGraphRun",
                status="completed",
                duration_ms=float(elapsed_ms),
                workflow_output={"closed": True, "reason": "process_exit"},
            )
            try:
                client.evaluate_event_sync(ev)
            except Exception:
                pass
            _sessions.pop(session_id, None)
    except Exception:
        pass


# Ensure sessions are closed on interpreter shutdown (including Ctrl+C)
atexit.register(end_all_sessions_sync)


def _new_session_id(task_id: Optional[str]) -> str:
    suffix = re.sub(r"[^a-z0-9]", "", (task_id or ""), flags=re.IGNORECASE)[:8].lower()
    return f"obx-{suffix or uuid.uuid4().hex[:8]}"


# ═══════════════════════════════════════════════════════════════════════════════
# Input parsing (mirrors blocks chat-agent pattern)
# ═══════════════════════════════════════════════════════════════════════════════

def _parse_input(parts: List[Any]):
    """Extract text and optional sessionId from Blocks request parts."""
    text: Optional[str] = None
    session_id: Optional[str] = None

    for part in parts:
        raw_text = (
            part.text if hasattr(part, "text") else
            part.get("text") if isinstance(part, dict) else None
        )
        if isinstance(raw_text, str):
            # The consumer may JSON-encode text + sessionId into the text field
            try:
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict):
                    text = parsed.get("text", raw_text)
                    session_id = parsed.get("sessionId")
                    continue
            except (json.JSONDecodeError, ValueError):
                pass
            text = raw_text

        # Check extra / dict fields
        extra = (
            part.extra if hasattr(part, "extra") else
            part if isinstance(part, dict) else {}
        )
        if isinstance(extra, dict):
            if "text" in extra and text is None:
                text = extra["text"]
            if "sessionId" in extra and session_id is None:
                session_id = extra["sessionId"]

    return text, session_id


# ═══════════════════════════════════════════════════════════════════════════════
# Blocks handler entry-point
# ═══════════════════════════════════════════════════════════════════════════════

def handler(task: StartTaskMessage, ctx: Optional[TaskContext] = None) -> Dict[str, Any]:
    """
    Blocks Network handler — synchronous entry-point.

    The Blocks runtime calls this for every incoming request task.
    We bridge into async via asyncio.run() / get_event_loop().
    """
    return asyncio.run(_async_handler(task, ctx))


async def _async_handler(
    task: StartTaskMessage,
    ctx: Optional[TaskContext],
) -> Dict[str, Any]:
    """Async implementation of the governed chat handler."""

    # ── 1. Parse input ───────────────────────────────────────────────────────
    parts = task.request_parts or []
    text, incoming_session_id = _parse_input(parts)

    if text is None:
        raise ValueError(
            'Missing request part with a "text" field. '
            'Send {"text": "<message>"} or {"text": "<msg>", "sessionId": "<id>"}'
        )

    # ── 2. Resolve session ───────────────────────────────────────────────────
    # Reuse an existing session (=thread) or create a fresh one
    if incoming_session_id and incoming_session_id in _sessions:
        session_id = incoming_session_id
    else:
        session_id = incoming_session_id or _new_session_id(task.task_id)

    session = await _get_or_create_session(session_id)
    session["turns"] += 1
    turn = session["turns"]
    turn_t0 = time.monotonic()

    if ctx:
        ctx.report_status(
            f"[OpenBox] Governed session {session_id} | turn {turn} | invoking LangGraph"
        )

    _log.info(
        "Session=%s turn=%d message=%r",
        session_id, turn, text[:80] + ("…" if len(text) > 80 else ""),
    )

    # ── 3. Invoke the governed agent ─────────────────────────────────────────
    # create_openbox_graph_handler returns a handler with .ainvoke() that:
    #   a) sends WorkflowStarted to OpenBox Core
    #   b) streams every LangGraph event through the governance layer
    #   c) enforces verdicts (allow / block / redact / HITL) at each step
    #   d) sends WorkflowCompleted with full span trace at the end
    governed = session["handler"]

    try:
        # Emit a custom OpenTelemetry span to mark signal receipt
        with _tracer.start_as_current_span("SignalReceived") as span:
            span.set_attribute("openbox.event_type", "SignalReceived")
            span.set_attribute("activity", "user_prompt")
            span.set_attribute("session.id", session_id)
            span.set_attribute("turn", turn)
            span.set_attribute("message.length", len(text))
            preview = text if len(text) <= 200 else text[:200] + "…"
            span.set_attribute("message.preview", preview)

        # Emit a custom span to mark the beginning of governed workflow execution
        with _tracer.start_as_current_span("WorkflowStarted") as span:
            span.set_attribute("openbox.event_type", "WorkflowStarted")
            span.set_attribute("session.id", session_id)
            span.set_attribute("turn", turn)
            span.set_attribute("agent.name", "openbox_governed_chat")

        result = await governed.ainvoke(
            {"messages": [HumanMessage(content=text)]},
            config={"configurable": {"thread_id": session_id}},
        )
    except Exception as exc:
        _log.exception("Governed invocation error for session %s: %s", session_id, exc)
        raise

    # ── 4. Extract reply ──────────────────────────────────────────────────────
    messages = result.get("messages", [])
    reply = ""
    if messages:
        last = messages[-1]
        reply = (
            last.content if hasattr(last, "content") else str(last)
        )
        if isinstance(reply, list):
            # Some models return structured content lists
            reply = " ".join(
                p.get("text", "") if isinstance(p, dict) else str(p)
                for p in reply
            )

    if ctx:
        ctx.report_status(f"[OpenBox] Turn {turn} complete — governance span sent to OpenBox")

    # ── 5. Build Blocks artifact ──────────────────────────────────────────────
    elapsed_ms = int((time.monotonic() - session.get("created_t0", turn_t0)) * 1000)
    session["last_turn_at"] = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
    turn_time_ms = int((time.monotonic() - turn_t0) * 1000)

    # Emit a custom completion marker with timing attributes
    with _tracer.start_as_current_span("WorkflowCompleted") as span:
        span.set_attribute("openbox.event_type", "WorkflowCompleted")
        span.set_attribute("session.id", session_id)
        span.set_attribute("turn", turn)
        span.set_attribute("session.uptime_ms", elapsed_ms)
        span.set_attribute("turn.time_ms", turn_time_ms)
        span.set_attribute("custom", True)
    payload = {
        "ok": True,
        "reply": reply,
        "sessionId": session_id,
        "turn": turn,
        "governance": {
            "governed": True,
            "agent_did": os.getenv("OPENBOX_AGENT_DID"),
            "openbox_url": os.getenv("OPENBOX_URL"),
            "span_sent": True,
            "session_started_at": session.get("created_at"),
            "session_uptime_ms": elapsed_ms,
            "turn_time_ms": turn_time_ms,
        },
    }

    return {
        "artifacts": [
            {
                "data": json.dumps(payload, indent=2),
                "mimeType": "application/json",
            }
        ]
    }
