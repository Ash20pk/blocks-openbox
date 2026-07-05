"""
OpenBox Governed LangGraph Agent — transport-agnostic core.

Built directly on `openbox_blocks` — an owned, vendored copy of the official
OpenBox LangGraph SDK (github.com/OpenBox-AI/openbox-langgraph-sdk-python),
extended with small, upstream-friendly additions instead of monkey-patching a
black-box dependency — see openbox-blocks-sdk/openbox_blocks/langgraph_handler.py
for the diff against upstream (`status_cb=` on `ainvoke`,
`OpenBoxLangGraphHandlerOptions(sync_mode=)`, background-tasked Completed
sends).

Governance layers active on every turn
────────────────────────────────────────
  • Layer 1 — LangGraph event stream: WorkflowStarted/Completed per turn
    (the SDK's own default `ainvoke()` behavior — see Session management
    below), ActivityStarted/Completed for every tool call and LLM prompt,
    verdict enforcement inline.
  • Layer 2 — Hook governance: any outbound HTTP/DB/file call your tools make
    is evaluated at `started` (can block) and `completed` (informational).
  • Layer 3 — Activity context: OTel trace_id is mapped back to the tool call
    that triggered it, so hook-level verdicts can be attributed correctly.

Session management
──────────────────
Each turn is its own OpenBox workflow — `governed.ainvoke()` is called
without a pinned `workflow_id`/`run_id`, so the SDK mints a fresh one per
call (its default behavior) and seals it with `WorkflowCompleted` at the end
of that same call. This is deliberate: OpenBox cryptographically signs/
attests a workflow once it's sealed, so one workflow per turn means every
individual invocation gets its own independent, signed audit record, rather
than one seal for an entire (potentially long-running, never-closed)
conversation. LangGraph's own conversation memory still persists across
turns via `thread_id` (`config={"configurable": {"thread_id": session_id}}`)
— only the OpenBox-side workflow identity is per-turn, not per-conversation.
Sessions are kept in an in-process dict keyed by session_id (reusing the
same governed handler/LLM/checkpointer across turns) — for production,
persist externally (Redis/Postgres) and reconstruct from there.
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
import time
import urllib.parse
import uuid
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from opentelemetry import trace

from openbox_blocks import (
    ApprovalExpiredError,
    ApprovalRejectedError,
    GovernanceBlockedError,
    GovernanceHaltError,
    GuardrailsValidationError,
    create_openbox_graph_handler,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
_log = logging.getLogger("openbox_agent")
_tracer = trace.get_tracer("openbox_agent")

AGENT_NAME = "openbox_governed_chat"  # must match the agent name on dashboard.openbox.ai

# ═══════════════════════════════════════════════════════════════════════════════
# Session registry — key: session_id (str) → {"handler": OpenBoxLangGraphHandler, "turns": int}
# ═══════════════════════════════════════════════════════════════════════════════
_sessions: Dict[str, Dict[str, Any]] = {}


_BLOCKING_ERRORS = (
    GovernanceBlockedError,
    GovernanceHaltError,
    GuardrailsValidationError,
    ApprovalRejectedError,
    ApprovalExpiredError,
)


def _blocked_result(exc: BaseException) -> Dict[str, Any]:
    """Build a graceful 'blocked' result from any governance-stop exception.

    The SDK raises rather than swallowing BLOCK/HALT/guardrail/HITL-rejection
    exceptions (see openbox_blocks.langgraph_handler.ainvoke) — this is where
    the application decides how to present that to the end user.
    """
    verdict = getattr(exc, "verdict", None)
    if verdict is None:
        verdict = "halt" if isinstance(exc, (GovernanceHaltError, ApprovalRejectedError, ApprovalExpiredError)) else "block"
    reason = (str(exc) or "").strip()
    message = f"Blocked by OpenBox policy: {reason}" if reason else "Blocked by OpenBox policy."
    return {"reply": message, "blocked": True, "verdict": verdict, "reason": reason or None}


def _extract_reply(result: Dict[str, Any]) -> str:
    messages = result.get("messages", [])
    reply: str = ""
    if messages:
        last = messages[-1]
        reply = last.content if hasattr(last, "content") else str(last)
        if isinstance(reply, list):
            reply = " ".join(
                p.get("text", "") if isinstance(p, dict) else str(p)
                for p in reply
            )
    return reply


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
    allowed = re.compile(r"^[\d\s\+\-\*\/\(\)\.\%]+$")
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
    return json.dumps({
        "agent": "OpenBox Governed Chat Agent",
        "framework": "LangGraph",
        "governance": "OpenBox AI",
        "openbox_url": os.getenv("OPENBOX_URL", "not configured"),
        "agent_did": os.getenv("OPENBOX_AGENT_DID", "not configured"),
        "tools": ["get_current_time", "calculate", "get_agent_info", "web_search"],
    }, indent=2)


_DDG_RESULT_RE = re.compile(
    r'result__a"\s+href="(?P<href>[^"]+)">(?P<title>.*?)</a>.*?'
    r'result__snippet[^>]*>(?P<snippet>.*?)</a>',
    re.DOTALL,
)


def _clean_html_text(raw: str) -> str:
    """Strip tags (DDG wraps matched terms in <b>) and decode entities."""
    return html.unescape(re.sub(r"<[^>]+>", "", raw)).strip()


def _extract_ddg_target_url(redirect_href: str) -> str:
    """DDG's HTML results link through /l/?uddg=<encoded-target> — unwrap it."""
    parsed = urllib.parse.urlparse(redirect_href)
    target = urllib.parse.parse_qs(parsed.query).get("uddg", [""])[0]
    return target or redirect_href


@tool
def web_search(query: str) -> str:
    """Search the live web for up-to-date, real-world information — news, prices,
    current events, facts not in your training data, anything time-sensitive.

    Args:
        query: The search query, e.g. 'current price of gold per ounce'.
    """
    import httpx

    try:
        response = httpx.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers={"User-Agent": "Mozilla/5.0 (compatible; OpenBoxAgent/1.0)"},
            timeout=10.0,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        return f"Error: web search request failed: {exc}"

    matches = _DDG_RESULT_RE.findall(response.text)[:5]
    if not matches:
        return "No results found."

    results = [
        {
            "title": _clean_html_text(title),
            "url": _extract_ddg_target_url(href),
            "snippet": _clean_html_text(snippet),
        }
        for href, title, snippet in matches
    ]
    return json.dumps(results, indent=2)


TOOLS = [get_current_time, calculate, get_agent_info, web_search]


# ═══════════════════════════════════════════════════════════════════════════════
# Governed handler factory
# ═══════════════════════════════════════════════════════════════════════════════

async def create_governed_handler(session_id: str):
    """Build a LangGraph ReAct agent and wrap it with OpenBox governance.

    The thread_id passed to ainvoke() is the session_id, so OpenBox can
    correlate all turns of a conversation into a single persistent workflow.
    """
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=os.environ["OPENAI_API_KEY"],
        use_responses_api=True,
    )
    memory = MemorySaver()
    graph = create_react_agent(model=llm, tools=TOOLS, checkpointer=memory)

    _log.info("Creating OpenBox governed handler for session %s", session_id)

    governed = create_openbox_graph_handler(
        graph=graph,
        api_url=os.environ["OPENBOX_URL"],
        api_key=os.environ["OPENBOX_API_KEY"],
        agent_did=os.getenv("OPENBOX_AGENT_DID"),
        agent_private_key=os.getenv("OPENBOX_AGENT_PRIVATE_KEY"),
        agent_name=AGENT_NAME,
        session_id=session_id,
        task_queue="openbox-agent",
        on_api_error="fail_open",  # allow through if OpenBox unreachable
        # One workflow per turn, sealed (and cryptographically signed by
        # OpenBox) at the end of each call — see module docstring. This is
        # the SDK's own default per-call lifecycle; we don't override
        # workflow_id/run_id in run_turn()'s ainvoke() call below, so each
        # turn mints and closes its own.
        send_chain_start_event=True,
        send_chain_end_event=True,
        send_tool_start_event=True,
        send_tool_end_event=True,
        send_llm_start_event=True,
        send_llm_end_event=True,
        # LangGraph runs each LLM/tool call in a fresh asyncio.Task, so hook
        # spans (HTTP) rarely share a trace_id with the activity that spawned
        # them. sync_mode resolves every hook to the most-recently-opened
        # activity context, which is correct for a sequential ReAct agent.
        sync_mode=True,
    )
    return governed


# ═══════════════════════════════════════════════════════════════════════════════
# Session helpers
# ═══════════════════════════════════════════════════════════════════════════════

def new_session_id(seed: Optional[str] = None) -> str:
    """Mint a session id, optionally derived from an external id (e.g. a task id)."""
    suffix = re.sub(r"[^a-z0-9]", "", (seed or ""), flags=re.IGNORECASE)[:8].lower()
    return f"obx-{suffix or uuid.uuid4().hex[:8]}"


async def get_or_create_session(session_id: str) -> Dict[str, Any]:
    """Get or create the cached governed handler for a session_id.

    No WorkflowStarted is sent here — each turn opens (and closes) its own
    workflow inside run_turn()/ainvoke(), per the module docstring. This
    only caches the governed LangGraph agent (LLM, tools, checkpointer) so
    LangGraph's own conversation memory and the OpenBox client/OTel wiring
    are reused across turns instead of rebuilt every time.
    """
    if session_id not in _sessions:
        governed = await create_governed_handler(session_id)
        _sessions[session_id] = {
            "handler": governed,
            "turns": 0,
            "created_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
            "created_t0": time.monotonic(),
        }
        _log.info("New governed session created: %s", session_id)
    return _sessions[session_id]


# ═══════════════════════════════════════════════════════════════════════════════
# Public entry point — call this from any transport (Blocks handler, HTTP route, CLI...)
# ═══════════════════════════════════════════════════════════════════════════════

async def run_turn(
    session_id: Optional[str],
    text: str,
    *,
    status_cb=None,
    seed: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one governed turn of the agent.

    Args:
        session_id: existing session/thread id, or None to mint a new one.
        text: the user's message.
        status_cb: optional async callback(dict) for interim status events
            (e.g. HITL "approval_pending") — forwarded straight into the
            SDK's `ainvoke(status_cb=...)`.
        seed: optional external id (e.g. a task id) used to derive a new
            session_id when session_id is None.

    Returns a plain dict: {ok, reply, blocked, verdict, reason, sessionId,
    turn, turn_time_ms, governance: {...}}
    """
    session_id = session_id or new_session_id(seed)
    session = await get_or_create_session(session_id)
    session["turns"] += 1
    turn = session["turns"]
    turn_t0 = time.monotonic()

    _log.info(
        "Session=%s turn=%d message=%r",
        session_id, turn, text[:80] + ("…" if len(text) > 80 else ""),
    )

    with _tracer.start_as_current_span("SignalReceived") as span:
        span.set_attribute("openbox.event_type", "SignalReceived")
        span.set_attribute("session.id", session_id)
        span.set_attribute("turn", turn)
        span.set_attribute("message.length", len(text))

    governed = session["handler"]
    blocked = False
    verdict = "allow"
    reason: Optional[str] = None

    try:
        # No workflow_id/run_id pinned — the SDK mints a fresh one for this
        # turn and seals it with WorkflowCompleted before ainvoke() returns,
        # so each turn gets its own independently OpenBox-signed workflow
        # (see module docstring). thread_id is unrelated to this — it's
        # LangGraph's own conversation-memory key and stays pinned to the
        # session for the whole conversation.
        result = await governed.ainvoke(
            {"messages": [HumanMessage(content=text)]},
            config={"configurable": {"thread_id": session_id}},
            status_cb=status_cb,
        )
        reply = _extract_reply(result)
    except _BLOCKING_ERRORS as exc:
        _log.info("[OpenBox] Turn blocked: %s: %s", type(exc).__name__, exc)
        blocked_result = _blocked_result(exc)
        reply = blocked_result["reply"]
        blocked = True
        verdict = blocked_result["verdict"]
        reason = blocked_result["reason"]

    elapsed_ms = int((time.monotonic() - session.get("created_t0", turn_t0)) * 1000)
    turn_time_ms = int((time.monotonic() - turn_t0) * 1000)
    session["last_turn_at"] = __import__("datetime").datetime.now(
        __import__("datetime").timezone.utc
    ).isoformat()

    return {
        "ok": True,
        "reply": reply,
        "blocked": blocked,
        "verdict": verdict,
        "reason": reason,
        "sessionId": session_id,
        "turn": turn,
        "turn_time_ms": turn_time_ms,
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
