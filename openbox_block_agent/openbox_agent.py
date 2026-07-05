"""
OpenBox Governed LangChain Agent — transport-agnostic core.

Built directly on `openbox_blocks` — an owned, vendored copy of the official
OpenBox LangGraph SDK (github.com/OpenBox-AI/openbox-langgraph-sdk-python),
now governed via `OpenBoxAgentMiddleware` (openbox_blocks/agent_middleware.py)
instead of the older `create_openbox_graph_handler`/`astream_events()` path.

Why the switch: `astream_events()` observes graph events from a SEPARATE
consumer task than the one that actually executes each tool/LLM call, so
attributing a tool's own outbound HTTP request back to the right activity
relied on a best-effort fallback (`sync_mode`) — proven, via real OpenBox
Core data, to occasionally misattribute a fast tool call's hook span, and to
cross-attribute between concurrent sessions. `OpenBoxAgentMiddleware` uses
LangChain's `AgentMiddleware.awrap_tool_call`/`awrap_model_call`, which call
the tool/model handler INLINE in the same coroutine (exactly the guarantee
Temporal's `ActivityGovernanceInterceptor` gets from
`with tracer.start_as_current_span(): await self.next.execute_activity(...)`)
— hook attribution resolves via a real OTel trace_id match every time, no
fallback needed. Requires `langchain.agents.create_agent` — the older
`langgraph.prebuilt.create_react_agent` has no middleware hook.

Governance layers active on every turn
────────────────────────────────────────
  • Workflow lifecycle: WorkflowStarted/Completed per turn (before_agent/
    after_agent), SignalReceived for the raw user prompt.
  • Activity lifecycle: ActivityStarted/Completed for every tool call and
    LLM call (awrap_tool_call/awrap_model_call), verdict enforcement inline
    (BLOCK/HALT raise, REQUIRE_APPROVAL polls, guardrails redact input/output).
  • Hook governance: any outbound HTTP/DB/file call your tools make is
    evaluated at `started` (can block) and `completed` (informational),
    correctly attributed via a real OTel span wrapping the tool/LLM call.

Session management
──────────────────
Each turn is its own OpenBox workflow, sealed with WorkflowCompleted before
`ainvoke()` returns — one workflow per turn means every individual
invocation gets its own independent, cryptographically signed audit record,
rather than one seal for an entire (potentially long-running, never-closed)
conversation. `per_turn_config(session_id)` mints a fresh per-turn identity
while `thread_id` stays pinned to the conversation for LangGraph's own
memory — only the OpenBox-side workflow identity is per-turn.

ONE agent/middleware instance is built at import time and reused for every
session — `OpenBoxAgentMiddleware` derives per-invocation identity from
`configurable` (see `per_turn_config`), not from being constructed per
session, so there's no need to rebuild the LLM/graph/checkpointer per
conversation the way the old `astream_events()`-based handler required.
`_sessions` now just tracks lightweight per-session metadata (turn count,
timestamps) for the API response shape — for production, persist externally
(Redis/Postgres) and reconstruct from there.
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

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver

from opentelemetry import trace

from openbox_blocks import (
    ApprovalExpiredError,
    ApprovalRejectedError,
    GovernanceBlockedError,
    GovernanceHaltError,
    GuardrailsValidationError,
)
from openbox_blocks.agent_middleware import create_openbox_agent_middleware, per_turn_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
_log = logging.getLogger("openbox_agent")
_tracer = trace.get_tracer("openbox_agent")

AGENT_NAME = "openbox_governed_chat"  # must match the agent name on dashboard.openbox.ai

# ═══════════════════════════════════════════════════════════════════════════════
# Session registry — key: session_id (str) → lightweight per-conversation metadata
# (turn count, timestamps). The governed agent itself is a SINGLE shared instance
# below, not stored per session — see module docstring.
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
    exceptions — this is where the application decides how to present that
    to the end user.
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
        "framework": "LangChain (create_agent + AgentMiddleware)",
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
# Governed agent — built ONCE at import time, shared across every session
# ═══════════════════════════════════════════════════════════════════════════════

_openbox_middleware = create_openbox_agent_middleware(
    api_url=os.environ["OPENBOX_URL"],
    api_key=os.environ["OPENBOX_API_KEY"],
    agent_did=os.getenv("OPENBOX_AGENT_DID"),
    agent_private_key=os.getenv("OPENBOX_AGENT_PRIVATE_KEY"),
    agent_name=AGENT_NAME,
    task_queue="openbox-agent",
    on_api_error="fail_open",  # allow through if OpenBox unreachable
)

_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key=os.environ["OPENAI_API_KEY"],
    use_responses_api=True,
)
_memory = MemorySaver()
_agent = create_agent(model=_llm, tools=TOOLS, middleware=[_openbox_middleware], checkpointer=_memory)


# ═══════════════════════════════════════════════════════════════════════════════
# Session helpers
# ═══════════════════════════════════════════════════════════════════════════════

def new_session_id(seed: Optional[str] = None) -> str:
    """Mint a session id, optionally derived from an external id (e.g. a task id)."""
    suffix = re.sub(r"[^a-z0-9]", "", (seed or ""), flags=re.IGNORECASE)[:8].lower()
    return f"obx-{suffix or uuid.uuid4().hex[:8]}"


def get_or_create_session(session_id: str) -> Dict[str, Any]:
    """Get or create lightweight metadata for a session_id (turn count, timestamps).

    The governed agent itself is the single shared `_agent` instance above —
    no per-session handler construction needed under the middleware model.
    """
    if session_id not in _sessions:
        _sessions[session_id] = {
            "turns": 0,
            "created_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
            "created_t0": time.monotonic(),
        }
        _log.info("New session: %s", session_id)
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
            (e.g. HITL "approval_pending") — forwarded into `per_turn_config`.
        seed: optional external id (e.g. a task id) used to derive a new
            session_id when session_id is None.

    Returns a plain dict: {ok, reply, blocked, verdict, reason, sessionId,
    turn, turn_time_ms, governance: {...}}
    """
    session_id = session_id or new_session_id(seed)
    session = get_or_create_session(session_id)
    session["turns"] += 1
    turn = session["turns"]
    turn_t0 = time.monotonic()

    _log.info(
        "Session=%s turn=%d message=%r",
        session_id, turn, text[:80] + ("…" if len(text) > 80 else ""),
    )

    blocked = False
    verdict = "allow"
    reason: Optional[str] = None

    try:
        # No workflow_id/run_id pinned manually — per_turn_config() mints a
        # fresh openbox_run_seed, so OpenBoxAgentMiddleware derives a new
        # workflow_id for this turn and seals it with WorkflowCompleted
        # before ainvoke() returns (see module docstring). thread_id stays
        # pinned to the session — it's LangGraph's own conversation-memory key.
        result = await _agent.ainvoke(
            {"messages": [HumanMessage(content=text)]},
            config=per_turn_config(session_id, status_cb=status_cb),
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
