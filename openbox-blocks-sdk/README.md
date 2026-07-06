# openbox-blocks-sdk

Add [OpenBox](https://openbox.ai) governance — policy enforcement, audit
trails, and cryptographically signed execution records — to an agent running
on [Blocks Network](https://blocks.ai).

```bash
pip install openbox-blocks-sdk
```

Blocks Network itself is framework-agnostic — its own site lists LangChain,
CrewAI, LlamaIndex, Microsoft Agent Framework, OpenAI, and Anthropic as
supported ways to build an agent. This package is meant to be the matching
**umbrella governance layer**: one Blocks-task-boundary integration that
works regardless of what's inside your handler, plus one first-class
in-framework integration per agent framework, all built on the same
framework-agnostic governance core (see [Architecture](#architecture)).

## Supported frameworks

| Framework | Status | Integration |
|---|---|---|
| **Blocks task boundary** (any framework) | ✅ Supported | `create_openbox_blocks_handler` — governs the handler itself, regardless of what's inside |
| **LangChain** (`langchain.agents.create_agent`) | ✅ Supported | `create_openbox_agent_middleware` — `AgentMiddleware`-based, see [Step 5](#step-5-govern-a-langchain-agent-inside-the-handler) |
| **LangGraph** (`langgraph.prebuilt.create_react_agent`) | ⚠️ Legacy | `create_openbox_graph_handler` — event-stream based; superseded by the LangChain integration above, see [Legacy](#legacy-astream_events-based-langgraph-integration) |
| CrewAI | 🗺️ Planned | Needs a `crewai_middleware.py` — CrewAI exposes step/task callbacks; find the one that wraps execution directly (see [design principle](#design-principle-for-new-framework-integrations)) |
| LlamaIndex | 🗺️ Planned | Needs a `llamaindex_middleware.py` — likely hooks into its `CallbackManager` or agent step handlers |
| Microsoft Agent Framework | 🗺️ Planned | Needs a `.NET`/cross-runtime story in addition to a Python integration module — not yet scoped |
| OpenAI Agents SDK | 🗺️ Planned | Needs an `openai_agents_middleware.py` — the SDK's own hooks/guardrails system is the likely integration point |
| Anthropic (Claude Agent SDK / raw tool-use loop) | 🗺️ Planned | No official "agent framework" to hook into yet — likely a thin wrapper around the tool-use loop itself |

Contributions adding a new framework integration are welcome — see
[Adding a new framework](#adding-a-new-framework) for what's required to do
it correctly the first time.

## Requirements

- Python ≥ 3.11
- The [Blocks CLI](https://blocks.ai) (`blocks`) — used to scaffold, run, and
  register the agent
- An OpenBox Core account — a base URL and API key (`obx_live_*` / `obx_test_*`)
  from your OpenBox dashboard

## Step 1: Create the agent

```bash
blocks init my_agent --language python
cd my_agent
```

This scaffolds a standard Blocks provider project:

```
my_agent/
  agent-card.json   # identity, input/output schema, runtime config
  handler.py        # handler(task, ctx) -> dict — the Blocks entry point
  trigger.py         # local smoke test — sends one task via TaskClient
  pyproject.toml
```

The generated `handler.py` looks like this — a plain, ungoverned handler:

```python
from blocks_network import StartTaskMessage, TaskContext
from typing import Optional

def handler(task: StartTaskMessage, ctx: Optional[TaskContext] = None) -> dict:
    text = ""
    for part in task.request_parts:
        if part.text is not None:
            text = str(part.text)
            break
    # Replace this with your agent logic
    return {"artifacts": [{"data": text, "mimeType": "text/plain"}]}
```

Get this running end-to-end before adding governance:

```bash
blocks login --write-env   # first time only — writes BLOCKS_API_KEY to .env
blocks register            # registers the agent privately and free
blocks run                 # starts the agent locally, in another terminal:
python trigger.py          # sends one test task and prints the result
```

## Step 2: Install the SDK

```bash
pip install openbox-blocks-sdk
```

Or add it to `pyproject.toml`'s `dependencies` alongside `blocks-network`.

## Step 3: Set your OpenBox credentials

```bash
# .env
OPENBOX_URL=https://core.openbox.ai
OPENBOX_API_KEY=obx_live_...
OPENBOX_AGENT_DID=did:openbox:...          # optional — enables request signing
OPENBOX_AGENT_PRIVATE_KEY=...              # optional — Ed25519 private key seed
```

`agent_did`/`agent_private_key` are read from `OPENBOX_AGENT_DID`/
`OPENBOX_AGENT_PRIVATE_KEY` automatically if not passed explicitly — every
other value is passed explicitly by your code, `.env` is just where the
examples below source them from.

## Step 4: Govern the Blocks task boundary

Wrap your handler with `create_openbox_blocks_handler` — this treats one
incoming Blocks task as one governed unit of work: the raw request is
pre-screened before your code runs at all, and every task gets a
`WorkflowStarted`/`WorkflowCompleted` pair recorded to OpenBox. This layer
works no matter what agent framework (or none) is inside your handler.

```python
# handler.py
from __future__ import annotations
import os
from typing import Any, Dict, Optional

from blocks_network import StartTaskMessage, TaskContext
from openbox_blocks import create_openbox_blocks_handler
from dotenv import load_dotenv

load_dotenv()


async def _async_handler(task: StartTaskMessage, ctx: Optional[TaskContext]) -> Dict[str, Any]:
    text = ""
    for part in task.request_parts:
        if part.text is not None:
            text = str(part.text)
            break
    if not text:
        raise ValueError('Missing required field "text" in input')

    if ctx is not None:
        ctx.report_status("Processing...")

    # Replace this with your agent logic
    return {"artifacts": [{"data": text, "mimeType": "text/plain"}]}


# Wrapped once at import time — fails fast at startup if OpenBox Core is
# unreachable or credentials are invalid, rather than on the first request.
_governed = create_openbox_blocks_handler(
    _async_handler,
    api_url=os.environ["OPENBOX_URL"],
    api_key=os.environ["OPENBOX_API_KEY"],
    agent_did=os.getenv("OPENBOX_AGENT_DID"),
    agent_private_key=os.getenv("OPENBOX_AGENT_PRIVATE_KEY"),
    agent_name="my_agent",  # should match agent-card.json's identity.agentName
)


def handler(task: StartTaskMessage, ctx: Optional[TaskContext] = None) -> Dict[str, Any]:
    """Blocks Network calls this directly — unchanged signature."""
    return _governed.handle(task, ctx)
```

`handler(task, ctx)`'s signature to Blocks Network doesn't change — Blocks
still calls a synchronous `handler(task, ctx)`, same as the scaffolded
default. `create_openbox_blocks_handler` just wraps the async implementation
you give it.

A `BLOCK`/`HALT` verdict on the pre-screen raises before `_async_handler`
ever runs; a `REQUIRE_APPROVAL` verdict polls OpenBox until a human decides.
See [Error handling](#error-handling) for how these surface.

## Step 5: Govern a LangChain agent inside the handler

If your handler calls an LLM — most do — add a second governance layer with
`create_openbox_agent_middleware`. It governs the agent's internals (every
LLM call and tool invocation) via LangChain's own `AgentMiddleware` hooks,
while `create_openbox_blocks_handler` from Step 4 keeps governing the Blocks
task boundary around it. These track two different things — one row per
network request (including requests that fail before ever reaching the
agent) vs. one row per conversation turn.

This requires `langchain.agents.create_agent` (LangChain ≥ 1.0), not the
older `langgraph.prebuilt.create_react_agent` — only `create_agent` exposes
the middleware hooks this integration is built on. See
[why this matters](#design-principle-for-new-framework-integrations) if
you're curious why.

```python
# agent.py — the LangChain agent, kept separate from the Blocks transport
import os
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from openbox_blocks.agent_middleware import create_openbox_agent_middleware

# Build ONE middleware + agent instance and reuse it for every session —
# per-invocation identity is derived from config, not from re-constructing
# per session. See per_turn_config() below.
_middleware = create_openbox_agent_middleware(
    api_url=os.environ["OPENBOX_URL"],
    api_key=os.environ["OPENBOX_API_KEY"],
    agent_did=os.getenv("OPENBOX_AGENT_DID"),
    agent_private_key=os.getenv("OPENBOX_AGENT_PRIVATE_KEY"),
    agent_name="my_agent",
)
_llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.environ["OPENAI_API_KEY"])
agent = create_agent(model=_llm, tools=[...], middleware=[_middleware], checkpointer=MemorySaver())
```

```python
# handler.py — call it from inside _async_handler
from langchain_core.messages import HumanMessage
from openbox_blocks.agent_middleware import per_turn_config
from agent import agent

async def _async_handler(task, ctx=None) -> dict:
    text, session_id = _parse_input(task.request_parts)  # your own parsing
    session_id = session_id or task.task_id

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content=text)]},
        config=per_turn_config(session_id),
    )
    reply = result["messages"][-1].content
    return {"artifacts": [{"data": reply, "mimeType": "text/plain"}]}
```

`per_turn_config(session_id)` mints a fresh OpenBox `workflow_id` for this
call — one workflow per conversation turn, sealed with `WorkflowCompleted`
before `ainvoke()` returns — while `thread_id` stays pinned to `session_id`
for LangGraph's own conversation memory (via the checkpointer). Only the
OpenBox-side workflow identity is scoped per-turn. See
[Session models](#session-models-per-turn-vs-persistent) if you want one
workflow per conversation instead.

For the full pattern this section summarizes — tool definitions,
blocked-verdict handling, streaming HITL status back to a caller — see
`bl3/openbox_agent.py` and `bl3/handler.py` in this monorepo, or the
`openbox_block_agent/` reference agent (the same code, registered live on
Blocks Network).

## Step 6: Run and test locally

```bash
blocks run
```

In another terminal, send it a task the same way `trigger.py` does, or with
a `TaskClient` script:

```python
from blocks_network import TaskClient, text_part

client = TaskClient.create(billing_mode="free", api_key=os.environ["BLOCKS_API_KEY"])
session = client.send_message(
    agent_name="my_agent",
    request_parts=[text_part("Hello!", part_id="text")],
)
result = session.wait_for_terminal(timeout=30)
```

Check your OpenBox dashboard — you should see a `WorkflowStarted` /
`WorkflowCompleted` pair for the task, and (if you added Step 5) nested
`ActivityStarted`/`ActivityCompleted` entries for each LLM call and tool
invocation inside it.

## Step 7: Register and publish

```bash
blocks register   # private, free — test with your org first
blocks publish     # later: make it public, or set pricing
```

Nothing about registering or publishing changes because of OpenBox — the
governance wrapping in `handler.py` is invisible to Blocks Network itself,
it only affects what gets reported to OpenBox Core on each task.

## Configuration

| Env var | Required | Used for |
|---|---|---|
| `OPENBOX_URL` | Yes (pass explicitly as `api_url`) | OpenBox Core base URL |
| `OPENBOX_API_KEY` | Yes (pass explicitly as `api_key`) | `obx_live_*` / `obx_test_*` governance API key |
| `OPENBOX_AGENT_DID` | No | Agent DID for Ed25519 request signing — read automatically if `agent_did` isn't passed |
| `OPENBOX_AGENT_PRIVATE_KEY` | No | Raw Ed25519 private key seed — read automatically if `agent_private_key` isn't passed |
| `BLOCKS_API_KEY` | Yes, for Blocks Network itself | Written by `blocks login --write-env`; used by `TaskClient` for local testing scripts |

## Session models: per-turn vs. persistent

- **Per-turn (default)** — `per_turn_config(session_id)` mints a fresh
  `openbox_run_seed` per call, so `OpenBoxAgentMiddleware` derives a new
  `workflow_id` every turn. Each turn is a complete, independently sealed
  workflow (`WorkflowStarted` → ... → `WorkflowCompleted`). LangGraph
  conversation memory still persists across turns via `thread_id` — only the
  OpenBox workflow identity is scoped per-turn.
- **Persistent multi-turn** — call `agent.ainvoke(input, config={"configurable":
  {"thread_id": session_id, "openbox_run_seed": session_id}})` directly
  (reusing the same seed every turn instead of `per_turn_config`'s fresh
  one), and set `send_chain_start_event=False, send_chain_end_event=False`
  in `create_openbox_agent_middleware(...)` so the middleware doesn't seal
  the workflow after every turn. Your code then owns
  `WorkflowStarted`/`WorkflowCompleted` at the actual session boundary.
  Trade-off: **Core seals a workflow_id after its first
  `WorkflowCompleted`** — reusing it afterward returns `HALT` — so this mode
  only works if you're disciplined about not closing early.

Once a workflow is sealed, it's cryptographically signed by Core — if your
priority is an independent, tamper-evident audit record *per turn* rather
than *per conversation*, use the default.

## Options reference

The most commonly used options across `create_openbox_agent_middleware`
(LangChain) and `create_openbox_blocks_handler` (Blocks task boundary):

- **`tool_type_map: dict[str, str]`** — classify tools for the execution
  tree (`"http"`, `"database"`, `"builtin"`, `"a2a"`, `"custom"`), e.g.
  `tool_type_map={"search_web": "http", "query_db": "database"}`.
- **`skip_tool_types: set[str]`** — bypass governance entirely for specific
  tool names (no events sent, no HITL, no verdict enforcement).
- **`hitl_poll_interval_ms`** — how often to re-poll OpenBox Core while a
  `REQUIRE_APPROVAL` verdict is pending.
- **`sqlalchemy_engine`** — pass when your `Engine` is created before the
  handler (e.g. `SQLDatabase.from_uri()`), so DB governance can instrument it.
- **`per_turn_config(thread_id, status_cb=...)`** — the `status_cb`
  parameter is an async callback invoked when HITL polling starts, useful
  for forwarding "waiting for approval" to a streaming caller (e.g. via
  `ctx.report_status(...)` in a Blocks handler).

## Error handling

Verdicts that stop execution raise — from `agent.ainvoke()` (LangChain) and
from the pre-screen or hook governance in `create_openbox_blocks_handler`
(Blocks task boundary):

```python
from openbox_blocks import GovernanceBlockedError, GovernanceHaltError

try:
    result = await agent.ainvoke(...)
except GovernanceHaltError as e:
    # HALT verdict — hard stop, treat as non-retryable
    ...
except GovernanceBlockedError as e:
    # BLOCK / REQUIRE_APPROVAL (rejected or timed out) / guardrails rejection
    print(e.verdict, str(e), e.identifier)
```

A `Blocks handler` that lets one of these propagate out of `handler(task,
ctx)` surfaces as a failed task to the Blocks caller — catch it in your
`_async_handler` if you'd rather return a graceful "blocked" result instead
(see `_blocked_result()` in `bl3/openbox_agent.py` for the pattern).

`CONSTRAIN` verdicts are currently log-only (`warnings.warn()`) — no runtime
constraint enforcement yet, matching the OpenBox Temporal SDK's current
behavior.

## Architecture

The umbrella model: a **framework-agnostic governance core**, plus one thin
**integration module per framework/boundary** that plugs a specific
framework's execution model into that same core.

```
Framework-agnostic core:
  client.py              GovernanceClient — sends events, dedups, signs requests
  config.py               GovernanceConfig, initialize(), global config
  types.py                Verdict enum, LangChainGovernanceEvent wire format
  identity.py              Ed25519 agent-identity signing
  verdict_handler.py       enforce_verdict() — BLOCK/HALT/REQUIRE_APPROVAL/CONSTRAIN
  hitl.py                  poll_until_decision() — HITL approval polling
  otel_setup.py            ensure_opentelemetry_for_governance() — ONE-time, per-process
  span_processor.py        WorkflowSpanProcessor — activity-context ↔ trace_id
  {http,db,file}_governance_hooks.py   hook-level HTTP/DB/file governance

Framework integrations (each is a thin adapter onto the core above):
  agent_middleware.py      LangChain — create_openbox_agent_middleware()
  blocks_handler.py        Blocks Network task boundary — create_openbox_blocks_handler()
  langgraph_handler.py     LangGraph legacy path — create_openbox_graph_handler() (see below)
```

None of the core modules know anything about LangChain, Blocks Network, or
any other framework — they only deal in `workflow_id`/`activity_id`,
`Verdict`, and OTel spans. Adding CrewAI, LlamaIndex, or any other framework
means writing one new integration module that calls into this same core —
not rebuilding governance from scratch. See
[Adding a new framework](#adding-a-new-framework).

This package is built by **vendoring** the official
[`openbox-langgraph-sdk-python`](https://github.com/OpenBox-AI/openbox-langgraph-sdk-python)
directly for the framework-agnostic core — not depending on it as an opaque
pip package — plus `blocks_handler.py` and `agent_middleware.py`, which have
no upstream equivalent. Owning the source means the application layer never
needs to monkey-patch or reach into private attributes to get behavior the
public API doesn't (yet) expose.

### Design principle for new framework integrations

**Wrap the actual execution inline — never observe an event/callback stream
after the fact.** This is the single most important lesson from building
`agent_middleware.py`, learned by directly comparing three independent
implementations of the same problem:

- The **OpenBox Temporal SDK**'s `ActivityGovernanceInterceptor` does
  `with tracer.start_as_current_span(): result = await self.next.execute_activity(input)`
  — the entire activity body runs inside that span, in the same call stack
  that registered its trace_id.
- The reference **n8n/TypeScript** LangChain integration does the Node
  equivalent: `AsyncLocalStorage.run(activityId, handler)`.
- This package's **`agent_middleware.py`** does the same thing via
  `AgentMiddleware.awrap_tool_call(request, handler)` /
  `awrap_model_call(request, handler)`, which call `handler(...)` inline.

All three share the same shape: register the activity's identity, then call
the real work *as a direct, synchronous-in-the-same-coroutine child call* —
so any HTTP/DB call the real work makes underneath is a genuine child span
sharing that exact trace_id, and hook-level governance resolves via a plain
trace_id lookup. No heuristic needed, no "most recently registered activity"
guess, nothing that can misattribute under concurrency.

The legacy `langgraph_handler.py` module (below) instead **consumes
`graph.astream_events()`** — a separate async generator LangChain's own
internal tracer populates as the graph runs in its own task. Registering
activity context from a callback reacting to that stream has no effect on
the task that actually executes the tool/LLM call, which is exactly why that
module needed `sync_mode`'s "most recently registered activity" fallback —
and why that fallback was provably able to misattribute a hook span, even
across two different concurrent sessions. **Any new framework integration
should confirm up front that its chosen hook point is a real interception
(the framework calls you, you call the real work) and not a passive
event/telemetry stream (the framework calls the real work, then separately
tells you about it).** If a framework only offers the latter, expect the
same class of bug and budget time to work around it, the way `sync_mode`
does today for the legacy path.

### Adding a new framework

1. Find the framework's real interception point — a hook that receives
   `(request, handler)` or equivalent and is expected to call `handler`
   itself (see the design principle above). Frameworks with a plugin/
   middleware system built for retries, caching, or moderation almost
   always have one; CrewAI and LlamaIndex both have some form of step/task
   callback — the question is whether it wraps the underlying LLM/tool call
   directly or just observes it.
2. Write `<framework>_middleware.py`: on "start", send the framework's
   equivalent of `ActivityStarted` (via `GovernanceClient.evaluate_event`),
   enforce the verdict (`verdict_handler.enforce_verdict`, polling via
   `hitl.poll_until_decision` on `REQUIRE_APPROVAL`), then wrap the actual
   call in `with tracer.start_as_current_span(...): span_processor
   .register_trace(...); span_processor.set_activity_context(...); await
   handler(...)` (see `agent_middleware.py`'s `_run_with_activity_context`
   for the reference implementation) — then send `ActivityCompleted` and
   enforce again.
3. Reuse `ensure_opentelemetry_for_governance()` for OTel/hook setup — call
   it, don't duplicate it; it's idempotent per process, which matters the
   moment two governance layers (e.g. this new integration and
   `blocks_handler.py`) initialize in the same process.
4. Write regression tests that assert `started=1, completed=1` on the same
   `span_id` for a tool that makes a real HTTP call, and a concurrency test
   (two "invocations" sharing one middleware instance, via `asyncio.gather`)
   that asserts zero cross-invocation attribution — see
   `tests/test_agent_middleware.py` for both patterns.
5. Verify against real OpenBox Core data (not just local traces) — send a
   real turn, then query `GET /agent/{id}/sessions/{id}/logs` and confirm
   every activity has exactly one `started` and one `completed` hook span
   with the same `span_id`.

### Legacy: `astream_events()`-based LangGraph integration

`create_openbox_graph_handler`/`OpenBoxLangGraphHandler` (in
`langgraph_handler.py`) still work and are still tested, for projects using
`langgraph.prebuilt.create_react_agent` directly rather than
`langchain.agents.create_agent`. New projects should prefer
`create_openbox_agent_middleware` (Step 5 above) — it's structurally more
reliable (see the design principle above) and doesn't need `sync_mode`.

<details>
<summary>What's vendored vs. what's new</summary>

| Module | Status |
|---|---|
| `types.py`, `errors.py`, `identity.py`, `client.py`, `config.py`, `verdict_handler.py`, `hitl.py`, `otel_setup.py`, `span_processor.py`, `tracing.py`, `hook_governance.py`, `http_governance_hooks.py`, `db_governance_hooks.py`, `file_governance_hooks.py` | Vendored from upstream, only `openbox_langgraph` → `openbox_blocks` import paths rewritten, plus targeted bug fixes (below) |
| `langgraph_handler.py` | Vendored + additions — `ainvoke(..., workflow_id=, run_id=)` for the persistent session model, `OpenBoxLangGraphHandlerOptions(sync_mode=)` as a public option, `ainvoke(..., status_cb=)` + `.client` property. Legacy — see above. |
| `blocks_handler.py` | New — no upstream equivalent |
| `agent_middleware.py` | New — no upstream equivalent, built on LangChain's official `AgentMiddleware` |

### Fixes on top of the vendored modules

Found and fixed by replaying real sessions against OpenBox Core's own
`/agent/{id}/sessions/{id}/logs` API and asserting the execution tree Core
actually stored was structurally correct (exact `ActivityStarted`/
`ActivityCompleted` pairing, no duplicate or orphan spans):

- Tool and LLM `ActivityCompleted` events now reuse the exact same
  `activity_id` as their `ActivityStarted` counterpart.
- A completed LLM call's activity context is cleared so it can't be mistaken
  for "most recently registered" by a later, unrelated HTTP call under
  `sync_mode` (legacy path only).
- `GovernanceClient` dedup resets per `ainvoke()` call instead of inferring a
  reset from `(workflow_id, run_id)` changing — a persistent session pins
  those, which was silently dropping every turn after the first.
- The async HTTP client and its send-lock survive being reused across
  multiple `asyncio.run()` calls, since Blocks Network invokes
  `handler(task, ctx)` via a fresh `asyncio.run()` per task while the
  governed session persists across tasks in the same process.
- `hook_governance._build_payload()` refuses to send a payload with no real
  span data, instead of fabricating a contentless duplicate row.
- `http_governance_hooks._get_httpx_http_span()` no longer falls back to
  `trace.get_current_span()` when a request hook didn't store a span for
  that specific `send()` call.
- `http_governance_hooks._decode_method()` decodes OTel's raw wire-bytes
  HTTP method (`b"GET"`) properly instead of `str()`-ing it into the literal
  garbage string `"b'GET'"`.
- `otel_setup.ensure_opentelemetry_for_governance()` makes OTel/span-processor
  setup a true per-process singleton — the old per-handler-construction setup
  replaced the global span processor (and re-registered instrumentation) on
  every new chat session in a long-running process, corrupting any session
  still in flight.
- `span_processor.py`'s `sync_mode` fallback is scoped via a `contextvars.ContextVar`
  instead of a shared attribute, so it can't cross-attribute between two
  concurrently-running sessions sharing one span processor (legacy path only
  — `agent_middleware.py` doesn't need this fallback at all, see the design
  principle above).

Every fix above has a corresponding regression test in `tests/` and was
verified against live OpenBox Core data, not just local traces.

</details>

<details>
<summary>Gap analysis: this SDK vs. OpenBox Temporal SDK</summary>

Both wrap the same OpenBox Core wire protocol and share an almost identical
framework-agnostic core (`Verdict` enum — same 5 tiers, same priority
ordering; same Ed25519 request-signing scheme and header names; same
two-stage started/completed hook evaluation for HTTP/DB/file). The
differences are about what each host framework can actually guarantee:

| Dimension | Temporal SDK | This SDK (LangChain, via `agent_middleware.py`) |
|---|---|---|
| **Durable execution** | Workflow state is persisted in Temporal's event history — a worker crash mid-execution resumes by replay | Session state lives in whatever LangGraph checkpointer you configure (in-memory by default) — a process crash loses in-flight state unless you wire up external persistence |
| **HITL durability** | `REQUIRE_APPROVAL` → retryable `ApplicationError`; Temporal's server-side retry/backoff re-polls, durable across worker restarts | `poll_until_decision()` is a plain in-process `asyncio.sleep` loop — a process restart loses the pending wait entirely |
| **HALT enforcement** | `client.terminate()` — a real, infrastructure-level hard stop | `GovernanceHaltError` is an ordinary Python exception; enforcement is only as strong as what the caller does with it |
| **Workflow granularity** | One workflow execution = one full run | Default is one `workflow_id` per turn, independently sealed; persistent-session config opts into Temporal's per-session model instead |
| **Activity attribution mechanism** | `with tracer.start_as_current_span(): await self.next.execute_activity(input)` — structural guarantee | `agent_middleware.py` now uses the identical pattern (see design principle above) — no longer a gap |
| **CONSTRAIN verdict** | Log-only, no runtime enforcement yet | Same — shared product gap, not a framework delta |
| **Tool/activity type classification** | Only in the older `create_openbox_worker()` factory | First-class `tool_type_map` option, always available |
| **Streaming** | N/A — activities are request/response | LangGraph's own `astream`/`astream_events` still work; the legacy `astream_governed()` also yields governed updates inline |

If a deployment needs guaranteed crash recovery mid-conversation or durable
HITL waits across restarts, that's a real capability Temporal's durable
execution provides that this stack does not — the fix there is external
state persistence, not a change to this SDK.

</details>

## Reference implementation

`openbox_block_agent/` and `bl3/` in this monorepo are complete reference
agents built on this package — Blocks task-boundary governance, LangChain
agent governance via `agent_middleware.py`, session lifecycle, tool
definitions, and error handling for BLOCK/HALT/guardrail/HITL-rejection,
registered live on Blocks Network.

## Development

Contributing to the SDK itself (not just using it):

```bash
git clone <this repo>
cd openbox-blocks-sdk
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e .
python -m pytest tests/ -q   # 128 tests — upstream's suite + this package's own regressions
```
