# openbox-blocks-sdk

Add [OpenBox](https://openbox.ai) governance — policy enforcement, audit
trails, and cryptographically signed execution records — to an agent running
on [Blocks Network](https://blocks.ai).

```bash
pip install openbox-blocks-sdk
```

This guide walks through the whole path: scaffolding a new Blocks agent,
wiring OpenBox governance into it, running it locally, and registering it on
the network. If you already have a Blocks agent, skip to
[Step 2](#step-2-install-the-sdk).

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
`WorkflowStarted`/`WorkflowCompleted` pair recorded to OpenBox.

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

## Step 5: Govern a LangGraph agent inside the handler

Most Blocks agents that do anything interesting call an LLM — usually via a
[LangGraph](https://github.com/langchain-ai/langgraph) graph. If yours does,
add a second governance layer with `create_openbox_graph_handler`: it governs
the graph's internals (every LLM call and tool invocation), while
`create_openbox_blocks_handler` from Step 4 keeps governing the Blocks task
boundary around it. These track two different things — one row per network
request (including requests that fail before ever reaching the agent) vs.
one row per conversation turn.

```python
# agent.py — the LangGraph agent, kept separate from the Blocks transport
import os
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from openbox_blocks import create_openbox_graph_handler

def build_governed_agent(session_id: str):
    llm = ChatOpenAI(model="gpt-4o-mini", api_key=os.environ["OPENAI_API_KEY"])
    graph = create_react_agent(model=llm, tools=[...], checkpointer=MemorySaver())

    return create_openbox_graph_handler(
        graph=graph,
        api_url=os.environ["OPENBOX_URL"],
        api_key=os.environ["OPENBOX_API_KEY"],
        agent_did=os.getenv("OPENBOX_AGENT_DID"),
        agent_private_key=os.getenv("OPENBOX_AGENT_PRIVATE_KEY"),
        agent_name="my_agent",
        session_id=session_id,
        sync_mode=True,  # recommended for a sequential ReAct-style agent
    )
```

```python
# handler.py — call it from inside _async_handler
from langchain_core.messages import HumanMessage
from agent import build_governed_agent

_agents: dict[str, Any] = {}  # session_id -> governed handler, cache across tasks

async def _async_handler(task, ctx=None) -> dict:
    text, session_id = _parse_input(task.request_parts)  # your own parsing
    session_id = session_id or task.task_id

    if session_id not in _agents:
        _agents[session_id] = build_governed_agent(session_id)

    result = await _agents[session_id].ainvoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": session_id}},
    )
    reply = result["messages"][-1].content
    return {"artifacts": [{"data": reply, "mimeType": "text/plain"}]}
```

`ainvoke()` mints a fresh OpenBox `workflow_id` for every call — one workflow
per conversation turn, sealed with `WorkflowCompleted` before `ainvoke()`
returns. LangGraph's own conversation memory (via the checkpointer, keyed on
`thread_id`) still persists across turns exactly as normal — only the
OpenBox-side workflow identity is scoped per-turn. See
[Session models](#session-models-per-turn-vs-persistent) if you want one
workflow per conversation instead.

For the full pattern this section summarizes — session caching, tool
definitions, blocked-verdict handling, streaming HITL status back to a
caller — see `bl3/openbox_agent.py` and `bl3/handler.py` in this monorepo, or
the `openbox_block_agent/` reference agent (the same code, registered live on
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

- **Per-turn (default)** — `ainvoke()` derives `workflow_id`/`run_id` from
  `thread_id` fresh on every call. Each turn is a complete, independently
  sealed workflow (`WorkflowStarted` → ... → `WorkflowCompleted`). LangGraph
  conversation memory still persists across turns via `thread_id` — only the
  OpenBox workflow identity is scoped per-turn.
- **Persistent multi-turn** — pass explicit `workflow_id=`/`run_id=` (e.g.
  both set to `session_id`) to `ainvoke()`, and set
  `send_chain_start_event=False, send_chain_end_event=False` in
  `OpenBoxLangGraphHandlerOptions` so the handler doesn't seal the workflow
  after every turn. Your code then owns `WorkflowStarted`/`WorkflowCompleted`
  at the actual session boundary (see the `.client` property to send these
  directly). Trade-off: **Core seals a workflow_id after its first
  `WorkflowCompleted`** — reusing it afterward returns `HALT` — so this mode
  only works if you're disciplined about not closing early.

Once a workflow is sealed, it's cryptographically signed by Core — if your
priority is an independent, tamper-evident audit record *per turn* rather
than *per conversation*, use the default.

## Options reference

The most commonly used options beyond the basics, for both
`create_openbox_graph_handler` (LangGraph) and `create_openbox_blocks_handler`
(Blocks task boundary):

- **`sync_mode: bool`** — resolve every hook-level span (HTTP/DB/file) to the
  most-recently-opened activity context instead of matching by OTel
  `trace_id`. LangGraph runs each LLM/tool call in a fresh `asyncio.Task`, so
  a spawned HTTP request's `trace_id` frequently doesn't match the activity
  that spawned it. `sync_mode=True` is correct for a sequential agent (one
  activity in flight at a time). `create_openbox_blocks_handler` defaults
  this to `True` already, since Blocks Network runs one task to completion
  before starting the next.
- **`tool_type_map: dict[str, str]`** — classify tools for the execution
  tree (`"http"`, `"database"`, `"builtin"`, `"a2a"`, `"custom"`), e.g.
  `tool_type_map={"search_web": "http", "query_db": "database"}`.
- **`resolve_subagent_name`** — hook for frameworks with nested sub-graphs
  (e.g. DeepAgents-style `task` tool delegation) to report subagent
  invocations distinctly.
- **`hitl`** — `HITLConfig` for human-in-the-loop polling behavior when a
  verdict is `REQUIRE_APPROVAL`.
- **`sqlalchemy_engine`** — pass when your `Engine` is created before the
  handler (e.g. `SQLDatabase.from_uri()`), so DB governance can instrument it.
- **`status_cb`** (on `ainvoke()`) — async callback invoked when HITL polling
  starts — useful for forwarding "waiting for approval" to a streaming caller
  (e.g. via `ctx.report_status(...)` in a Blocks handler).
- **`.client`** property — the underlying `GovernanceClient`, for callers
  that need to send their own events (e.g. session-boundary
  `WorkflowStarted`/`WorkflowCompleted` under the persistent session model
  above).

## Error handling

Verdicts that stop execution raise — from `ainvoke()`/`astream_governed()`/
`astream_events()` (LangGraph) and from the pre-screen or hook governance in
`create_openbox_blocks_handler` (Blocks task boundary):

```python
from openbox_blocks import GovernanceBlockedError, GovernanceHaltError

try:
    result = await governed.ainvoke(...)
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

Three governance layers, identical in shape to the OpenBox Temporal SDK's
design, plus a fourth this package adds for the Blocks task boundary:

```
Layer 1 — Event Stream        openbox_blocks/langgraph_handler.py
Layer 2 — Hook Governance     openbox_blocks/{http,db,file}_governance_hooks.py
Layer 3 — Activity Context    openbox_blocks/span_processor.py
Blocks Task Boundary          openbox_blocks/blocks_handler.py
```

All four are built on the same shared primitives: `GovernanceClient`
(`client.py`), `GovernanceConfig` (`config.py`), the `Verdict` enum and
`LangChainGovernanceEvent` wire format (`types.py`), Ed25519 agent-identity
signing (`identity.py`), and verdict enforcement (`verdict_handler.py`).

This package is built by **vendoring** the official
[`openbox-langgraph-sdk-python`](https://github.com/OpenBox-AI/openbox-langgraph-sdk-python)
directly — not depending on it as an opaque pip package — plus `blocks_handler.py`,
which has no upstream equivalent. Owning the source means the application
layer never needs to monkey-patch or reach into private attributes to get
behavior the public API doesn't (yet) expose.

<details>
<summary>What's vendored vs. what's new</summary>

| Module | Status |
|---|---|
| `types.py`, `errors.py`, `identity.py`, `client.py`, `config.py`, `verdict_handler.py`, `hitl.py`, `otel_setup.py`, `span_processor.py`, `tracing.py`, `hook_governance.py`, `http_governance_hooks.py`, `db_governance_hooks.py`, `file_governance_hooks.py` | Vendored from upstream, only `openbox_langgraph` → `openbox_blocks` import paths rewritten, plus targeted bug fixes (below) |
| `langgraph_handler.py` | Vendored + additions — `ainvoke(..., workflow_id=, run_id=)` for the persistent session model, `OpenBoxLangGraphHandlerOptions(sync_mode=)` as a public option, `ainvoke(..., status_cb=)` + `.client` property. None change default behavior. |
| `blocks_handler.py` | New — no upstream equivalent |

### Fixes on top of the vendored modules

Found and fixed by replaying real sessions against OpenBox Core's own
`/agent/{id}/sessions/{id}/logs` API and asserting the execution tree Core
actually stored was structurally correct (exact `ActivityStarted`/
`ActivityCompleted` pairing, no duplicate or orphan spans):

- Tool and LLM `ActivityCompleted` events now reuse the exact same
  `activity_id` as their `ActivityStarted` counterpart.
- A completed LLM call's activity context is cleared so it can't be mistaken
  for "most recently registered" by a later, unrelated HTTP call under
  `sync_mode`.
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
  that specific `send()` call — that fallback was grabbing whatever span was
  ambient (e.g. a Blocks task wrapper span) and misattributing a
  `completed`-only orphan hook span to it.
- Slow `Completed`-type governance sends are dispatched as background tasks
  instead of awaited inline, so a slow Core round-trip can't delay
  registering the *next* activity's context past when its real HTTP request
  already fired.

Every fix above has a corresponding regression test in `tests/` and was
verified against live OpenBox Core data, not just local traces.

</details>

<details>
<summary>Gap analysis: this SDK (LangGraph) vs. OpenBox Temporal SDK</summary>

Both wrap the same OpenBox Core wire protocol and share an almost identical
framework-agnostic core (`Verdict` enum — same 5 tiers, same priority
ordering; same Ed25519 request-signing scheme and header names; same
two-stage started/completed hook evaluation for HTTP/DB/file). The
differences are about what each host framework can actually guarantee:

| Dimension | Temporal SDK | This SDK (LangGraph on Blocks Network) |
|---|---|---|
| **Durable execution** | Workflow state is persisted in Temporal's event history — a worker crash mid-execution resumes by replay | Session state lives in whatever LangGraph checkpointer you configure (in-memory by default) — a process crash loses in-flight state unless you wire up external persistence |
| **HITL durability** | `REQUIRE_APPROVAL` → retryable `ApplicationError`; Temporal's server-side retry/backoff re-polls, durable across worker restarts | `poll_until_decision()` is a plain in-process `asyncio.sleep` loop — a process restart loses the pending wait entirely |
| **HALT enforcement** | `client.terminate()` — a real, infrastructure-level hard stop | `GovernanceHaltError` is an ordinary Python exception; enforcement is only as strong as what the caller does with it |
| **Workflow granularity** | One workflow execution = one full run | Default is one `workflow_id` per `ainvoke()` call (one workflow per turn, independently sealed); `workflow_id=`/`run_id=` opts into Temporal's per-session model instead |
| **CONSTRAIN verdict** | Log-only, no runtime enforcement yet | Same — shared product gap, not a framework delta |
| **Tool/activity type classification** | Only in the older `create_openbox_worker()` factory | First-class `tool_type_map` option, always available |
| **Subagent tracking** | No equivalent | `resolve_subagent_name` hook, for DeepAgents-style subgraph delegation |
| **Streaming** | N/A — activities are request/response | `astream_governed()` — yields graph state updates while governing inline |

If a deployment needs guaranteed crash recovery mid-conversation or durable
HITL waits across restarts, that's a real capability Temporal's durable
execution provides that this stack does not — the fix there is external
state persistence, not a change to this SDK.

</details>

## Reference implementation

`openbox_block_agent/` and `bl3/` in this monorepo are complete reference
agents built on this package — Blocks task-boundary governance, LangGraph
agent governance, session lifecycle, tool definitions, and error handling
for BLOCK/HALT/guardrail/HITL-rejection, registered live on Blocks Network.

## Development

Contributing to the SDK itself (not just using it):

```bash
git clone <this repo>
cd openbox-blocks-sdk
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e .
python -m pytest tests/ -q   # 102 tests — upstream's suite + this package's own regressions
```
