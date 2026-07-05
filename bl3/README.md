# OpenBox Governed Chat Agent — Blocks Network

A LangGraph-powered chat agent running on the **Blocks Network** with full
**OpenBox governance** wrapping every session, built on
[`openbox-blocks-sdk`](../openbox-blocks-sdk) — an owned, vendored SDK (see
that package's README for architecture + a gap analysis against the OpenBox
Temporal SDK).

---

## Architecture

```
Blocks Network
    │
    ▼  handler(task, ctx)
┌───────────────────────────────────────────────────────────────────┐
│  handler.py — thin Blocks adapter                                 │
│    │                                                               │
│    ▼  wrapped by create_openbox_blocks_handler()                  │
│  OpenBoxBlocksHandler   ──────────────────────────►  OpenBox Core  │
│  (governs the Blocks task boundary:                  (WorkflowStarted/│
│   pre-screen, hook attribution,                       Completed for │
│   WorkflowStarted/Completed per task)                  the task)   │
│    │                                                               │
│    ▼  parses task → (text, sessionId), calls run_turn()           │
│  openbox_agent.py — governed core                                  │
│    │                                                               │
│    ▼  governed.ainvoke(..., workflow_id=session_id, run_id=session_id) │
│  OpenBoxLangGraphHandler  ────────────────────────►  OpenBox Core  │
│  (governs the conversation:                          (WorkflowStarted/│
│   one persistent workflow per session,                Completed for │
│   ActivityStarted/Completed per turn)                  the session)│
│    │                                                               │
│    ▼                                                               │
│  LangGraph ReAct Agent                                             │
│    ├── gpt-4o-mini (LLM, via OpenAI Responses API)                 │
│    ├── get_current_time  (tool)                                   │
│    ├── calculate         (tool)                                   │
│    └── get_agent_info    (tool)                                   │
│                                                                     │
│  Return JSON artifact → Blocks Network                             │
└───────────────────────────────────────────────────────────────────┘
```

Two independent governance layers are active on every request:
- **Blocks task boundary** (`handler.py` → `OpenBoxBlocksHandler`) — one
  workflow per incoming network request, including requests that fail before
  ever reaching the agent.
- **Conversation** (`openbox_agent.py` → `OpenBoxLangGraphHandler`) — one
  persistent workflow per chat session, spanning every turn.

`openbox_agent.py` has no Blocks Network dependency — it's a plain
`run_turn(session_id, text) -> dict` function. `handler.py` (Blocks),
`server.py` (local FastAPI + web UI), and `trigger.py` (CLI smoke test) are
all thin transport adapters over it.

---

## Setup

### 1. Prerequisites

- Python 3.11+
- Node.js 22+ (for the Blocks CLI)
- A Blocks Network account: https://blocks.ai
- An OpenBox account + agent DID: https://dashboard.openbox.ai
- A real OpenAI API key (`sk-...` from https://platform.openai.com/api-keys —
  **not** an OpenBox key; the two are easy to mix up if credentials are
  copy-pasted from a shared template)

### 2. Install the Blocks CLI

```bash
npm install -g @blocks-network/cli
blocks --version
```

### 3. Create a virtual environment & install dependencies

```bash
cd bl3
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .            # pulls in ../openbox-blocks-sdk via local path
pip install blocks-network --upgrade
```

### 4. Configure credentials

Edit `.env`:

```bash
blocks login --write-env   # writes BLOCKS_API_KEY into .env automatically
```

Fill in `OPENBOX_URL`, `OPENBOX_API_KEY`, `OPENBOX_AGENT_DID`,
`OPENBOX_AGENT_PRIVATE_KEY` from your OpenBox dashboard, and `OPENAI_API_KEY`
from OpenAI directly.

### 5. Test locally (no Blocks transport needed)

```bash
python trigger.py
```

Runs a 4-turn conversation directly through `openbox_agent.run_turn()` and
prints governance confirmation for each turn. Check
https://dashboard.openbox.ai for the spans — you should see one workflow
for the whole conversation (not one per turn).

### 6. Test the local web UI

```bash
python server.py   # http://127.0.0.1:8000
```

Streams interim status (e.g. "waiting for OpenBox approval") over SSE while
a HITL approval is pending, then the final reply.

---

## Registering a new agent on Blocks Network

`blocks register` publishes `identity.agentName` from `agent-card.json` —
**agent names are global across the network**, so if you're starting from a
shared template, that name is very likely already claimed by someone else.
Steps, including the gotchas hit while setting this up:

### 1. Scaffold a fresh project

```bash
cd ..   # parent of bl3
blocks init my_agent_name --mode provider --language python -y
cd my_agent_name
```

`identity.agentName` must be **alphanumeric + underscores only** (no
hyphens) and must not collide with an existing agent on the network —
`blocks init <name>` uses `<name>` verbatim for both the folder and the
agent name, so pick something already unique to you.

### 2. Bring in the governed core

```bash
cp ../bl3/openbox_agent.py .
cp ../bl3/handler.py .
cp ../bl3/agent-card.json .   # richer io schema than the generated stub
cp ../bl3/trigger.py .
cp -r ../bl3/web . && cp ../bl3/server.py .   # optional, for the local UI
```

Then fix `agent-card.json`'s `identity.agentName` / `displayName` /
`provider.organization` to match the name you picked in step 1 — the copied
file still has the old one.

### 3. Credentials, dependencies, install

Copy `.env` values over (`OPENBOX_URL`, `OPENBOX_API_KEY`,
`OPENBOX_AGENT_DID`, `OPENBOX_AGENT_PRIVATE_KEY`, `OPENAI_API_KEY`), run
`blocks login --write-env` to get a fresh `BLOCKS_API_KEY` under your
account, then set up the venv same as steps 2–3 above (this project's
`pyproject.toml` needs `langgraph`, `langchain-openai`,
`openbox-blocks-sdk @ file:///path/to/openbox-blocks-sdk`, `python-dotenv`,
and `blocks-network` — see `bl3/pyproject.toml` for the exact list).

### 4. Validate, register, run

```bash
blocks check      # validates agent-card.json + handler — run from inside the project dir
blocks register --org-name "Your Org Name"   # --org-name avoids an interactive prompt
blocks run
```

`blocks register`/`blocks run` take **no path argument** when run from
inside the project directory — passing the directory name explicitly (e.g.
`blocks register my_agent_name` from the parent dir) can trip up path
resolution; `blocks register .` also works if you need an explicit target.

### 5. Test against the live registered agent

The consumer-side `text_part()` helper defaults to `part_id="text"`, but
this agent's `agent-card.json` declares its input part id as `"message"` —
pass it explicitly or the RPC layer rejects the call with `Unknown partId`:

```python
from blocks_network import TaskClient, text_part
import json, os

client = TaskClient.create(billing_mode="free", api_key=os.environ["BLOCKS_API_KEY"])
session = client.send_message(
    agent_name="my_agent_name",
    request_parts=[text_part(json.dumps({"text": "Hello!"}), part_id="message")],
)
terminal = session.wait_for_terminal(timeout=30)
for ref in session.list_artifacts():
    print(session.download_artifact(ref).data)
```

---

## Deploying to Blocks Playground

```bash
blocks register .   # validates agent-card.json, registers privately + free
blocks run           # live — listens on PubNub, no ports to open
blocks publish        # later: make public or set pricing
```

---

## Session management

Sessions are keyed by `sessionId` — omit it on the first turn to mint one,
pass it back on every subsequent turn to continue the same governed session:

```json
{ "text": "Hello!" }
```
```json
{ "text": "What time is it?", "sessionId": "obx-abc12345" }
```

`sessionId` = LangGraph `thread_id` = OpenBox `workflow_id`, held constant
across the whole conversation. Sessions live in an in-process dict — for
production, persist externally (Redis/Postgres) and reconstruct the governed
handler from the stored thread_id; see `openbox-blocks-sdk`'s README for
why this matters (durable execution is one of the real gaps vs. the OpenBox
Temporal SDK).

---

## OpenBox Dashboard

https://dashboard.openbox.ai — select `openbox_governed_chat` to see live
governance spans, LLM prompt guardrail evaluations, tool call policy
verdicts, and the full audit trail per conversation.

---

## Environment variables reference

| Variable | Description |
|----------|-------------|
| `BLOCKS_API_KEY` | Blocks Network authentication key |
| `OPENBOX_URL` | OpenBox Core URL (`https://core.openbox.ai`) |
| `OPENBOX_API_KEY` | OpenBox API key (`obx_live_...`) |
| `OPENBOX_AGENT_DID` | Agent DID for signing governance requests (`did:aip:...`) |
| `OPENBOX_AGENT_PRIVATE_KEY` | Ed25519 private key seed (base64) |
| `OPENAI_API_KEY` | OpenAI API key for `gpt-4o-mini` (`sk-...` — not an OpenBox key) |
