# OpenBox Governed Chat Agent — Blocks Network

A LangGraph-powered chat agent running on the **Blocks Network** with full
**OpenBox governance** wrapping every session.

Every LLM call, tool invocation, and conversation turn is:
- Traced and audited through OpenBox Core
- Policy-evaluated (block / allow / redact / HITL)
- Surfaced in the OpenBox dashboard as a complete governance span

---

## Architecture

```
Blocks Network
    │
    ▼  handler(task, ctx)
┌─────────────────────────────────────────────────────┐
│  handler.py                                         │
│                                                     │
│  Parse Blocks request (text + sessionId)            │
│       │                                             │
│       ▼                                             │
│  OpenBox Governed Handler  ──► OpenBox Core         │
│  (create_openbox_graph_handler)    (spans/verdicts) │
│       │                                             │
│       ▼                                             │
│  LangGraph ReAct Agent                              │
│    ├── gpt-4o-mini (LLM)                            │
│    ├── get_current_time  (tool)                     │
│    ├── calculate         (tool)                     │
│    └── get_agent_info    (tool)                     │
│                                                     │
│  Return JSON artifact → Blocks Network              │
└─────────────────────────────────────────────────────┘
```

---

## End-to-end flow (local UI and Blocks Playground)

### Local web UI (terminal)

Flow

```
Browser (web/index.html)
   → FastAPI server (server.py)  POST /chat
   → Session resolver (_get_or_create_session)
   → OpenBox-governed LangGraph handler (.ainvoke)
   → OpenBox Core (policies, guardrails, HITL)
   → OpenAI (ChatOpenAI via Responses API)
   → Back to server → JSON → Browser reply
```

Run locally

```bash
python server.py
# open http://127.0.0.1:8000
```

What you’ll see

- One WorkflowStarted per session and a single SignalReceived on the first user message.
- For each message: one ActivityStarted with exactly two llm_completion spans (started + 200 completed), then ActivityCompleted.
- If a rule returns REQUIRE_APPROVAL, the request waits until you approve in the OpenBox Console, then the reply appears.
- If a rule BLOCKs, the LLM call is skipped and the UI shows a blocked outcome.

API call example (bypasses the UI)

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"text": "Tell me a fun fact about Mars."}'
```

### OpenBox governance layers active on every turn

| Layer | What is intercepted | OpenBox event |
|-------|---------------------|---------------|
| 1 — LangGraph stream | Every chain start/end | `WorkflowStarted` / `WorkflowCompleted` |
| 1 — LangGraph stream | Every LLM prompt | `LLMStarted` / `LLMCompleted` |
| 1 — LangGraph stream | Every tool call | `ActivityStarted` / `ActivityCompleted` |
| 2 — HTTP hook | Any outbound HTTP from tools | `BehaviorRule` (AGE) evaluation |
| 3 — Activity context | Trace → activity_id mapping | Links hook spans to tool calls |

---

## Setup

### 1. Prerequisites

- Python 3.11+
- Node.js 22+ (for Blocks CLI)
- A Blocks Network account: https://blocks.ai
- OpenBox account + agent DID already created (credentials in `.env`)

### 2. Install Blocks CLI

```bash
npm install -g @blocks-network/cli
blocks --version
```

### 3. Create a virtual environment & install deps

```bash
cd openbox-governed-blocks-agent
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -e .
pip install blocks-network --upgrade
```

### 4. Configure credentials

Edit `.env` — fill in your `BLOCKS_API_KEY`:

```bash
blocks login --write-env   # writes BLOCKS_API_KEY into .env automatically
```

The OpenBox credentials are already pre-filled in `.env`.

### 5. Test locally (no Blocks transport needed)

```bash
python trigger.py
```

This runs a 4-turn conversation through the governed handler directly
and prints governance span confirmation. Check your OpenBox dashboard
at https://dashboard.openbox.ai to see the spans arrive.

---

## Deploying to Blocks Playground

### Register the agent

From the repo root, target the `bl3` folder (which contains `agent-card.json`):

```bash
blocks register bl3
```

This validates `bl3/agent-card.json` and registers `openbox_governed_chat`
on the Blocks Network.

### Run the agent (Blocks Playground)

```bash
blocks run bl3
```

The agent is now live on the Blocks Network. Any consumer can send it
tasks via the Blocks protocol. Every session will be governed by OpenBox.

### Publish (make public)

```bash
blocks publish bl3
```

### Playground flow

```
Blocks Client
   → Blocks Network (request → bl3/handler.py)
   → Session resolver (_get_or_create_session)
   → OpenBox-governed LangGraph handler (.ainvoke)
   → OpenBox Core (policies, guardrails, HITL)
   → OpenAI (ChatOpenAI via Responses API)
   → Response artifact → Blocks Client
```

---

## Session management

Sessions are keyed by `sessionId` (the LangGraph `thread_id`).

- **First turn**: omit `sessionId` — the agent mints a new one and returns it
  in the artifact.
- **Follow-up turns**: pass `sessionId` from the previous artifact to continue
  the same governed session.

Example consumer input:

```json
{ "text": "Hello!" }
```

Example artifact returned:

```json
{
  "ok": true,
  "reply": "Hi! I'm an OpenBox governed chat agent...",
  "sessionId": "obx-abc12345",
  "turn": 1,
  "governance": {
    "governed": true,
    "agent_did": "did:aip:3d411613-e132-5093-a037-367d55aedd4d",
    "openbox_url": "https://core.openbox.ai",
    "span_sent": true
  }
}
```

Second turn:

```json
{ "text": "What time is it?", "sessionId": "obx-abc12345" }
```

---

## OpenBox Dashboard

After running the agent, go to https://dashboard.openbox.ai and select
your agent (`openbox_governed_chat`) to see:

- Live governance spans per session
- LLM prompt guardrail evaluations
- Tool call policy verdicts
- Full audit trail per conversation

---

## Environment variables reference

| Variable | Description |
|----------|-------------|
| `BLOCKS_API_KEY` | Blocks Network authentication key |
| `OPENBOX_URL` | OpenBox Core URL (`https://core.openbox.ai`) |
| `OPENBOX_API_KEY` | OpenBox API key (`obx_live_...`) |
| `OPENBOX_AGENT_DID` | Agent DID for signing governance requests |
| `OPENBOX_AGENT_PRIVATE_KEY` | Ed25519 private key seed (base64) |
| `OPENAI_API_KEY` | OpenAI API key for `gpt-4o-mini` |
