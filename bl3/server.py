from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional
import time

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from opentelemetry import trace

# Load environment variables
load_dotenv()

# Reuse governed session logic from the existing handler
from handler import _get_or_create_session, _new_session_id  # noqa: E402


log = logging.getLogger("openbox_web")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

BASE_DIR = Path(__file__).parent
WEB_DIR = BASE_DIR / "web"

app = FastAPI(title="OpenBox Governed Chat — Local UI")
_tracer = trace.get_tracer("openbox_blocks_agent")

# CORS (allow local testing from browser)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static UI assets
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


class ChatIn(BaseModel):
    text: str
    sessionId: Optional[str] = None


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(WEB_DIR / "index.html"))


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {"ok": True}


@app.post("/chat")
async def chat(req: ChatIn) -> Dict[str, Any]:
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Missing 'text' in request body")

    incoming_session_id = (req.sessionId or "").strip() or None

    # Resolve or mint sessionId (thread_id)
    if incoming_session_id:
        session_id = incoming_session_id
    else:
        session_id = _new_session_id(task_id=None)

    # Create or reuse governed handler for this session
    session = await _get_or_create_session(session_id)
    session["turns"] += 1
    turn = session["turns"]
    turn_t0 = time.monotonic()

    log.info("[ui] Session=%s turn=%d message=%r", session_id, turn, text[:80] + ("…" if len(text) > 80 else ""))

    governed = session["handler"]

    # Invoke LangGraph via governed handler
    # Custom span to mark incoming user signal
    with _tracer.start_as_current_span("SignalReceived") as span:
        span.set_attribute("openbox.event_type", "SignalReceived")
        span.set_attribute("activity", "user_prompt")
        span.set_attribute("session.id", session_id)
        span.set_attribute("turn", turn)
        span.set_attribute("message.length", len(text))
        preview = text if len(text) <= 200 else text[:200] + "…"
        span.set_attribute("message.preview", preview)

    result = await governed.ainvoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": session_id}},
    )

    # Extract reply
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

    # Governance timing metadata
    elapsed_ms = int((time.monotonic() - session.get("created_t0", turn_t0)) * 1000)
    session["last_turn_at"] = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
    turn_time_ms = int((time.monotonic() - turn_t0) * 1000)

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

    return payload


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
