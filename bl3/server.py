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
from fastapi.responses import FileResponse, StreamingResponse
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


@app.post("/chat")
async def chat(req: ChatIn) -> StreamingResponse:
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

    # Custom span to mark incoming user signal
    with _tracer.start_as_current_span("SignalReceived") as span:
        span.set_attribute("openbox.event_type", "SignalReceived")
        span.set_attribute("activity", "user_prompt")
        span.set_attribute("session.id", session_id)
        span.set_attribute("turn", turn)
        span.set_attribute("message.length", len(text))
        preview = text if len(text) <= 200 else text[:200] + "…"
        span.set_attribute("message.preview", preview)

    # Server-Sent Events: stream interim governance status (e.g. approval
    # pending) to the UI, then the final reply. This keeps a single open
    # connection while OpenBox is polled for a HITL approval decision.
    queue: "asyncio.Queue[Optional[Dict[str, Any]]]" = asyncio.Queue()

    async def status_cb(evt: Dict[str, Any]) -> None:
        await queue.put({"kind": "status", **evt})

    async def run() -> None:
        try:
            result = await governed.ainvoke(
                {"messages": [HumanMessage(content=text)]},
                config={"configurable": {"thread_id": session_id}},
                status_cb=status_cb,
            )
            reply = _extract_reply(result)
            blocked = bool(result.get("openbox_blocked"))
            verdict = result.get("openbox_verdict")
            reason = result.get("openbox_reason")
            turn_time_ms = int((time.monotonic() - turn_t0) * 1000)
            session["last_turn_at"] = __import__("datetime").datetime.now(
                __import__("datetime").timezone.utc
            ).isoformat()
            await queue.put({
                "kind": "final",
                "ok": True,
                "reply": reply,
                "blocked": blocked,
                "verdict": verdict,
                "reason": reason,
                "sessionId": session_id,
                "turn": turn,
                "turn_time_ms": turn_time_ms,
            })
        except Exception as exc:  # noqa: BLE001
            log.exception("[ui] Session=%s turn=%d error: %s", session_id, turn, exc)
            await queue.put({"kind": "error", "error": str(exc) or "Internal error"})
        finally:
            await queue.put(None)  # sentinel

    async def event_stream():
        task = asyncio.create_task(run())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield f"data: {json.dumps(item)}\n\n"
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
