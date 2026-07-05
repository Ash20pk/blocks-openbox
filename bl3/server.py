from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Load environment variables
load_dotenv()

# Governed core — no Blocks Network dependency
from openbox_agent import run_turn  # noqa: E402


log = logging.getLogger("openbox_web")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

BASE_DIR = Path(__file__).parent
WEB_DIR = BASE_DIR / "web"

app = FastAPI(title="OpenBox Governed Chat — Local UI")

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
async def chat(req: ChatIn) -> StreamingResponse:
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Missing 'text' in request body")

    incoming_session_id = (req.sessionId or "").strip() or None

    # Server-Sent Events: stream interim governance status (e.g. approval
    # pending) to the UI, then the final reply. This keeps a single open
    # connection while OpenBox is polled for a HITL approval decision.
    queue: "asyncio.Queue[Optional[Dict[str, Any]]]" = asyncio.Queue()

    async def status_cb(evt: Dict[str, Any]) -> None:
        await queue.put({"kind": "status", **evt})

    async def run() -> None:
        try:
            result = await run_turn(incoming_session_id, text, status_cb=status_cb)
            log.info(
                "[ui] Session=%s turn=%d verdict=%s",
                result.get("sessionId"), result.get("turn"), result.get("verdict"),
            )
            await queue.put({"kind": "final", **result})
        except Exception as exc:  # noqa: BLE001
            log.exception("[ui] error: %s", exc)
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
