"""
Blocks Network entry point — governed at two layers, using openbox_blocks
throughout (no direct blocks_network + OpenBox glue code of our own):

  1. `openbox_blocks.create_openbox_blocks_handler` wraps `_async_handler` at
     the Blocks task boundary: WorkflowStarted/Completed per incoming task,
     a pre-screen verdict on the raw request (can BLOCK/HALT before the agent
     ever runs), and hook-governance attribution for anything this file does
     outside the nested agent.
  2. `openbox_agent.run_turn` wraps the LangGraph agent itself — one
     persistent workflow per chat session (see openbox_agent.py).

These track two different things: layer 1 is the Blocks transport/task
boundary (one row per network request, including requests that fail before
ever reaching the agent); layer 2 is the conversation (one row per session).
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from blocks_network.types import StartTaskMessage, TaskContext

from openbox_agent import AGENT_NAME, run_turn
from openbox_blocks import create_openbox_blocks_handler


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


async def _async_handler(
    task: StartTaskMessage,
    ctx: Optional[TaskContext],
) -> Dict[str, Any]:
    """Async implementation of the governed chat handler."""

    parts = task.request_parts or []
    text, incoming_session_id = _parse_input(parts)

    if text is None:
        raise ValueError(
            'Missing request part with a "text" field. '
            'Send {"text": "<message>"} or {"text": "<msg>", "sessionId": "<id>"}'
        )

    if ctx:
        ctx.report_status("[OpenBox] Invoking governed agent")

    result = await run_turn(incoming_session_id, text, seed=task.task_id)

    if ctx:
        ctx.report_status(
            f"[OpenBox] Turn {result['turn']} complete — governance span sent to OpenBox"
        )

    return {
        "artifacts": [
            {
                "data": json.dumps(result, indent=2),
                "mimeType": "application/json",
            }
        ]
    }


# Governed once at import time (Blocks loads this module once per worker
# instance) — fails fast at startup if OpenBox Core is unreachable or
# credentials are invalid, rather than on the first request.
_governed_blocks = create_openbox_blocks_handler(
    _async_handler,
    api_url=os.environ["OPENBOX_URL"],
    api_key=os.environ["OPENBOX_API_KEY"],
    agent_did=os.getenv("OPENBOX_AGENT_DID"),
    agent_private_key=os.getenv("OPENBOX_AGENT_PRIVATE_KEY"),
    agent_name=AGENT_NAME,
    task_queue="blocks-network",
)


def handler(task: StartTaskMessage, ctx: Optional[TaskContext] = None) -> Dict[str, Any]:
    """
    Blocks Network handler — synchronous entry-point.

    The Blocks runtime calls this for every incoming request task.
    `OpenBoxBlocksHandler.handle` bridges into async and governs the task
    boundary before/after calling `_async_handler`.
    """
    return _governed_blocks.handle(task, ctx)
