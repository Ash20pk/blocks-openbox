"""
Local trigger — send a test task directly to the governed agent handler.

Run with:
    python trigger.py

This bypasses the Blocks Network transport and calls handler() directly,
which is useful for verifying that:
  1. The LangGraph agent responds correctly.
  2. OpenBox receives governance spans (check your dashboard).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys

from dotenv import load_dotenv

load_dotenv()

# Quick env check before importing heavy deps
required = ["OPENBOX_API_KEY", "OPENBOX_AGENT_DID", "OPENBOX_AGENT_PRIVATE_KEY", "OPENAI_API_KEY"]
missing = [k for k in required if not os.getenv(k)]
if missing:
    print(f"[trigger] ERROR: missing env vars: {missing}")
    print("  Copy .env.example to .env and fill in your credentials.")
    sys.exit(1)


from handler import _async_handler  # noqa: E402


class _FakePart:
    """Minimal stand-in for blocks_network.types.RequestPart."""
    def __init__(self, text: str):
        self.text = text
        self.extra: dict = {}


class _FakeTask:
    """Minimal stand-in for blocks_network.types.StartTaskMessage."""
    def __init__(self, text: str, session_id: str | None = None):
        payload = {"text": text}
        if session_id:
            payload["sessionId"] = session_id
        self.request_parts = [_FakePart(json.dumps(payload))]
        self.task_id = "local-test-0001"


class _FakeCtx:
    def report_status(self, msg: str) -> None:
        print(f"  [status] {msg}")


async def run_conversation():
    session_id = None
    turns = [
        "Hello! Who are you and what can you do?",
        "What time is it right now?",
        "Calculate (42 * 7) + 13",
        "Tell me about your OpenBox governance configuration.",
    ]

    for i, message in enumerate(turns, 1):
        print(f"\n{'─'*60}")
        print(f"Turn {i}: {message}")
        print('─'*60)

        task = _FakeTask(message, session_id)
        result = await _async_handler(task, _FakeCtx())

        artifacts = result.get("artifacts", [])
        if artifacts:
            payload = json.loads(artifacts[0]["data"])
            session_id = payload.get("sessionId")
            print(f"Agent: {payload['reply']}")
            print(f"Session: {session_id} | Turn: {payload['turn']}")
            gov = payload.get("governance", {})
            print(f"Governed: {gov.get('governed')} | Span sent: {gov.get('span_sent')}")
        else:
            print("No artifact returned:", result)

    print(f"\n{'═'*60}")
    print("✅ Test complete. Check https://dashboard.openbox.ai for governance spans.")
    print(f"   Agent DID: {os.getenv('OPENBOX_AGENT_DID')}")
    print(f"   Session ID: {session_id}")
    print('═'*60)


if __name__ == "__main__":
    asyncio.run(run_conversation())
