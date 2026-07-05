"""
Local smoke test for the governed core — no Blocks Network dependency.

Run with:
    python trigger.py

This calls openbox_agent.run_turn() directly, which is useful for verifying:
  1. The LangGraph agent responds correctly.
  2. OpenBox receives governance spans (check your dashboard).
"""

from __future__ import annotations

import asyncio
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


from openbox_agent import run_turn  # noqa: E402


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

        result = await run_turn(session_id, message)
        session_id = result["sessionId"]

        if result.get("blocked"):
            print(f"Blocked: {result.get('reason')}")
        else:
            print(f"Agent: {result['reply']}")
        print(f"Session: {session_id} | Turn: {result['turn']}")
        gov = result.get("governance", {})
        print(f"Governed: {gov.get('governed')} | Span sent: {gov.get('span_sent')}")

    print(f"\n{'═'*60}")
    print("✅ Test complete. Check https://dashboard.openbox.ai for governance spans.")
    print(f"   Agent DID: {os.getenv('OPENBOX_AGENT_DID')}")
    print(f"   Session ID: {session_id}")
    print('═'*60)


if __name__ == "__main__":
    asyncio.run(run_conversation())
