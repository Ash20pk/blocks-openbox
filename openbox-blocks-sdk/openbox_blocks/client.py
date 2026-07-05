"""OpenBox LangGraph SDK — Governance HTTP Client."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from datetime import UTC
from typing import Any

import httpx

from openbox_blocks.errors import OpenBoxConfigError, OpenBoxNetworkError
from openbox_blocks.identity import (
    AgentIdentityConfig,
    create_agent_identity_headers,
    parse_optional_agent_identity_config,
)
from openbox_blocks.types import (
    ApprovalResponse,
    GovernanceVerdictResponse,
    LangChainGovernanceEvent,
    Verdict,
    parse_approval_response,
    to_server_event_type,
)

_SDK_VERSION = "0.2.0"


def build_auth_headers(
    api_key: str,
    *,
    method: str | None = None,
    pathname: str | None = None,
    body: bytes | str | None = None,
    agent_identity: AgentIdentityConfig | None = None,
) -> dict[str, str]:
    """Build standard auth headers for governance API calls.

    Single source of truth — used by GovernanceClient and hook_governance.
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": f"OpenBox-LangGraph-SDK/{_SDK_VERSION}",
        "X-OpenBox-SDK-Version": _SDK_VERSION,
    }
    if agent_identity:
        if method is None or pathname is None:
            msg = "method and pathname are required when signing OpenBox requests."
            raise OpenBoxConfigError(msg)
        headers.update(
            create_agent_identity_headers(
                did=agent_identity.did,
                private_key=agent_identity.private_key,
                method=method,
                pathname=pathname,
                body=body,
            )
        )
    return headers


@dataclass
class ApprovalPollParams:
    """Parameters for an HITL approval poll request."""

    workflow_id: str
    run_id: str
    activity_id: str


class GovernanceClient:
    """Async HTTP client for the OpenBox Core governance API.

    Uses persistent httpx.AsyncClient instances (lazy-init) to avoid the
    overhead of creating a new TCP connection per governance call.
    """

    def __init__(
        self,
        *,
        api_url: str,
        api_key: str,
        timeout: float = 30.0,  # seconds
        on_api_error: str = "fail_open",
        agent_did: str | None = None,
        agent_private_key: str | None = None,
    ) -> None:
        self._api_url = api_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout  # already in seconds
        self._on_api_error = on_api_error
        self._client: httpx.AsyncClient | None = None
        self._sync_client: httpx.Client | None = None
        self._agent_identity = parse_optional_agent_identity_config(
            did=agent_did,
            private_key=agent_private_key,
        )
        # Deduplication: prevent sending the same (activity_id, event_type) twice
        # within one ainvoke() call. Caller must call reset_dedup() at the start
        # of each call — see reset_dedup() docstring for why.
        self._dedup_sent: set[tuple[str, str]] = set()
        # Serializes outbound /evaluate calls so events are never literally
        # concurrent on the wire — e.g. _GuardrailsCallbackHandler (fires inline,
        # pre-LLM, for redaction) and the astream_events consumption loop (fires
        # per stream event) both call evaluate_event() independently and can
        # otherwise race. This guarantees at most one request in flight per
        # client, so send order matches the order each caller was ready to send.
        # Lazily (re)created per event loop — see _get_send_lock().
        self._send_lock: asyncio.Lock | None = None
        self._send_lock_loop: object | None = None
        self._client_loop: object | None = None

    def _get_client(self) -> httpx.AsyncClient:
        """Return or create the persistent async HTTP client, bound to the
        current event loop.

        A persistent-session GovernanceClient can outlive a single
        asyncio.run() call — e.g. Blocks Network invokes handler(task, ctx)
        via a fresh asyncio.run() per incoming task, each getting its own
        event loop, while the governed session (and this client) persists
        across tasks in `openbox_agent._sessions`. httpx.AsyncClient binds to
        whichever loop first uses it; reusing it from a different loop raises
        "bound to a different event loop" (observed in production — the
        second-or-later turn of a session run through a fresh asyncio.run()
        failed exactly this way). Recreate whenever the running loop changed.
        """
        current_loop = asyncio.get_running_loop()
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self._timeout)
            self._client_loop = current_loop
        elif self._client_loop is None:
            # An externally-assigned client (e.g. test stub) — adopt the
            # current loop as its marker rather than discarding it.
            self._client_loop = current_loop
        elif self._client_loop is not current_loop:
            self._client = httpx.AsyncClient(timeout=self._timeout)
            self._client_loop = current_loop
        return self._client

    def _get_send_lock(self) -> asyncio.Lock:
        """Return or (re)create `_send_lock`, bound to the current event loop.

        Same cross-asyncio.run() hazard as `_get_client()` — asyncio.Lock also
        binds to the loop of its first use.
        """
        current_loop = asyncio.get_running_loop()
        if self._send_lock is None:
            self._send_lock = asyncio.Lock()
            self._send_lock_loop = current_loop
        elif self._send_lock_loop is not current_loop:
            self._send_lock = asyncio.Lock()
            self._send_lock_loop = current_loop
        return self._send_lock

    def _get_sync_client(self) -> httpx.Client:
        """Return or create the persistent sync HTTP client."""
        if self._sync_client is None or self._sync_client.is_closed:
            self._sync_client = httpx.Client(timeout=self._timeout)
        return self._sync_client

    async def close(self) -> None:
        """Close the underlying HTTP clients."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
        if self._sync_client and not self._sync_client.is_closed:
            self._sync_client.close()
        self._sync_client = None

    # ─────────────────────────────────────────────────────────────
    # Public methods
    # ─────────────────────────────────────────────────────────────

    async def validate_api_key(self) -> None:
        """Validate the API key against the server.

        Raises:
            OpenBoxAuthError: If the key is rejected (401/403).
            OpenBoxNetworkError: If the server is unreachable.
        """
        from openbox_blocks.errors import OpenBoxAuthError

        try:
            client = self._get_client()
            response = await client.get(
                f"{self._api_url}/api/v1/auth/validate",
                headers=self._headers(
                    method="GET",
                    pathname="/api/v1/auth/validate",
                    body=b"",
                ),
            )
            if response.status_code in (401, 403):
                msg = "Invalid API key. Check your API key at dashboard.openbox.ai"
                raise OpenBoxAuthError(msg)
            if not response.is_success:
                msg = f"Cannot reach OpenBox Core at {self._api_url}: HTTP {response.status_code}"
                raise OpenBoxNetworkError(msg)
        except (OpenBoxAuthError, OpenBoxNetworkError):
            raise
        except Exception as e:
            msg = f"Cannot reach OpenBox Core at {self._api_url}: {e}"
            raise OpenBoxNetworkError(msg) from e

    def reset_dedup(self) -> None:
        """Clear dedup state — call once at the start of every `ainvoke()` call.

        Dedup exists to stop the SAME turn's event being sent twice by two
        racing code paths (e.g. `_GuardrailsCallbackHandler` vs. the
        astream_events consumption loop), not to dedupe across turns. It used
        to infer "new call" from `(workflow_id, run_id)` changing, which broke
        for a persistent multi-turn session that pins the same workflow_id/
        run_id across every turn (see `ainvoke(..., workflow_id=, run_id=)`):
        every turn after the first reused the same `f"{run_id}-pre"` /
        `f"{run_id}-sig"` activity ids, so dedup silently dropped the second
        and every later turn's SignalReceived and pre-screen ActivityStarted —
        including the only check that can BLOCK/HALT a prompt before it
        reaches the LLM. Explicit per-call reset fixes this regardless of
        whether workflow_id/run_id are pinned or fresh.
        """
        self._dedup_sent = set()

    def _is_duplicate(
        self, workflow_id: str, run_id: str, activity_id: str, event_type: str
    ) -> bool:
        """Return True if this (activity_id, event_type) was already sent since
        the last `reset_dedup()` call.

        Hook events (evaluate_raw) are never checked here — multiple hooks per
        activity are expected and valid.
        """
        key = (activity_id, event_type)
        if key in self._dedup_sent:
            return True
        self._dedup_sent.add(key)
        return False

    async def evaluate_event(
        self, event: LangChainGovernanceEvent
    ) -> GovernanceVerdictResponse | None:
        """Send a governance event to OpenBox Core and return the verdict.

        Returns `None` on network failure when `on_api_error` is `fail_open`.
        Silently drops duplicate (activity_id, event_type) pairs within the same run.

        Args:
            event: The governance event payload to evaluate.

        Raises:
            OpenBoxNetworkError: On network failure when `on_api_error` is `fail_closed`.
        """
        server_event_type = to_server_event_type(event.event_type)
        if event.activity_id and self._is_duplicate(
            event.workflow_id, event.run_id, event.activity_id, server_event_type
        ):
            if os.environ.get("OPENBOX_DEBUG") == "1":
                print(
                    f"[OpenBox Debug] dedup: dropped duplicate {server_event_type}"
                    f" activity_id={event.activity_id}"
                )
            return None

        payload = event.to_dict()
        payload["event_type"] = server_event_type
        payload["task_queue"] = event.task_queue or "langgraph"
        payload["source"] = "workflow-telemetry"

        if os.environ.get("OPENBOX_DEBUG") == "1":
            import json

            print(
                f"[OpenBox Debug] governance request: {json.dumps(payload, indent=2, default=str)}"
            )

        async with self._get_send_lock():
            try:
                client = self._get_client()
                body = _json_body(payload)
                response = await client.post(
                    f"{self._api_url}/api/v1/governance/evaluate",
                    headers=self._headers(
                        method="POST",
                        pathname="/api/v1/governance/evaluate",
                        body=body,
                    ),
                    content=body,
                )

                if not response.is_success:
                    if self._on_api_error == "fail_closed":
                        msg = f"Governance API error: HTTP {response.status_code}"
                        raise OpenBoxNetworkError(msg)
                    return None

                data = response.json()
                return GovernanceVerdictResponse.from_dict(data)

            except OpenBoxNetworkError:
                raise
            except Exception as e:
                if self._on_api_error == "fail_closed":
                    msg = f"Governance API unreachable: {e}"
                    raise OpenBoxNetworkError(msg) from e
                return None

    def evaluate_event_sync(
        self, event: LangChainGovernanceEvent
    ) -> GovernanceVerdictResponse | None:
        """Sync version of evaluate_event using httpx.Client.

        Used by sync middleware hooks (invoke/stream) to avoid asyncio.run()
        teardown killing the HTTP connection before Core finishes processing.
        """
        server_event_type = to_server_event_type(event.event_type)
        if event.activity_id and self._is_duplicate(
            event.workflow_id, event.run_id, event.activity_id, server_event_type
        ):
            return None

        payload = event.to_dict()
        payload["event_type"] = server_event_type
        payload["task_queue"] = event.task_queue or "langgraph"
        payload["source"] = "workflow-telemetry"

        if os.environ.get("OPENBOX_DEBUG") == "1":
            import json

            print(
                "[OpenBox Debug] sync governance request:"
                f" {json.dumps(payload, indent=2, default=str)}"
            )

        try:
            client = self._get_sync_client()
            body = _json_body(payload)
            response = client.post(
                f"{self._api_url}/api/v1/governance/evaluate",
                headers=self._headers(
                    method="POST",
                    pathname="/api/v1/governance/evaluate",
                    body=body,
                ),
                content=body,
            )

            if not response.is_success:
                if self._on_api_error == "fail_closed":
                    msg = f"Governance API error: HTTP {response.status_code}"
                    raise OpenBoxNetworkError(msg)
                return None

            data = response.json()
            return GovernanceVerdictResponse.from_dict(data)

        except OpenBoxNetworkError:
            raise
        except Exception as e:
            if self._on_api_error == "fail_closed":
                msg = f"Governance API unreachable: {e}"
                raise OpenBoxNetworkError(msg) from e
            return None

    async def poll_approval(self, params: ApprovalPollParams) -> ApprovalResponse | None:
        """Poll for HITL approval status.

        Returns `None` on network failure so the caller can retry.

        Args:
            params: Identifiers for the pending approval.
        """
        try:
            client = self._get_client()
            body = _json_body(
                {
                    "workflow_id": params.workflow_id,
                    "run_id": params.run_id,
                    "activity_id": params.activity_id,
                }
            )
            response = await client.post(
                f"{self._api_url}/api/v1/governance/approval",
                headers=self._headers(
                    method="POST",
                    pathname="/api/v1/governance/approval",
                    body=body,
                ),
                content=body,
            )

            if not response.is_success:
                return None

            data = response.json()
            parsed = parse_approval_response(data)

            # SDK-side expiration check
            if parsed.approval_expiration_time and not parsed.expired:
                from datetime import datetime

                expiry = datetime.fromisoformat(
                    parsed.approval_expiration_time.replace("Z", "+00:00")
                )
                if expiry < datetime.now(tz=UTC):
                    parsed.expired = True

            return parsed

        except Exception:
            return None

    async def evaluate_raw(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Send a pre-built payload to the governance evaluate endpoint.

        Used by hook-level governance where the payload is fully assembled
        by the caller (no event_type translation needed).

        Args:
            payload: The raw dict to POST to `/api/v1/governance/evaluate`.
        """
        if os.environ.get("OPENBOX_DEBUG") == "1":
            import json

            print(
                f"[OpenBox Debug] span hook request: {json.dumps(payload, indent=2, default=str)}"
            )

        try:
            client = self._get_client()
            body = _json_body(payload)
            response = await client.post(
                f"{self._api_url}/api/v1/governance/evaluate",
                headers=self._headers(
                    method="POST",
                    pathname="/api/v1/governance/evaluate",
                    body=body,
                ),
                content=body,
            )

            if not response.is_success:
                if os.environ.get("OPENBOX_DEBUG") == "1":
                    print(
                        f"[OpenBox Debug] span hook error: HTTP {response.status_code}"
                        f" body={response.text[:500]}"
                    )
                if self._on_api_error == "fail_closed":
                    msg = f"Governance API error: HTTP {response.status_code}"
                    raise OpenBoxNetworkError(msg)
                return None

            data = response.json()
            return data  # type: ignore[no-any-return]

        except OpenBoxNetworkError:
            raise
        except Exception as e:
            if self._on_api_error == "fail_closed":
                msg = f"Governance API unreachable: {e}"
                raise OpenBoxNetworkError(msg) from e
            return None

    @staticmethod
    def halt_response(reason: str) -> GovernanceVerdictResponse:
        """Build a fail-closed HALT response for when the API is unreachable."""
        return GovernanceVerdictResponse(verdict=Verdict.HALT, reason=reason)

    # ─────────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────────

    def _headers(self, *, method: str, pathname: str, body: bytes | str | None) -> dict[str, str]:
        return build_auth_headers(
            self._api_key,
            method=method,
            pathname=pathname,
            body=body,
            agent_identity=self._agent_identity,
        )


def _json_body(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, separators=(",", ":"), default=str).encode("utf-8")
