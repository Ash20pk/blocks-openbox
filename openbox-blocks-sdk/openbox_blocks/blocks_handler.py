"""
OpenBox governance middleware for Blocks Network agents.

Wraps a Blocks Network `handler(task, ctx)` coroutine with the same
architecture as `openbox_blocks.langgraph_handler`, but governs the Blocks
task boundary instead of a LangGraph graph's internal event stream:

  1. Pre-screen — evaluate the incoming task BEFORE your handler runs at all.
     A BLOCK/HALT verdict raises before any agent code executes; a
     REQUIRE_APPROVAL verdict polls OpenBox Core until a human decides.
  2. Activity context + OTel span for the task execution — any HTTP/DB/file
     call your handler makes is hook-governed and attributed back to this
     task, exactly like a LangGraph tool call.
  3. WorkflowStarted/WorkflowCompleted (or WorkflowFailed) bracketing the
     handler's execution.

This is the Blocks-Network analogue of what `OpenBoxLangGraphHandler` does
for a LangGraph graph, and what `ActivityGovernanceInterceptor` does for a
Temporal activity: treat one task/handler invocation as one governed unit
of work, built on the same GovernanceClient / WorkflowSpanProcessor / OTel
primitives shared across the OpenBox SDK family.
"""

from __future__ import annotations

import asyncio
import logging
import time as _time
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from opentelemetry import trace as otel_trace

from openbox_blocks.client import GovernanceClient
from openbox_blocks.config import get_global_config, initialize, merge_config
from openbox_blocks.errors import (
    ApprovalExpiredError,
    ApprovalRejectedError,
    GovernanceBlockedError,
    GovernanceHaltError,
    GuardrailsValidationError,
)
from openbox_blocks.hitl import HITLPollParams, poll_until_decision
from openbox_blocks.otel_setup import ensure_opentelemetry_for_governance
from openbox_blocks.types import LangChainGovernanceEvent, rfc3339_now
from openbox_blocks.verdict_handler import enforce_verdict

logger = logging.getLogger(__name__)

_tracer = otel_trace.get_tracer("openbox_blocks.task")

AsyncHandlerFn = Callable[[Any, Any], Awaitable[Any]]


@dataclass
class OpenBoxBlocksHandlerOptions:
    """Configuration options for `OpenBoxBlocksHandler`."""

    client: GovernanceClient | None = None
    on_api_error: str = "fail_open"
    api_timeout: float = 30.0
    send_task_started_event: bool = True
    send_task_completed_event: bool = True
    agent_name: str | None = None
    task_queue: str = "blocks-network"
    session_id: str | None = None
    hitl: Any = None
    sqlalchemy_engine: Any = None
    sync_mode: bool = True
    """Blocks Network runs each task to completion on one worker thread before
    picking up the next, so activity-context resolution can safely fall back
    to "most recently registered" the same way the LangGraph handler's
    sync_mode does. Defaults to True (unlike the LangGraph handler, where
    concurrent asyncio.Tasks make this unsafe by default)."""


class OpenBoxBlocksHandler:
    """Wraps a Blocks Network handler coroutine with OpenBox governance.

    Usage:
        governed = create_openbox_blocks_handler(
            my_async_handler,
            api_url=os.environ["OPENBOX_URL"],
            api_key=os.environ["OPENBOX_API_KEY"],
            agent_name="MyBlocksAgent",
        )

        def handler(task, ctx=None):
            return governed.handle(task, ctx)
    """

    def __init__(
        self,
        handler_fn: AsyncHandlerFn,
        options: OpenBoxBlocksHandlerOptions | None = None,
    ) -> None:
        opts = options or OpenBoxBlocksHandlerOptions()
        self._handler_fn = handler_fn

        self._config = merge_config({
            "on_api_error": opts.on_api_error,
            "api_timeout": opts.api_timeout,
            "agent_name": opts.agent_name,
            "task_queue": opts.task_queue,
            "session_id": opts.session_id,
            "hitl": opts.hitl,
        })
        self._send_task_started_event = opts.send_task_started_event
        self._send_task_completed_event = opts.send_task_completed_event

        if opts.client:
            self._client = opts.client
        else:
            gc = get_global_config()
            self._client = GovernanceClient(
                api_url=gc.api_url,
                api_key=gc.api_key,
                timeout=gc.governance_timeout,
                on_api_error=self._config.on_api_error,
                agent_did=gc.agent_did,
                agent_private_key=gc.agent_private_key,
            )

        # Idempotent per process — see ensure_opentelemetry_for_governance's
        # docstring. Critical here specifically: this handler is typically
        # constructed ONCE at module import time, but if a LangGraph agent
        # nested inside it ALSO constructs an OpenBoxLangGraphHandler (this
        # app's actual shape — Blocks task boundary + LangGraph agent, one
        # process), both must share the SAME span processor rather than each
        # registering their own with the OTel TracerProvider.
        gc = get_global_config()
        if gc and gc.api_url and gc.api_key:
            self._span_processor = ensure_opentelemetry_for_governance(
                api_url=gc.api_url,
                api_key=gc.api_key,
                # Also ignore Blocks Network's own transport/control-plane
                # traffic — pndsn.com/pubnub.com (blocks_network.pubnub_client's
                # _PUBNUB_TRANSPORT_HOSTS) and config.blocks.ai (the SDK's own
                # config bootstrap call). This handler runs IN a Blocks agent
                # process, so that background HTTP traffic shares this same
                # global httpx instrumentation and would otherwise get
                # misattributed to whatever activity context is "most
                # recently registered".
                ignored_urls=[gc.api_url, "pndsn.com", "pubnub.com", "config.blocks.ai"],
                api_timeout=gc.governance_timeout,
                on_api_error=self._config.on_api_error,
                sqlalchemy_engine=opts.sqlalchemy_engine,
                agent_did=gc.agent_did,
                agent_private_key=gc.agent_private_key,
            )
            if opts.sync_mode:
                self._span_processor.set_sync_mode(True)
            logger.debug("[OpenBox] OTel hook governance enabled for Blocks task handler")
        else:
            self._span_processor = None

    async def _pre_screen_task(
        self, workflow_id: str, run_id: str, activity_id: str, task_input: Any
    ) -> None:
        """Evaluate WorkflowStarted for the incoming task before the handler runs.

        Exceptions (GovernanceBlockedError / GovernanceHaltError /
        GuardrailsValidationError) propagate directly to the caller, so a
        BLOCK/HALT verdict stops the task before any agent code executes —
        mirrors `OpenBoxLangGraphHandler._pre_screen_input`.
        """
        if not self._send_task_started_event:
            return

        evt = LangChainGovernanceEvent(
            source="workflow-telemetry",
            event_type="WorkflowStarted",
            workflow_id=workflow_id,
            run_id=run_id,
            workflow_type=self._config.agent_name or "BlocksTask",
            task_queue=self._config.task_queue,
            timestamp=rfc3339_now(),
            session_id=self._config.session_id,
            activity_id=activity_id,
            activity_type=self._config.agent_name or "BlocksTask",
            activity_input=[task_input] if task_input is not None else None,
        )
        response = await self._client.evaluate_event(evt)
        if response is None:
            return

        result = enforce_verdict(response, "graph_root_start")
        if result.requires_hitl:
            try:
                await poll_until_decision(
                    self._client,
                    HITLPollParams(
                        workflow_id=workflow_id, run_id=run_id,
                        activity_id=activity_id, activity_type="blocks_task",
                    ),
                    self._config.hitl,
                )
            except (ApprovalRejectedError, ApprovalExpiredError) as e:
                raise GovernanceHaltError(str(e)) from e

    async def _send_task_result(
        self, workflow_id: str, run_id: str, activity_id: str,
        *, duration_ms: float, error: BaseException | None, output: Any,
    ) -> None:
        if not self._send_task_completed_event:
            return
        evt = LangChainGovernanceEvent(
            source="workflow-telemetry",
            event_type="WorkflowCompleted" if error is None else "WorkflowFailed",
            workflow_id=workflow_id,
            run_id=run_id,
            workflow_type=self._config.agent_name or "BlocksTask",
            task_queue=self._config.task_queue,
            timestamp=rfc3339_now(),
            session_id=self._config.session_id,
            activity_id=activity_id,
            activity_type=self._config.agent_name or "BlocksTask",
            status="completed" if error is None else "failed",
            duration_ms=duration_ms,
            workflow_output=_safe_output(output) if error is None else None,
            error={"message": str(error), "type": type(error).__name__} if error is not None else None,
        )
        try:
            await self._client.evaluate_event(evt)
        except Exception:
            logger.debug("[OpenBox] Failed to emit task result event", exc_info=True)

    async def ahandle(self, task: Any, ctx: Any = None) -> Any:
        """Run the wrapped handler under OpenBox governance. Async entry point."""
        task_id = getattr(task, "task_id", None) or uuid.uuid4().hex
        workflow_id = f"blocks-{task_id}"
        run_id = workflow_id
        activity_id = f"{workflow_id}-task"
        task_input = _safe_extract_input(task)

        # 1. Pre-screen — can raise before the handler ever runs.
        await self._pre_screen_task(workflow_id, run_id, activity_id, task_input)

        # 2. Register activity context so hook governance (HTTP/DB/file calls
        #    the handler makes) attributes correctly to this task.
        if self._span_processor is not None:
            self._span_processor.set_activity_context(workflow_id, activity_id, {
                "source": "workflow-telemetry",
                "event_type": "ActivityStarted",
                "workflow_id": workflow_id,
                "run_id": run_id,
                "workflow_type": self._config.agent_name or "BlocksTask",
                "task_queue": self._config.task_queue,
                "activity_id": activity_id,
                "activity_type": "blocks_task",
            })

        start = _time.monotonic()
        error: BaseException | None = None
        output: Any = None
        try:
            with _tracer.start_as_current_span(f"blocks.task.{task_id}") as span:
                trace_id = span.get_span_context().trace_id
                if self._span_processor is not None and trace_id:
                    self._span_processor.register_trace(trace_id, workflow_id, activity_id)
                output = await self._handler_fn(task, ctx)
                return output
        except BaseException as exc:
            error = exc
            raise
        finally:
            if self._span_processor is not None:
                self._span_processor.clear_activity_context(workflow_id, activity_id)
            duration_ms = (_time.monotonic() - start) * 1000
            await self._send_task_result(
                workflow_id, run_id, activity_id,
                duration_ms=duration_ms, error=error, output=output,
            )

    def handle(self, task: Any, ctx: Any = None) -> Any:
        """Synchronous entry point matching Blocks Network's `handler(task, ctx)` contract."""
        return asyncio.run(self.ahandle(task, ctx))


def create_openbox_blocks_handler(
    handler: AsyncHandlerFn,
    *,
    api_url: str,
    api_key: str,
    governance_timeout: float = 30.0,
    validate: bool = True,
    agent_did: str | None = None,
    agent_private_key: str | None = None,
    **handler_kwargs: Any,
) -> OpenBoxBlocksHandler:
    """Wrap an async Blocks Network handler with OpenBox governance.

    Mirrors `create_openbox_graph_handler` — same credential validation, same
    GovernanceClient/OTel wiring — but governs the Blocks task boundary
    instead of a LangGraph graph's internal event stream.

    Args:
        handler: An async callable `async def handler(task, ctx=None) -> dict`.
        api_url: Base URL of your OpenBox Core instance.
        api_key: API key in `obx_live_*` or `obx_test_*` format.
        governance_timeout: HTTP timeout in seconds for governance calls.
        validate: If True, validates the API key against the server on startup.
        agent_did: Optional OpenBox agent DID. Falls back to `OPENBOX_AGENT_DID`.
        agent_private_key: Optional raw Ed25519 private key seed. Falls back to
            `OPENBOX_AGENT_PRIVATE_KEY`.
        **handler_kwargs: Additional keyword arguments forwarded to
            `OpenBoxBlocksHandlerOptions` (e.g. `agent_name`, `task_queue`, `hitl`).

    Example:
        >>> governed = create_openbox_blocks_handler(
        ...     _async_handler,
        ...     api_url=os.environ["OPENBOX_URL"],
        ...     api_key=os.environ["OPENBOX_API_KEY"],
        ...     agent_name="openbox_block_agent",
        ... )
        >>> def handler(task, ctx=None):
        ...     return governed.handle(task, ctx)
    """
    initialize(
        api_url=api_url,
        api_key=api_key,
        governance_timeout=governance_timeout,
        validate=validate,
        agent_did=agent_did,
        agent_private_key=agent_private_key,
    )
    options = OpenBoxBlocksHandlerOptions(
        api_timeout=governance_timeout,
        **{k: v for k, v in handler_kwargs.items() if hasattr(OpenBoxBlocksHandlerOptions, k)},
    )
    return OpenBoxBlocksHandler(handler, options)


def _safe_extract_input(task: Any) -> Any:
    """Best-effort JSON-safe extraction of a Blocks task's request parts."""
    parts = getattr(task, "request_parts", None)
    if not parts:
        return None
    out = []
    for part in parts:
        text = (
            part.text if hasattr(part, "text") else
            part.get("text") if isinstance(part, dict) else None
        )
        if text is not None:
            out.append({"text": text})
    return out or None


def _safe_output(output: Any) -> Any:
    """Best-effort JSON-safe summary of a handler's return value for the governance payload."""
    if isinstance(output, dict):
        artifacts = output.get("artifacts")
        return {"ok": True, "artifact_count": len(artifacts) if isinstance(artifacts, list) else 0}
    return None
