from __future__ import annotations

import asyncio
from typing import Any, List, Optional

from openai import OpenAI, AsyncOpenAI
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    AIMessageChunk,
)
from langchain_core.outputs import ChatGeneration, ChatResult, ChatGenerationChunk


class OpenAIResponsesChat(BaseChatModel):
    """
    LangChain-compatible ChatModel that uses OpenAI Responses API.

    Produces two HTTP spans per turn in OpenBox when the SDK's HTTP hooks are enabled,
    because the Responses API typically performs a create + retrieve/stream cycle.
    """

    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    api_key: Optional[str] = None

    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0, api_key: Optional[str] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.model = model
        self.temperature = temperature
        self.api_key = api_key
        self._client = OpenAI(api_key=api_key)
        self._aclient = AsyncOpenAI(api_key=api_key)

    @property
    def _llm_type(self) -> str:
        return "openai_responses"

    def _convert_messages_to_input(self, messages: List[BaseMessage]) -> str:
        # Simple join that works well for Responses API text input
        parts: List[str] = []
        for m in messages:
            role = (
                "user" if isinstance(m, HumanMessage)
                else "system" if isinstance(m, SystemMessage)
                else "assistant"
            )
            content = m.content if isinstance(m.content, str) else str(m.content)
            parts.append(f"{role.upper()}: {content}")
        return "\n\n".join(parts)

    def _generate(self, messages: List[BaseMessage], stop: Optional[List[str]] = None, **kwargs: Any) -> ChatResult:
        user_input = self._convert_messages_to_input(messages)
        # 1) Create
        resp = self._client.responses.create(
            model=self.model,
            input=user_input,
            temperature=self.temperature,
        )
        # 2) Retrieve to ensure a second HTTP span is emitted under governance
        try:
            retrieved = self._client.responses.retrieve(resp.id)
        except Exception:
            retrieved = None

        text = getattr(retrieved, "output_text", None) if retrieved is not None else getattr(resp, "output_text", None)
        if not text:
            # Fallback to manual extraction if convenience property missing
            try:
                # *.output[0].content[0].text in current SDKs
                output = getattr(retrieved, "output", None)
                if output is None:
                    output = getattr(resp, "output", [])
                if output:
                    segments = []
                    for o in output:
                        for c in o.get("content", []):
                            if c.get("type") == "output_text" or c.get("type") == "text":
                                t = c.get("text") or c.get("output_text")
                                if t:
                                    segments.append(t)
                    text = "".join(segments) if segments else ""
            except Exception:
                text = ""
        gen = ChatGeneration(message=AIMessage(content=text or ""))
        return ChatResult(generations=[gen])

    async def _agenerate(self, messages: List[BaseMessage], stop: Optional[List[str]] = None, **kwargs: Any) -> ChatResult:
        user_input = self._convert_messages_to_input(messages)
        # 1) Create
        resp = await self._aclient.responses.create(
            model=self.model,
            input=user_input,
            temperature=self.temperature,
        )
        # 2) Retrieve for a second HTTP span
        try:
            retrieved = await self._aclient.responses.retrieve(resp.id)
        except Exception:
            retrieved = None

        text = getattr(retrieved, "output_text", None) if retrieved is not None else getattr(resp, "output_text", None)
        if not text:
            try:
                output = getattr(retrieved, "output", None)
                if output is None:
                    output = getattr(resp, "output", [])
                if output:
                    segments = []
                    for o in output:
                        for c in o.get("content", []):
                            if c.get("type") == "output_text" or c.get("type") == "text":
                                t = c.get("text") or c.get("output_text")
                                if t:
                                    segments.append(t)
                    text = "".join(segments) if segments else ""
            except Exception:
                text = ""
        gen = ChatGeneration(message=AIMessage(content=text or ""))
        return ChatResult(generations=[gen])

    # Minimal streaming implementations: yield the final message as one chunk
    def _stream(self, messages: List[BaseMessage], **kwargs: Any):
        result = self._generate(messages, **kwargs)
        text = ""
        if result.generations and isinstance(result.generations[0].message, AIMessage):
            text = result.generations[0].message.content or ""
        yield ChatGenerationChunk(message=AIMessageChunk(content=text), generation_info={})

    async def _astream(self, messages: List[BaseMessage], **kwargs: Any):
        result = await self._agenerate(messages, **kwargs)
        text = ""
        if result.generations and isinstance(result.generations[0].message, AIMessage):
            text = result.generations[0].message.content or ""
        yield ChatGenerationChunk(message=AIMessageChunk(content=text), generation_info={})

    # LangChain prebuilt agents expect chat models to implement bind_tools().
    # For our purposes we keep a no-op so the agent can run; tool calling will
    # behave as plain text prompting (tools won't be auto-invoked by the LLM).
    def bind_tools(self, tools: Any, **kwargs: Any):  # type: ignore[override]
        return self
