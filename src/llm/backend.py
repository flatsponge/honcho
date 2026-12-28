from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, final, runtime_checkable

from pydantic import BaseModel


@dataclass(slots=True)
class ToolCallResult:
    """Normalized tool call from any provider."""

    id: str
    name: str
    input: dict[str, Any]
    # Gemini returns this as raw bytes; other providers omit it.
    thought_signature: str | bytes | None = None


@dataclass(slots=True)
class CompletionResult:
    """Normalized completion result returned by provider backends."""

    content: Any = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    finish_reason: str | None = "stop"
    tool_calls: list[ToolCallResult] = field(default_factory=list)
    thinking_content: str | None = None
    thinking_blocks: list[dict[str, Any]] = field(default_factory=list)
    reasoning_details: list[dict[str, Any]] = field(default_factory=list)
    raw_response: Any = None


@dataclass(slots=True)
class StreamChunk:
    """A single chunk in a streaming response."""

    content: str = ""
    is_done: bool = False
    finish_reason: str | None = None
    output_tokens: int | None = None
    input_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None


@final
class OpenedStream[T](AsyncIterator[T]):
    """An iterator owning a resource acquired *before* iteration.

    An unstarted async generator ignores its finally block on aclose(). Keep
    the owner explicit so cancelling before the first token still closes HTTP.
    """

    def __init__(
        self, chunks: AsyncGenerator[T], close: Callable[[], Awaitable[None]]
    ) -> None:
        self._chunks = chunks
        self._close = close
        self._closed = False
        # The provider may bill a terminal response that failed or was refused.
        self.usage: tuple[int, int, int, int] | None = None

    async def __anext__(self) -> T:
        if self._closed:
            raise StopAsyncIteration
        try:
            return await anext(self._chunks)
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                await self._chunks.aclose()
            finally:
                await self._close()


@runtime_checkable
class ProviderBackend(Protocol):
    """Transport-agnostic interface for LLM providers.

    Credentials are baked into the underlying SDK client at backend construction
    time (see src/llm/registry.py), so these method signatures deliberately do
    not accept api_key / api_base.
    """

    async def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float | None = None,
        stop: list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: type[BaseModel] | dict[str, Any] | None = None,
        thinking_budget_tokens: int | None = None,
        thinking_effort: str | None = None,
        max_output_tokens: int | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> CompletionResult: ...

    def stream(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float | None = None,
        stop: list[str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: type[BaseModel] | dict[str, Any] | None = None,
        thinking_budget_tokens: int | None = None,
        thinking_effort: str | None = None,
        max_output_tokens: int | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> AsyncIterator[StreamChunk] | Awaitable[AsyncIterator[StreamChunk]]: ...
