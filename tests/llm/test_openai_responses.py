"""Public Honcho calls and the actual OpenAI SDK; no sockets or provider keys."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, Protocol, cast, final
from unittest.mock import patch

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

from src.config import (
    ConfiguredModelSettings,
    ModelConfig,
    ResolvedFallbackConfig,
    settings,
)
from src.exceptions import ModelRefusalError, UpstreamLLMError
from src.llm.api import honcho_llm_call
from src.llm.backend import CompletionResult
from src.llm.messages import ToolMessage, UserMessage
from src.llm.registry import CLIENTS
from src.llm.types import HonchoLLMCallStreamChunk

MODEL = "gpt-6.1-terra"
TOOL = {
    "name": "find",
    "description": "Look up a fixture.",
    "input_schema": {
        "type": "object",
        "properties": {"q": {"type": "string"}, "limit": {"type": "integer"}},
        "required": ["q"],
    },
}
USAGE = {
    "input_tokens": 15,
    "output_tokens": 7,
    "total_tokens": 22,
    "input_tokens_details": {"cached_tokens": 6, "cache_write_tokens": 2},
    "output_tokens_details": {"reasoning_tokens": 4},
}


class Answer(BaseModel):
    answer: str


def _config(**params: Any) -> ModelConfig:
    return ModelConfig(
        transport="openai",
        model=MODEL,
        thinking_effort="medium",
        provider_params={"api_mode": "responses", **params},
    )


def _message(text: str, phase: str = "final_answer") -> dict[str, Any]:
    return {
        "id": f"msg_{phase}",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "phase": phase,
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _result(items: list[dict[str, Any]], **fields: Any) -> dict[str, Any]:
    return {
        "id": "resp_fixture",
        "object": "response",
        "created_at": 1,
        "model": MODEL,
        "status": "completed",
        "output": items,
        "parallel_tool_calls": True,
        "tools": [],
        "tool_choice": "auto",
        "usage": USAGE,
        **fields,
    }


def _fn(i: int, args: str) -> dict[str, Any]:
    return {
        "type": "function_call",
        "name": "find",
        "call_id": f"call_{i}",
        "id": f"fc_{i}",
        "arguments": args,
        "status": "completed",
    }


@asynccontextmanager
async def _wire(*responses: httpx.Response) -> AsyncGenerator[list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return responses[len(requests) - 1]

    async with AsyncOpenAI(
        api_key="fixture-only",
        base_url="https://fixture.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    ) as client:
        with patch.dict(CLIENTS, {"openai": client}):
            yield requests


def _event(kind: str, **fields: Any) -> dict[str, Any]:
    return {"type": "response." + kind, "sequence_number": 0, **fields}


def _sse(*events: dict[str, Any]) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content="".join(f"data: {json.dumps(e)}\n\n" for e in events)
        + "data: [DONE]\n\n",
    )


async def test_real_tool_loop_replays_exact_items_and_parses_strict_final() -> None:
    native: list[dict[str, Any]] = [
        {
            "id": "rs_fixture",
            "type": "reasoning",
            "summary": [],
            "encrypted_content": "opaque-fixture",
        },
        _message("Looking it up.", "commentary"),
        _fn(1, ' { "q" : "one" } '),
        _fn(2, '{"q":"two"}'),
    ]
    outputs = [
        _message("The result follows.", "commentary"),
        _message('{"answer":"ok"}'),
    ]
    ran: list[tuple[str, dict[str, Any]]] = []

    async def find(name: str, args: dict[str, Any]) -> str:
        ran.append((name, args))
        return f"found {args['q']}"

    async with _wire(
        httpx.Response(200, json=_result(native)),
        httpx.Response(200, json=_result(outputs)),
    ) as reqs:
        result = await honcho_llm_call(
            model_config=_config(),
            prompt="Search.",
            max_tokens=1024,
            tools=[TOOL],
            tool_choice="any",
            tool_executor=find,
            response_model=Answer,
            json_mode=True,
            enable_retry=False,
        )

    assert [r.url.path for r in reqs] == ["/v1/responses"] * 2
    first, second = [json.loads(r.content) for r in reqs]
    assert first["reasoning"] == {"effort": "medium"}
    assert first["store"] is False and first["max_output_tokens"] == 1024
    assert "reasoning.encrypted_content" in first["include"] and "messages" not in first
    assert first["tools"] == [
        {
            "type": "function",
            "name": "find",
            "description": TOOL["description"],
            "parameters": TOOL["input_schema"],
            "strict": False,
        }
    ]
    assert first["tool_choice"] == "required"
    schema = first["text"]["format"]
    assert schema["type"] == "json_schema" and schema["strict"] is True
    assert (
        schema["schema"]["required"] == ["answer"]
        and schema["schema"]["additionalProperties"] is False
    )
    assert second["input"][1 : 1 + len(native)] == native
    assert [
        item for item in second["input"] if item.get("type") == "function_call_output"
    ] == [
        {"type": "function_call_output", "call_id": "call_1", "output": "found one"},
        {"type": "function_call_output", "call_id": "call_2", "output": "found two"},
    ]
    assert ran == [("find", {"q": "one"}), ("find", {"q": "two"})]
    assert result.content == Answer(answer="ok")
    assert (
        result.input_tokens,
        result.output_tokens,
        result.cache_read_input_tokens,
        result.cache_creation_input_tokens,
    ) == (30, 14, 12, 4)


@pytest.mark.parametrize("omit_max", [True, "true"])
async def test_json_object_mode_and_optional_request_controls(
    omit_max: bool | str,
) -> None:
    config = _config(
        omit_max_output_tokens=omit_max,
        verbosity="low",
        extra_query={"route": "a"},
        extra_headers={"x-test": "fixture"},
    )
    config.structured_output_mode = "json_object"
    async with _wire(
        httpx.Response(200, json=_result([_message('{"answer":"yes"}')]))
    ) as reqs:
        result = await honcho_llm_call(
            model_config=config,
            prompt="Answer.",
            max_tokens=512,
            response_model=Answer,
            tools=[TOOL],
            tool_choice="find",
            enable_retry=False,
        )
    assert result.content == Answer(answer="yes")
    body = json.loads(reqs[0].content)
    assert body["text"] == {"format": {"type": "json_object"}, "verbosity": "low"}
    assert "If you are not calling a tool" in body["input"][0]["content"]
    assert (
        body["tool_choice"] == {"type": "function", "name": "find"}
        and "max_output_tokens" not in body
    )
    assert reqs[0].url.params["route"] == "a" and reqs[0].headers["x-test"] == "fixture"


async def test_stream_counts_cached_usage_and_completes_partial_delta_only_once() -> (
    None
):
    terminal = _result([_message("hello")])
    async with _wire(
        _sse(
            _event(
                "output_text.delta",
                item_id="msg_final_answer",
                output_index=0,
                content_index=0,
                delta="hel",
            ),
            _event("completed", response=terminal),
        )
    ) as reqs:
        chunks = [
            c
            async for c in await honcho_llm_call(
                model_config=_config(),
                prompt="Hi",
                max_tokens=128,
                stream=True,
                enable_retry=False,
            )
        ]
    assert (
        reqs[0].url.path == "/v1/responses"
        and json.loads(reqs[0].content)["stream"] is True
    )
    assert (
        "".join(c.content for c in chunks) == "hello"
        and sum(c.is_done for c in chunks) == 1
    )
    done = chunks[-1]
    assert done.finish_reasons == ["stop"]
    assert (
        done.input_tokens,
        done.output_tokens,
        done.cache_read_input_tokens,
        done.cache_creation_input_tokens,
    ) == (15, 7, 6, 2)


@pytest.mark.parametrize("stream", [False, True])
async def test_refusal_is_sanitized_and_never_rerouted(stream: bool) -> None:
    item = _message("")
    item["content"] = [{"type": "refusal", "refusal": "sensitive-refusal-fixture"}]
    envelope = _result([item])
    config = _config()
    config.fallback = ResolvedFallbackConfig(
        transport="openai",
        model=MODEL,
        provider_params={"api_mode": "chat_completions"},
    )
    async with _wire(
        _sse(_event("completed", response=envelope))
        if stream
        else httpx.Response(200, json=envelope)
    ) as reqs:
        with pytest.raises(ModelRefusalError) as error:
            if stream:
                async for _ in await honcho_llm_call(
                    model_config=config,
                    prompt="Hi",
                    max_tokens=128,
                    stream=True,
                    retry_attempts=3,
                ):
                    pass
            else:
                await honcho_llm_call(
                    model_config=config,
                    prompt="Hi",
                    max_tokens=128,
                    response_model=Answer,
                    retry_attempts=3,
                )
    assert len(reqs) == 1 and "sensitive-refusal-fixture" not in str(error.value)


async def test_truncation_does_not_execute_even_valid_looking_arguments() -> None:
    envelope = _result(
        [_fn(1, '{"q":"partial"}')],
        status="incomplete",
        incomplete_details={"reason": "max_output_tokens"},
    )
    async with _wire(httpx.Response(200, json=envelope)):
        result = await honcho_llm_call(
            model_config=_config(),
            prompt="Hi",
            max_tokens=128,
            tools=[TOOL],
            enable_retry=False,
        )
    assert result.finish_reasons == ["length"] and not result.tool_calls_made


async def test_truncated_sse_does_not_synthesize_success() -> None:
    async with _wire(
        _sse(
            _event(
                "output_text.delta",
                item_id="msg",
                output_index=0,
                content_index=0,
                delta="partial",
            )
        )
    ) as reqs:
        chunks = await honcho_llm_call(
            model_config=_config(),
            prompt="Hi",
            max_tokens=128,
            stream=True,
            retry_attempts=2,
        )
        iterator = aiter(chunks)
        assert (await anext(iterator)).content == "partial"
        with pytest.raises(UpstreamLLMError, match="without a terminal event"):
            await anext(iterator)
    assert len(reqs) == 1


@pytest.mark.parametrize(
    "options",
    [
        {"transport": "anthropic", "mode": "responses"},
        {"transport": "openai", "mode": "response"},
        {"transport": "openai", "mode": None},
    ],
)
def test_bad_modes_rejected_at_config_load(options: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="provider_params.api_mode"):
        ConfiguredModelSettings.model_validate(
            {
                "model": MODEL,
                "transport": options["transport"],
                "overrides": {"provider_params": {"api_mode": options["mode"]}},
            }
        )


def test_global_default_and_per_fallback_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not ModelConfig(transport="openai", model=MODEL).uses_openai_responses
    monkeypatch.setattr(settings.LLM, "OPENAI_API_MODE", "responses")
    assert ModelConfig(transport="openai", model=MODEL).uses_openai_responses
    assert not _config(api_mode="chat_completions").uses_openai_responses
    assert not ModelConfig(transport="anthropic", model="fixture").uses_openai_responses
    with pytest.raises(ValueError, match="only supported"):
        _config().for_model("other", transport_override="gemini")
    with pytest.raises(ValidationError, match="only supported"):
        ResolvedFallbackConfig(
            transport="anthropic",
            model="other",
            provider_params={"api_mode": "responses"},
        )


@final
class _TrackedSSE(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        event = _event(
            "output_text.delta",
            item_id="msg",
            output_index=0,
            content_index=0,
            delta="hi",
        )
        yield f"data: {json.dumps(event)}\n\n".encode()

    async def aclose(self) -> None:
        self.closed = True


class _Closable(Protocol):
    async def __anext__(self) -> HonchoLLMCallStreamChunk: ...
    async def aclose(self) -> None: ...


@pytest.mark.parametrize("start_reading", [False, True])
async def test_public_close_releases_eager_http_response(start_reading: bool) -> None:
    stream = _TrackedSSE()
    async with _wire(
        httpx.Response(
            200, stream=stream, headers={"content-type": "text/event-stream"}
        )
    ) as reqs:
        result = await honcho_llm_call(
            model_config=_config(),
            prompt="Hi",
            max_tokens=64,
            stream=True,
            enable_retry=False,
        )
        iterator = cast(_Closable, cast(object, result))
        assert len(reqs) == 1
        if start_reading:
            assert (await anext(iterator)).content == "hi"
        # Closing before the generator starts must not require reading a token.
        await iterator.aclose()
        assert stream.closed


async def test_billed_terminal_refusal_is_an_error_not_a_success_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[tuple[BaseException | None, CompletionResult]] = []

    def record(
        *, error: BaseException | None, result: CompletionResult, **_kwargs: Any
    ) -> None:
        recorded.append((error, result))

    monkeypatch.setattr("src.llm.executor._emit_call_telemetry", record)
    response = _result(
        [], status="incomplete", incomplete_details={"reason": "content_filter"}
    )
    async with _wire(_sse(_event("incomplete", response=response))):
        chunks = await honcho_llm_call(
            model_config=_config(),
            prompt="Hi",
            max_tokens=64,
            stream=True,
            enable_retry=False,
        )
        with pytest.raises(ModelRefusalError):
            async for c in chunks:
                assert not c.is_done
    [(error, billed)] = recorded
    assert isinstance(error, ModelRefusalError)
    assert (
        billed.input_tokens,
        billed.output_tokens,
        billed.cache_read_input_tokens,
        billed.cache_creation_input_tokens,
    ) == (15, 7, 6, 2)


async def test_stream_setup_outage_has_retryable_upstream_error() -> None:
    async with _wire(httpx.Response(503, json={"error": {"message": "unavailable"}})):
        with pytest.raises(UpstreamLLMError):
            await honcho_llm_call(
                model_config=_config(),
                prompt="Hi",
                max_tokens=64,
                stream=True,
                enable_retry=False,
            )


@pytest.mark.parametrize(
    "route", ["same", "client", "model", "project", "query", "body"]
)
async def test_responses_replay_is_scoped_to_the_originating_route(route: str) -> None:
    """A portable tool result still works, but never carry another route's opaque items."""
    native: list[dict[str, Any]] = [
        {
            "id": "rs_scoped",
            "type": "reasoning",
            "summary": [],
            "encrypted_content": "opaque-route-fixture",
        },
        _fn(1, ' { "q" : "fixture" } '),
    ]
    reply = httpx.Response(200, json=_result([_message("done")]))
    async with AsyncExitStack() as stack:
        requests = await stack.enter_async_context(
            _wire(httpx.Response(200, json=_result(native)), reply)
        )
        first = await honcho_llm_call(
            model_config=_config(),
            prompt="Find it.",
            max_tokens=128,
            tools=[TOOL],
            enable_retry=False,
        )
        assert first.message is not None
        assert "opaque-route-fixture" not in first.model_dump_json()
        if route == "client":
            # Even with identical model and URL another SDK client may own a different key.
            requests = await stack.enter_async_context(_wire(reply))
        overrides = {
            "project": {"extra_headers": {"OpenAI-Project": "different-project"}},
            "query": {"extra_query": {"tenant": "different-tenant"}},
            "body": {"extra_body": {"routing_group": "different-group"}},
        }
        cfg = _config(**overrides.get(route, {}))
        if route == "model":
            cfg = cfg.for_model("different-model")
        final = await honcho_llm_call(
            model_config=cfg,
            prompt="",
            max_tokens=128,
            enable_retry=False,
            tools=[TOOL],
            messages=[
                UserMessage(content="Find it."),
                first.message,
                ToolMessage(
                    tool_call_id="call_1", name="find", content="synthetic result"
                ),
            ],
        )
        assert final.content == "done"
        items = json.loads(requests[-1].content)["input"]
    assert items[-1] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "synthetic result",
    }
    if route == "same":
        assert items[1:-1] == native
    else:
        assert len(items) == 3
        call = items[1]
        assert call["type"] == "function_call" and call["name"] == "find"
        assert call["call_id"] == "call_1" and json.loads(call["arguments"]) == {
            "q": "fixture"
        }
        assert "id" not in call and "opaque-route-fixture" not in json.dumps(items)


async def test_delta_redelivery_is_not_a_second_copy_of_the_text() -> None:
    pos = {"output_index": 0, "content_index": 0, "item_id": "msg"}
    one = _event("output_text.delta", **pos, delta="ha", sequence_number=1)
    two = _event("output_text.delta", **pos, delta="ha", sequence_number=2)
    async with _wire(
        _sse(one, one, two, _event("completed", response=_result([_message("haha")])))
    ):
        chunks = [
            c
            async for c in await honcho_llm_call(
                model_config=_config(),
                prompt="Hi",
                max_tokens=128,
                stream=True,
                enable_retry=False,
            )
        ]
    assert "".join(c.content for c in chunks) == "haha"
    assert sum(c.is_done for c in chunks) == 1
