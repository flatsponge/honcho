"""OpenAI Responses API for non-embedding calls. No provider-stored conversation."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from typing import Any, cast, final

from openai import pydantic_function_tool
from openai.types.responses import Response
from pydantic import BaseModel, ValidationError

from src.exceptions import ModelRefusalError, UpstreamLLMError, ValidationException
from src.llm.backend import CompletionResult, OpenedStream, StreamChunk, ToolCallResult
from src.llm.backends.openai import with_json_schema_instructions
from src.llm.request_builder import (
    apply_sdk_passthroughs,
    request_timeout_from_extra_params,
)
from src.llm.structured_output import (
    StructuredOutputError,
    note_attempt_usage,
    repair_response_model_json,
    validate_structured_output,
)


def _function(tool: dict[str, Any]) -> dict[str, Any]:
    # Accept both the shared Honcho schema and an OpenAI function tool.
    if "input_schema" in tool:
        return {
            "type": "function",
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["input_schema"],
            "strict": False,
        }
    if tool.get("type") == "function":
        function = tool.get("function", tool)
        return {"type": "function", "strict": False, **function}
    raise ValidationException("Responses mode supports function tools only")


def _tool_choice(choice: str | dict[str, Any]) -> str | dict[str, Any]:
    if isinstance(choice, str):
        if choice in {"any", "required"}:
            return "required"
        if choice in {"auto", "none"}:
            return choice
        return {"type": "function", "name": choice}
    name = choice.get("name") or choice.get("function", {}).get("name")
    if name:
        return {"type": "function", "name": name}
    raise ValidationException("Responses mode requires a named function tool choice")


def _params(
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
) -> dict[str, Any]:
    extras = extra_params or {}
    if stop or thinking_budget_tokens:
        raise ValidationException(
            "OpenAI Responses does not accept stop sequences or a thinking token "
            + "budget; use thinking_effort and max_output_tokens instead"
        )
    for key in ("seed", "frequency_penalty", "presence_penalty", "top_k"):
        if extras.get(key) is not None:
            raise ValidationException(f"OpenAI Responses does not accept {key}")
    params: dict[str, Any] = {
        "model": model,
        "input": messages,
        "store": False,
        "include": ["reasoning.encrypted_content"],
    }
    omit_max = extras.get("omit_max_output_tokens", False)
    if isinstance(omit_max, str) and omit_max.lower() in {"true", "false"}:
        # Nested environment variables under the free-form provider_params
        # mapping arrive as strings; TOML / JSON booleans arrive as bools.
        omit_max = omit_max.lower() == "true"
    if not isinstance(omit_max, bool):
        raise ValidationException(
            "provider_params.omit_max_output_tokens must be a boolean"
        )
    if not omit_max:
        params["max_output_tokens"] = (
            max_output_tokens if max_output_tokens is not None else max_tokens
        )
    if temperature is not None:
        params["temperature"] = temperature
    if extras.get("top_p") is not None:
        params["top_p"] = extras["top_p"]
    if thinking_effort is not None:
        params["reasoning"] = {"effort": thinking_effort}
    if tools:
        params["tools"] = [_function(tool) for tool in tools]
        if tool_choice is not None:
            params["tool_choice"] = _tool_choice(tool_choice)
    text: dict[str, Any] = {}
    if extras.get("verbosity"):
        text["verbosity"] = extras["verbosity"]
    if isinstance(response_format, type):
        if extras.get("structured_output_mode") == "json_object":
            params["input"] = with_json_schema_instructions(
                messages, response_format, tools_present=bool(tools)
            )
            text["format"] = {"type": "json_object"}
        else:
            # Use the SDK's strict-schema conversion (including nested models)
            # without requiring the *tools* to be strict or parsing tool turns.
            schema = pydantic_function_tool(response_format)["function"].get(
                "parameters"
            )
            text["format"] = {
                "type": "json_schema",
                "name": response_format.__name__,
                "schema": schema,
                "strict": True,
            }
    elif response_format is not None:
        if (
            response_format.get("type") == "json_schema"
            and "json_schema" in response_format
        ):
            text["format"] = {"type": "json_schema", **response_format["json_schema"]}
        else:
            text["format"] = response_format
    elif extras.get("json_mode"):
        text["format"] = {"type": "json_object"}
    if text:
        params["text"] = text
    timeout = request_timeout_from_extra_params(extras)
    if timeout is not None:
        params["timeout"] = timeout
    apply_sdk_passthroughs(params, extras)
    body = params.get("extra_body", {})
    if (
        body.get("store", False) is not False
        or body.get("background", False) is not False
        or any(
            k in body
            for k in (
                "model",
                "input",
                "conversation",
                "previous_response_id",
                "stream",
            )
        )
    ):
        raise ValidationException(
            "Responses mode manages its own stateless input and stream"
        )
    if "include" in body:
        include = body["include"]
        if not isinstance(include, list) or not all(
            isinstance(s, str) for s in cast(list[object], include)
        ):
            raise ValidationException(
                "Responses extra_body.include must be a list of strings"
            )
        body["include"] = list(
            dict.fromkeys([*cast(list[str], include), "reasoning.encrypted_content"])
        )
    return params


def _usage(response: Response) -> tuple[int, int, int, int]:
    usage = response.usage
    details = getattr(usage, "input_tokens_details", None)
    return (
        getattr(usage, "input_tokens", 0) or 0,
        getattr(usage, "output_tokens", 0) or 0,
        getattr(details, "cached_tokens", 0) or 0,
        getattr(details, "cache_write_tokens", 0) or 0,
    )


def _finish(response: Response) -> str:
    if response.error is not None:
        raise UpstreamLLMError("OpenAI Responses reported a generation error")
    if response.status == "completed":
        return "stop"
    if response.status == "incomplete" and response.incomplete_details is not None:
        if response.incomplete_details.reason == "max_output_tokens":
            return "length"
        if response.incomplete_details.reason == "content_filter":
            raise ModelRefusalError()
    # Do not quote the provider's error body; it can contain prompt content.
    raise UpstreamLLMError("OpenAI Responses did not complete successfully")


def _visible_text(response: Response) -> Iterator[tuple[int, int, str]]:
    for index, item in enumerate(response.output):
        if item.type != "message":
            continue
        for part_index, part in enumerate(item.content):
            if part.type == "refusal":
                raise ModelRefusalError()
            if (
                part.type == "output_text"
                and getattr(item, "phase", None) != "commentary"
            ):
                yield index, part_index, part.text


def _calls(response: Response) -> list[ToolCallResult]:
    calls: list[ToolCallResult] = []
    ids: set[str] = set()
    for item in response.output:
        if item.type != "function_call":
            continue
        if (
            not item.call_id
            or item.call_id in ids
            or item.status not in (None, "completed")
        ):
            raise UpstreamLLMError(
                "OpenAI Responses returned an incomplete or duplicate function call"
            )
        ids.add(item.call_id)
        try:
            arguments: Any = json.loads(item.arguments)
        except (ValueError, TypeError):
            raise UpstreamLLMError(
                "OpenAI Responses returned invalid function arguments"
            ) from None
        if not isinstance(arguments, dict):
            raise UpstreamLLMError(
                "OpenAI Responses function arguments must be an object"
            )
        calls.append(
            ToolCallResult(
                id=item.call_id, name=item.name, input=cast(dict[str, Any], arguments)
            )
        )
    return calls


@final
class OpenAIResponsesBackend:
    def __init__(self, client: Any) -> None:
        self._client = client

    async def complete(
        self,
        *,
        model: str,
        response_format: type[BaseModel] | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> CompletionResult:
        params = _params(model=model, response_format=response_format, **kwargs)
        response: Response = await self._client.responses.create(**params)
        inputs, outputs, reads, writes = _usage(response)
        note_attempt_usage(inputs, outputs, cache_read=reads, cache_creation=writes)
        finish = _finish(response)
        raw = "".join(text for _, _, text in _visible_text(response))
        # Never execute even parseable arguments from a truncated response.
        calls = _calls(response) if finish == "stop" else []
        content: Any = raw if raw or not calls else None
        if not calls and isinstance(response_format, type):
            if not raw:
                raise StructuredOutputError("No text in OpenAI structured response")
            try:
                content = validate_structured_output(raw, response_format)
            except (json.JSONDecodeError, StructuredOutputError, ValidationError):
                try:
                    content = repair_response_model_json(raw, response_format, model)
                except ValidationError:
                    raise StructuredOutputError(
                        "Invalid OpenAI structured response", raw_content=raw
                    ) from None
        summaries = [
            part.text
            for item in response.output
            if item.type == "reasoning"
            for part in item.summary or []
        ]
        return CompletionResult(
            content=content,
            input_tokens=inputs,
            output_tokens=outputs,
            cache_read_input_tokens=reads,
            cache_creation_input_tokens=writes,
            finish_reason="tool_calls" if calls else finish,
            tool_calls=calls,
            thinking_content="\n".join(summaries) or None,
            raw_response=response,
        )

    async def stream(self, **kwargs: Any) -> AsyncIterator[StreamChunk]:
        # Open the socket inside the executor's awaited setup/retry boundary.
        events = await self._client.responses.create(**_params(**kwargs), stream=True)

        async def chunks() -> AsyncGenerator[StreamChunk]:
            emitted: dict[tuple[int, int], int] = {}
            last_delta: dict[tuple[int, int], int] = {}
            commentary: set[int] = set()
            refused = False
            async for event in events:
                kind = event.type
                if kind == "response.output_item.added":
                    if getattr(event.item, "phase", None) == "commentary":
                        commentary.add(event.output_index)
                elif (
                    kind == "response.output_text.delta"
                    and event.output_index not in commentary
                ):
                    if event.delta and not refused:
                        key = (event.output_index, event.content_index)
                        seq = getattr(event, "sequence_number", None)
                        if isinstance(seq, int):
                            if seq <= last_delta.get(key, -1):
                                continue  # redelivery, not repeated text at a new position
                            last_delta[key] = seq
                        emitted[key] = emitted.get(key, 0) + len(event.delta)
                        yield StreamChunk(content=event.delta)
                elif kind in {"response.refusal.delta", "response.refusal.done"}:
                    refused = True
                elif kind == "error":
                    raise UpstreamLLMError("OpenAI Responses stream reported an error")
                elif kind in {
                    "response.completed",
                    "response.incomplete",
                    "response.failed",
                }:
                    response: Response = event.response
                    owned.usage = _usage(response)
                    inputs, outputs, reads, writes = owned.usage
                    if refused:
                        raise ModelRefusalError()
                    if kind != f"response.{response.status}":
                        raise UpstreamLLMError(
                            "OpenAI Responses stream status disagrees with its terminal event"
                        )
                    finish = _finish(response)
                    # Some gateways put (part of) the text only in the
                    # terminal object. Do not duplicate already sent deltas.
                    if finish == "stop" and any(
                        item.type == "function_call" for item in response.output
                    ):
                        # Honcho executes tool rounds via complete(), never
                        # via the answer stream. Don't silently drop a call.
                        raise UpstreamLLMError(
                            "Unexpected function call in the final answer stream"
                        )
                    texts = list(_visible_text(response))
                    for i, j, text in texts:
                        tail = text[emitted.get((i, j), 0) :]
                        if tail:
                            yield StreamChunk(content=tail)
                    yield StreamChunk(
                        is_done=True,
                        finish_reason=finish,
                        input_tokens=inputs,
                        output_tokens=outputs,
                        cache_read_input_tokens=reads,
                        cache_creation_input_tokens=writes,
                    )
                    return
            if refused:
                raise ModelRefusalError()
            raise UpstreamLLMError(
                "OpenAI Responses stream ended without a terminal event"
            )

        owned = OpenedStream(chunks(), events.close)
        return owned
