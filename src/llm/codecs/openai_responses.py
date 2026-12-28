"""Stateless Responses history. Never send provider-native items to a fallback."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from src.llm.backend import CompletionResult
from src.llm.messages import (
    AIMessage,
    ChatMessage,
    ModelOrigin,
    ToolCall,
    ToolMessage,
)

from . import RenderedHistory, RenderTarget, can_replay


class OpenAIResponsesCodec:
    def render(
        self, messages: Sequence[ChatMessage], target: RenderTarget
    ) -> RenderedHistory:
        items: list[dict[str, Any]] = []
        for message in messages:
            if isinstance(message, ToolMessage):
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": message.tool_call_id,
                        "output": message.content,
                    }
                )
            elif not isinstance(message, AIMessage):
                items.append({"role": message.role, "content": message.content})
            elif (
                message.responses_output
                and target.responses_scope is not None
                and message.origin is not None
                and message.origin.responses_scope == target.responses_scope
                and can_replay(message.origin, target)
            ):
                # Replay the *ordered* output, not reconstructed assistant text:
                # this preserves encrypted reasoning, phases, raw arguments and
                # parallel call IDs, without relying on stored server state.
                items.extend(message.responses_output)
            else:
                # A cross-provider/model/endpoint turn has only portable text
                # and calls. Do not copy opaque items across that boundary.
                if message.text or not message.tool_calls:
                    items.append({"role": "assistant", "content": message.text or ""})
                items.extend(
                    {
                        "type": "function_call",
                        "name": call.name,
                        "call_id": call.id,
                        "arguments": json.dumps(call.input),
                    }
                    for call in message.tool_calls
                )
        return RenderedHistory(items)

    def parse(self, result: CompletionResult, origin: ModelOrigin) -> AIMessage:
        return AIMessage(
            text=result.content if isinstance(result.content, str) else None,
            tool_calls=[
                ToolCall(id=call.id, name=call.name, input=call.input)
                for call in result.tool_calls
            ],
            # Only tool rounds enter the loop history; avoid retaining another
            # copy of the complete answer (or exposing replay state on return).
            responses_output=[
                item.model_dump(mode="json", exclude_none=True)
                for item in result.raw_response.output
            ]
            if result.tool_calls
            else [],
            origin=origin,
        )
