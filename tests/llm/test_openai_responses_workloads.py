"""Exercise memory callers with the real SDK against a Responses-only endpoint.

Persistence, retrieval and the fixture model are replaced, not the domain call
sites or tool loop. This catches workloads bypassing the shared transport.
"""

import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any, cast
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import BaseModel

from src import crud, models
from src.config import ConfiguredModelSettings, ReasoningLevel, settings
from src.crud.document import DocumentLevelSummary
from src.crud.representation import RepresentationManager
from src.deriver.deriver import process_representation_tasks_batch
from src.dialectic.core import DialecticAgent
from src.dreamer import specialists
from src.llm.registry import CLIENTS
from src.organizer import roster
from src.organizer.identity import Account
from src.utils import summarizer
from src.utils.config_helpers import get_configuration

_MODEL = "gpt-6.1-terra"
_FACT = "Fixture grows pears."
_LEVELS: tuple[ReasoningLevel, ...] = ("minimal", "low", "medium", "high", "max")
_DREAMS = {
    cls.name: cls
    for cls in (
        specialists.DeductionSpecialist,
        specialists.InductionSpecialist,
        specialists.CardRefreshSpecialist,
    )
}
_FINAL = {
    "deriver": json.dumps({"explicit": [{"content": _FACT}]}),
    "organizer": '{"groups":[{"ids":[1,2],"reason":"fixture pair"}]}',
}
_FUNC = {
    "type": "function_call",
    "id": "fc_synthetic",
    "call_id": "call_fixture",
    "name": "search_memory",
    "arguments": '{"query":"pear"}',
    "status": "completed",
}


class _Answer(BaseModel):
    fact: str


@asynccontextmanager
async def _no_db(*_args: object, **_kwargs: object) -> AsyncGenerator[object]:
    yield object()


async def _derive(mp: pytest.MonkeyPatch) -> None:
    save = AsyncMock(return_value=crud.CreateDocumentsResult())
    mp.setattr(RepresentationManager, "save_representation", save)
    mp.setattr(settings.DERIVER, "ENABLED", True)
    msg = models.Message(
        id=1,
        public_id="msg_test",
        workspace_name="w",
        session_name="s",
        peer_name="p",
        content=_FACT,
        token_count=4,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    config = get_configuration(None, None)
    errors = await process_representation_tasks_batch(
        [msg],
        config,
        observers=["p"],
        observed="p",
        queue_item_message_ids=[1],
        session_id="s",
    )
    assert not errors and save.await_args is not None
    assert save.await_args.args[0].explicit[0].content == _FACT


async def _run(workload: str, mp: pytest.MonkeyPatch, tool: AsyncMock) -> None:
    if workload == "deriver":
        await _derive(mp)
    elif workload == "short":
        assert (await summarizer.create_short_summary(_FACT, 16)).content == _FACT
    elif workload == "long":
        assert (await summarizer.create_long_summary(_FACT)).content == _FACT
    elif workload == "organizer":
        accounts = [Account(k, "fixture", k, names=(k,)) for k in ("a", "b")]
        proposal = await roster.propose(
            "w", accounts, [], settings.ORGANIZER.MODEL_CONFIG
        )
        assert proposal is not None and proposal.pairs == {("a", "b"): "fixture pair"}
    elif workload in _DREAMS:
        mp.setattr(specialists, "tracked_db", _no_db)
        mp.setattr(crud, "get_peer", AsyncMock(return_value=object()))
        mp.setattr(crud, "get_peer_card", AsyncMock(return_value=[]))
        counts = DocumentLevelSummary({}, None, None)
        mp.setattr(crud, "summarize_documents_by_level", AsyncMock(return_value=counts))
        mp.setattr(specialists, "create_tool_executor", AsyncMock(return_value=tool))
        result = await _DREAMS[workload]().run("w", "p", "p", None, hints=[_FACT])
        assert (
            result.success and result.content == _FACT and result.tool_calls_count == 1
        )
    else:
        level = cast(ReasoningLevel, workload)
        agent = DialecticAgent("w", None, "p", "p", reasoning_level=level)
        mp.setattr(
            agent, "_prefetch_relevant_observations", AsyncMock(return_value=None)
        )
        mp.setattr(agent, "_pair_brief", AsyncMock(return_value=None))
        mp.setattr(agent, "_create_tool_executor", AsyncMock(return_value=tool))
        assert (
            _Answer.model_validate_json(await agent.answer(_FACT, _Answer)).fact
            == _FACT
        )


@pytest.mark.parametrize(
    "workload", ["deriver", "short", "long", "organizer", *_DREAMS, *_LEVELS]
)
async def test_responses_reaches_memory_workload(
    workload: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    needs_tool = workload in _DREAMS or workload in _LEVELS
    tool = AsyncMock(return_value="found pears")
    final = (
        _Answer(fact=_FACT).model_dump_json()
        if workload in _LEVELS
        else _FINAL.get(workload, _FACT)
    )
    requests: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/responses"
        data: dict[str, Any] = json.loads(request.content)
        assert data["model"] == _MODEL and data["reasoning"]["effort"] == "medium"
        assert data["store"] is False
        item: dict[str, Any]
        if needs_tool and not requests:
            assert any(t["name"] == "search_memory" for t in data["tools"])
            item = _FUNC
        else:
            if needs_tool:
                outputs = [
                    i for i in data["input"] if i.get("type") == "function_call_output"
                ]
                assert outputs[0]["call_id"] == _FUNC["call_id"]
                assert "found pears" in outputs[0]["output"]
            if workload in {"deriver", "organizer", *_LEVELS}:
                assert data["text"]["format"]["type"] == "json_schema"
            part = {
                "type": "output_text",
                "text": final,
                "annotations": cast(list[Any], []),
            }
            item = {
                "type": "message",
                "id": "msg_test",
                "role": "assistant",
                "status": "completed",
                "content": [part],
            }
        requests.append(data)
        return httpx.Response(
            200,
            json={
                "id": "resp_test",
                "object": "response",
                "created_at": 1,
                "model": _MODEL,
                "status": "completed",
                "tools": [],
                "tool_choice": "auto",
                "parallel_tool_calls": True,
                "output": [item],
            },
        )

    model = ConfiguredModelSettings(
        model=_MODEL, transport="openai", thinking_effort="medium"
    )
    monkeypatch.setattr(settings.LLM, "OPENAI_API_MODE", "responses")
    for sub in [
        settings.SUMMARY,
        settings.DERIVER,
        settings.ORGANIZER,
        *settings.DIALECTIC.LEVELS.values(),
    ]:
        monkeypatch.setattr(sub, "MODEL_CONFIG", model)
    for name in ("DEDUCTION_MODEL_CONFIG", "INDUCTION_MODEL_CONFIG"):
        monkeypatch.setattr(settings.DREAM, name, model)
    transport = httpx.MockTransport(respond)
    async with AsyncOpenAI(
        api_key="fixture-key",
        base_url="https://provider.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=transport),
    ) as client:
        monkeypatch.setitem(CLIENTS, "openai", client)
        await _run(workload, monkeypatch, tool)
    assert len(requests) == (2 if needs_tool else 1)
    if needs_tool:
        tool.assert_awaited_once_with("search_memory", {"query": "pear"})
