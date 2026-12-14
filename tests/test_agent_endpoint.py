"""Request translation in the router: what the endpoint hands to the service.

`AgentMessageRequest` is a wire shape; `generate_agent_reply` takes plain dicts. These tests pin
that translation, which is where a renamed field or a dropped `tool_exchange` would silently change
what the model sees.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

URL = "/v1/agent/message"


def _post(client: TestClient, payload: dict, generate: AsyncMock):
    with patch("app.routers.agent.generate_agent_reply", new=generate):
        return client.post(URL, json=payload)


def test_continuation_is_split_into_tool_calls_and_results(client: TestClient) -> None:
    generate = AsyncMock(return_value="Yes — 'canopy' is in your Travel folder.")
    payload = {
        "text": "Do I have anything for 'canopy'?",
        "continuation": {
            "tool_calls": [
                {"call_id": "call_1", "name": "find_words", "arguments": {"query": "canopy"}}
            ],
            "results": [
                {
                    "call_id": "call_1",
                    "result": {"items": ["canopy"], "total_count": 1, "truncated": False},
                }
            ],
        },
    }
    resp = _post(client, payload, generate)

    assert resp.status_code == 200, resp.text
    generate.assert_awaited_once_with(
        [],
        "Do I have anything for 'canopy'?",
        tool_calls=[{"call_id": "call_1", "name": "find_words", "arguments": {"query": "canopy"}}],
        tool_results=[
            {
                "call_id": "call_1",
                "result": {"items": ["canopy"], "total_count": 1, "truncated": False},
            }
        ],
        history_truncated=False,
        capabilities=[],
    )


def test_continuation_with_two_distinct_calls_preserves_order(client: TestClient) -> None:
    """A turn that spanned two tool-calling rounds with two different tools must keep the order
    the client reported — the service interleaves call/output pairs by position."""
    generate = AsyncMock(return_value="You have 'canopy' saved, and Travel has 'rock'.")
    payload = {
        "text": "Do I have canopy, and what's in Travel?",
        "continuation": {
            "tool_calls": [
                {"call_id": "call_1", "name": "find_words", "arguments": {"query": "canopy"}},
                {"call_id": "call_2", "name": "find_words", "arguments": {"folder_name": "Travel"}},
            ],
            "results": [
                {"call_id": "call_1", "result": {"items": ["canopy"], "total_count": 1}},
                {"call_id": "call_2", "result": {"items": ["rock"], "total_count": 1}},
            ],
        },
    }
    resp = _post(client, payload, generate)

    assert resp.status_code == 200, resp.text
    kwargs = generate.await_args.kwargs
    assert [call["call_id"] for call in kwargs["tool_calls"]] == ["call_1", "call_2"]
    assert [result["call_id"] for result in kwargs["tool_results"]] == ["call_1", "call_2"]


def test_no_continuation_passes_none(client: TestClient) -> None:
    generate = AsyncMock(return_value="ok")
    _post(client, {"text": "hi"}, generate)
    assert generate.await_args.kwargs["tool_calls"] is None
    assert generate.await_args.kwargs["tool_results"] is None


def test_history_is_flattened_to_plain_dicts(client: TestClient) -> None:
    generate = AsyncMock(return_value="ok")
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    _post(client, {"history": history, "text": "next"}, generate)
    assert generate.await_args.args[0] == history


def test_tool_exchange_survives_into_the_history_the_service_receives(
    client: TestClient,
) -> None:
    """A resolved proposal is replayed to the model as a real function_call/output pair. The
    router must pass `tool_exchange` through instead of dropping it as an unknown field."""
    generate = AsyncMock(return_value="ok")
    item = {
        "role": "assistant",
        "content": "",
        "tool_exchange": {
            "call_id": "call_1",
            "name": "propose_add_word",
            "arguments": {"term": "canopy", "folder_name": "Travel"},
            "outcome": "added",
        },
    }
    _post(client, {"history": [item], "text": "Thanks"}, generate)

    sent = generate.await_args.args[0]
    assert sent == [item]


def test_tool_exchange_without_content_is_accepted_and_content_defaults_empty(
    client: TestClient,
) -> None:
    generate = AsyncMock(return_value="ok")
    item = {
        "role": "assistant",
        "tool_exchange": {
            "call_id": "call_1",
            "name": "propose_add_word",
            "arguments": {"term": "canopy"},
            "outcome": "cancelled",
        },
    }
    resp = _post(client, {"history": [item], "text": "Thanks"}, generate)

    assert resp.status_code == 200, resp.text
    assert generate.await_args.args[0][0]["content"] == ""


def test_tool_exchange_keeps_skipped_count_as_a_string(client: TestClient) -> None:
    """The client sends `skipped_count` as a decimal string; the wire contract is flat strings, so
    the router must not coerce it (the service decodes it when replaying)."""
    generate = AsyncMock(return_value="ok")
    words = json.dumps([{"term": "canopy", "folder_name": None}])
    item = {
        "role": "assistant",
        "content": "",
        "tool_exchange": {
            "call_id": "call_1",
            "name": "propose_add_word",
            "arguments": {"words": words, "skipped_count": "15"},
            "outcome": "added",
        },
    }
    _post(client, {"history": [item], "text": "Thanks"}, generate)

    sent = generate.await_args.args[0][0]
    assert sent["tool_exchange"]["arguments"]["skipped_count"] == "15"
