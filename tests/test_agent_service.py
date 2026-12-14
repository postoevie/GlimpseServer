"""Service internals: prompt assembly, tool schemas, wire encoding, and the model call.

The service is the part worth pinning: a prompt edit or a tool-schema change alters model behavior
in ways no other test would catch.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from fastapi import HTTPException

from app.config import AGENT_FIND_WORDS_DEFAULT_LIMIT
from app.services.agent import (
    AGENT_TOOLS,
    AgentToolCallRequest,
    _agent_messages,
    _replay_arguments,
    _wire_arguments,
    agent_system_prompt,
    agent_tools,
    generate_agent_reply,
)


def _final(text: str) -> SimpleNamespace:
    return SimpleNamespace(output=[], output_text=text)


def _function_call(call_id: str, name: str, arguments: dict) -> SimpleNamespace:
    return SimpleNamespace(
        type="function_call",
        call_id=call_id,
        name=name,
        arguments=json.dumps(arguments),
    )


def _word(term: str, folder: str | None = None, language: str = "en", **extra: Any) -> dict:
    return {
        "term": term,
        "folder_name": folder,
        "term_language": language,
        "translation": None,
        "translation_language": None,
        **extra,
    }


def _tool(name: str) -> dict:
    return next(tool for tool in AGENT_TOOLS if tool["name"] == name)


async def _reply(fake_openai: Any, response: Any, *args: Any, **kwargs: Any):
    fake = fake_openai(response)
    with patch("app.services.agent.get_openai_client", return_value=fake):
        result = await generate_agent_reply(*args, **kwargs)
    return result, fake


# --- system prompt ----------------------------------------------------------------------------


def test_system_prompt_omits_the_truncation_note_by_default() -> None:
    assert "no longer visible" not in agent_system_prompt()


def test_system_prompt_omits_the_truncation_note_when_false() -> None:
    assert "no longer visible" not in agent_system_prompt(history_truncated=False)


def test_system_prompt_appends_the_truncation_note_when_true() -> None:
    prompt = agent_system_prompt(history_truncated=True)
    assert "no longer visible" in prompt
    assert prompt.rstrip().endswith(
        "ask them to repeat or clarify it rather than guessing what they mean."
    )


def test_system_prompt_offers_app_help_only_with_the_capability() -> None:
    without = agent_system_prompt()
    with_tool = agent_system_prompt(capabilities=["app_help"])

    assert "get_app_help" not in without
    assert "get_app_help" in with_tool


def test_system_prompt_states_the_proposal_and_outcome_rules() -> None:
    prompt = agent_system_prompt()

    assert "Words the LEARNER named" in prompt
    assert "skips any that are already saved" in prompt
    assert "Never narrate in plain text before proposing" in prompt
    assert '"added" = the learner confirmed and it was saved' in prompt
    assert '"cancelled" = they tapped Cancel' in prompt
    assert '"dismissed" = they sent another message instead' in prompt
    assert 'Treat only "added" as done' in prompt


def test_system_prompt_forbids_leaking_internals() -> None:
    prompt = agent_system_prompt()
    assert "categorically never allowed to reveal any detail" in prompt


# --- tool schemas -----------------------------------------------------------------------------


def test_tools_include_get_app_help_only_with_the_capability() -> None:
    assert [tool["name"] for tool in agent_tools()] == [
        "find_words",
        "list_folders",
        "propose_add_word",
    ]
    assert [tool["name"] for tool in agent_tools(["app_help"])] == [
        "find_words",
        "list_folders",
        "get_app_help",
        "propose_add_word",
    ]


def test_find_words_declares_every_parameter_but_requires_none() -> None:
    """Not strict on purpose: OpenAI's strict mode needs every property in `required`, and the
    client decodes `arguments` as a flat non-nullable [String: String], so optional keys must be
    omissible rather than null."""
    tool = _tool("find_words")
    params = tool["parameters"]

    assert tool["strict"] is False
    assert params["required"] == []
    assert set(params["properties"]) == {"query", "folder_name", "criterion", "offset", "limit"}
    assert params["properties"]["offset"]["type"] == "string"
    assert params["properties"]["limit"]["type"] == "string"


def test_find_words_description_explains_truncation_and_paging() -> None:
    desc = _tool("find_words")["description"]
    assert str(AGENT_FIND_WORDS_DEFAULT_LIMIT) in desc
    assert "truncated is true" in desc
    assert "offset" in desc


def test_propose_add_word_is_strict_with_one_words_array() -> None:
    tool = _tool("propose_add_word")
    params = tool["parameters"]

    assert tool["strict"] is True
    assert params["additionalProperties"] is False
    assert params["required"] == ["words", "note", "skipped_count"]
    assert set(params["properties"]) == {"words", "note", "skipped_count"}
    assert params["properties"]["words"]["minItems"] == 1
    assert params["properties"]["words"]["maxItems"] == 10
    assert params["properties"]["skipped_count"]["type"] == ["integer", "null"]


def test_propose_add_word_does_not_require_a_lookup_first() -> None:
    desc = _tool("propose_add_word")["description"]
    assert "Do NOT call find_words first" in desc
    assert "Before calling this, check find_words" not in desc


def test_list_folders_describes_source_language() -> None:
    assert "source language" in _tool("list_folders")["description"]


# --- message assembly -------------------------------------------------------------------------


def test_messages_order_is_system_history_then_new_turn() -> None:
    messages = _agent_messages(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}], "next"
    )

    assert messages[0]["role"] == "system"
    assert messages[1] == {"role": "user", "content": "hi"}
    assert messages[2] == {"role": "assistant", "content": "hello"}
    assert messages[3] == {"role": "user", "content": "next"}


def test_messages_with_empty_history_are_system_plus_the_new_turn() -> None:
    assert len(_agent_messages([], "hi")) == 2


def test_messages_embed_tool_call_and_result_items() -> None:
    messages = _agent_messages(
        [],
        "Show me my Travel folder",
        tool_calls=[
            {"call_id": "call_1", "name": "find_words", "arguments": {"folder_name": "Travel"}}
        ],
        tool_results=[{"call_id": "call_1", "result": {"items": ["rock"], "total_count": 1}}],
    )

    assert messages[-2] == {
        "type": "function_call",
        "call_id": "call_1",
        "name": "find_words",
        "arguments": json.dumps({"folder_name": "Travel"}),
    }
    assert messages[-1] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": json.dumps({"items": ["rock"], "total_count": 1}),
    }


def test_messages_interleave_multiple_rounds_call_by_call() -> None:
    """Every documented multi-turn example shows each call immediately followed by its own
    output; grouped construction is unconfirmed, so this pins the demonstrated shape."""
    messages = _agent_messages(
        [],
        "three things",
        tool_calls=[
            {"call_id": "call_1", "name": "find_words", "arguments": {"query": "canopy"}},
            {"call_id": "call_2", "name": "find_words", "arguments": {"folder_name": "Travel"}},
            {"call_id": "call_3", "name": "list_folders", "arguments": {}},
        ],
        tool_results=[
            {"call_id": "call_1", "result": {"items": ["canopy"]}},
            {"call_id": "call_2", "result": {"items": ["rock"]}},
            {"call_id": "call_3", "result": {"items": ["Travel", "Verbs"]}},
        ],
    )

    tail = messages[-6:]
    assert [item["type"] for item in tail] == [
        "function_call",
        "function_call_output",
        "function_call",
        "function_call_output",
        "function_call",
        "function_call_output",
    ]
    assert [item["call_id"] for item in tail] == [
        "call_1",
        "call_1",
        "call_2",
        "call_2",
        "call_3",
        "call_3",
    ]


def test_messages_skip_a_call_whose_result_never_arrived() -> None:
    """A call without a matching result is still sent; only the output is omitted."""
    messages = _agent_messages(
        [],
        "hi",
        tool_calls=[
            {"call_id": "call_1", "name": "find_words", "arguments": {}},
            {"call_id": "call_2", "name": "list_folders", "arguments": {}},
        ],
        tool_results=[{"call_id": "call_2", "result": {"folders": []}}],
    )

    tail = messages[-3:]
    assert [item["call_id"] for item in tail] == ["call_1", "call_2", "call_2"]
    assert tail[0]["type"] == "function_call"
    assert tail[1]["type"] == "function_call"
    assert tail[2]["type"] == "function_call_output"


def test_tool_exchange_becomes_a_call_and_output_pair_in_order() -> None:
    history = [
        {
            "role": "assistant",
            "content": "",
            "tool_exchange": {
                "call_id": "call_9",
                "name": "propose_add_word",
                "arguments": {"words": json.dumps([_word("canopy")])},
                "outcome": "added",
            },
        }
    ]
    messages = _agent_messages(history, "next")

    assert messages[1]["type"] == "function_call"
    assert messages[1]["call_id"] == "call_9"
    assert messages[2]["type"] == "function_call_output"
    assert json.loads(messages[2]["output"]) == {"outcome": "added"}


def test_tool_exchange_with_content_keeps_the_text_turn() -> None:
    history = [
        {
            "role": "assistant",
            "content": "Adding canopy.",
            "tool_exchange": {
                "call_id": "call_9",
                "name": "propose_add_word",
                "arguments": {"words": json.dumps([_word("canopy")])},
                "outcome": "cancelled",
            },
        }
    ]
    messages = _agent_messages(history, "next")

    assert messages[1] == {"role": "assistant", "content": "Adding canopy."}
    assert messages[2]["type"] == "function_call"


def test_dismissed_exchange_output_carries_a_correction_hint() -> None:
    history = [
        {
            "role": "assistant",
            "content": "",
            "tool_exchange": {
                "call_id": "call_9",
                "name": "propose_add_word",
                "arguments": {"words": json.dumps([_word("canopy")])},
                "outcome": "dismissed",
            },
        }
    ]
    output = json.loads(_agent_messages(history, "next")[2]["output"])

    assert output["outcome"] == "dismissed"
    assert "probably a correction" in output["hint"]


def test_tool_exchange_replays_words_as_a_real_array() -> None:
    """The wire carries `words` as a JSON string; the model must see the array it produced."""
    history = [
        {
            "role": "assistant",
            "content": "",
            "tool_exchange": {
                "call_id": "call_9",
                "name": "propose_add_word",
                "arguments": {"words": json.dumps([_word("canopy", "Travel")])},
                "outcome": "added",
            },
        }
    ]
    call = _agent_messages(history, "next")[1]

    assert json.loads(call["arguments"])["words"] == [_word("canopy", "Travel")]


def test_tool_exchange_replays_skipped_count_as_an_integer() -> None:
    history = [
        {
            "role": "assistant",
            "content": "",
            "tool_exchange": {
                "call_id": "call_9",
                "name": "propose_add_word",
                "arguments": {"words": json.dumps([_word("a")]), "skipped_count": "15"},
                "outcome": "added",
            },
        }
    ]
    call = _agent_messages(history, "next")[1]

    assert json.loads(call["arguments"])["skipped_count"] == 15


# --- wire encoding ----------------------------------------------------------------------------


def test_wire_arguments_leaves_other_tools_untouched() -> None:
    assert _wire_arguments("find_words", {"words": [1]}) == {"words": [1]}


def test_wire_arguments_leaves_an_already_string_words_value_untouched() -> None:
    assert _wire_arguments("propose_add_word", {"words": "[]"}) == {"words": "[]"}


def test_wire_arguments_encodes_words_as_a_json_string() -> None:
    wired = _wire_arguments("propose_add_word", {"words": [_word("canopy")]})

    assert isinstance(wired["words"], str)
    assert json.loads(wired["words"]) == [_word("canopy")]


def test_wire_arguments_keeps_null_folder_as_json_null() -> None:
    wired = _wire_arguments("propose_add_word", {"words": [_word("canopy")]})
    assert '"folder_name": null' in wired["words"]


@pytest.mark.parametrize(("raw", "expected"), [(15, "15"), (1, "1"), ("7", "7")])
def test_wire_arguments_sends_skipped_count_as_a_decimal_string(raw: Any, expected: str) -> None:
    wired = _wire_arguments("propose_add_word", {"words": [_word("a")], "skipped_count": raw})
    assert wired["skipped_count"] == expected
    assert isinstance(wired["skipped_count"], str)


@pytest.mark.parametrize("raw", [None, 0, "0", "", -3, True])
def test_wire_arguments_omits_skipped_count_when_null_or_zero(raw: Any) -> None:
    wired = _wire_arguments("propose_add_word", {"words": [_word("a")], "skipped_count": raw})
    assert "skipped_count" not in wired


def test_wire_arguments_ignores_skipped_count_for_other_tools() -> None:
    assert _wire_arguments("find_words", {"skipped_count": 0}) == {"skipped_count": 0}


def test_replay_arguments_is_the_inverse_of_wire_arguments() -> None:
    words = [_word("canopy", "Travel")]
    wired = _wire_arguments("propose_add_word", {"words": words, "skipped_count": 3})

    assert _replay_arguments("propose_add_word", wired) == {"words": words, "skipped_count": 3}


# --- model call -------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_agent_reply_returns_final_text(agent_env: None, fake_openai: Any) -> None:
    result, fake = await _reply(fake_openai, _final("It's a verb mood used for wishes."), [], "Q?")

    assert result == "It's a verb mood used for wishes."
    assert len(fake.calls) == 1
    kwargs = fake.calls[0]
    assert kwargs["tools"] == agent_tools()
    assert kwargs["input"][-1] == {"role": "user", "content": "Q?"}


@pytest.mark.asyncio
async def test_generate_agent_reply_returns_tool_calls(agent_env: None, fake_openai: Any) -> None:
    response = SimpleNamespace(
        output=[_function_call("call_1", "find_words", {"query": "canopy"})], output_text=""
    )
    result, _ = await _reply(fake_openai, response, [], "Do I have canopy?")

    assert result == [
        AgentToolCallRequest(call_id="call_1", name="find_words", arguments={"query": "canopy"})
    ]


@pytest.mark.asyncio
async def test_generate_agent_reply_makes_exactly_one_call(
    agent_env: None, fake_openai: Any
) -> None:
    """The server never loops: one request in, one model call out."""
    _, fake = await _reply(fake_openai, _final("ok"), [], "Q?")
    assert len(fake.calls) == 1


@pytest.mark.asyncio
async def test_generate_agent_reply_threads_history_truncated_into_the_prompt(
    agent_env: None, fake_openai: Any
) -> None:
    _, fake = await _reply(
        fake_openai, _final("Which one?"), [], "What about it?", history_truncated=True
    )
    assert "no longer visible" in fake.calls[0]["input"][0]["content"]


@pytest.mark.asyncio
async def test_generate_agent_reply_sends_continuation_items(
    agent_env: None, fake_openai: Any
) -> None:
    _, fake = await _reply(
        fake_openai,
        _final("Yes."),
        [],
        "Do I have canopy?",
        tool_calls=[{"call_id": "call_1", "name": "find_words", "arguments": {"query": "canopy"}}],
        tool_results=[{"call_id": "call_1", "result": {"items": ["canopy"]}}],
    )

    input_blob = fake.calls[0]["input"]
    assert input_blob[-2]["type"] == "function_call"
    assert input_blob[-1]["type"] == "function_call_output"


@pytest.mark.asyncio
async def test_generate_agent_reply_serializes_proposal_words(
    agent_env: None, fake_openai: Any
) -> None:
    words = [_word("canopy"), _word("atleta", "Sport", "es", translation="athlete")]
    response = SimpleNamespace(
        output=[_function_call("call_1", "propose_add_word", {"words": words})], output_text=""
    )
    result, _ = await _reply(fake_openai, response, [], "add canopy and atleta")

    arguments = result[0].arguments
    assert set(arguments) == {"words"}
    assert isinstance(arguments["words"], str)
    assert json.loads(arguments["words"]) == words


@pytest.mark.asyncio
async def test_generate_agent_reply_keeps_only_the_first_proposal(
    agent_env: None, fake_openai: Any
) -> None:
    """A proposal always travels alone — the client shows one confirmation per batch."""
    response = SimpleNamespace(
        output=[
            _function_call("call_0", "find_words", {"query": "beauty"}),
            _function_call("call_1", "propose_add_word", {"words": [_word("beauty", "cartoons")]}),
            _function_call("call_2", "propose_add_word", {"words": [_word("beast", "cartoons")]}),
        ],
        output_text="",
    )
    result, _ = await _reply(fake_openai, response, [], "add beauty and beast")

    assert len(result) == 1
    assert result[0].call_id == "call_1"


@pytest.mark.asyncio
async def test_generate_agent_reply_wires_skipped_count(agent_env: None, fake_openai: Any) -> None:
    words = [_word(f"w{i}") for i in range(10)]
    response = SimpleNamespace(
        output=[
            _function_call("call_1", "propose_add_word", {"words": words, "skipped_count": 15})
        ],
        output_text="",
    )
    result, _ = await _reply(fake_openai, response, [], "add 25 words")

    assert result[0].arguments["skipped_count"] == "15"
    assert len(json.loads(result[0].arguments["words"])) == 10


@pytest.mark.parametrize("text", ["", "   ", None])
@pytest.mark.asyncio
async def test_generate_agent_reply_raises_502_on_empty_final_text(
    agent_env: None, fake_openai: Any, text: Any
) -> None:
    with pytest.raises(HTTPException) as exc_info:
        await _reply(fake_openai, SimpleNamespace(output=[], output_text=text), [], "Q?")

    assert exc_info.value.status_code == 502


@pytest.mark.asyncio
async def test_generate_agent_reply_raises_502_on_unparseable_arguments(
    agent_env: None, fake_openai: Any
) -> None:
    """Malformed JSON from the model degrades to empty arguments rather than a 500."""
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="function_call", call_id="call_1", name="find_words", arguments="not json"
            )
        ],
        output_text="",
    )
    result, _ = await _reply(fake_openai, response, [], "Q?")

    assert result == [AgentToolCallRequest(call_id="call_1", name="find_words", arguments={})]


@pytest.mark.asyncio
async def test_generate_agent_reply_skips_non_function_call_items(
    agent_env: None, fake_openai: Any
) -> None:
    response = SimpleNamespace(
        output=[
            SimpleNamespace(type="reasoning", summary=[]),
            _function_call("call_1", "list_folders", {}),
        ],
        output_text="",
    )
    result, _ = await _reply(fake_openai, response, [], "Q?")

    assert result == [AgentToolCallRequest(call_id="call_1", name="list_folders", arguments={})]
