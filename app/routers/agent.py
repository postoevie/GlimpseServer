"""The agent endpoint.

One stateless request in, one model round trip out. When the model wants to use a tool, the
response lists the calls; the client runs them against its own local store and sends the results
back as `continuation`. This server never touches the learner's data.
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator, model_validator

from app.config import AGENT_FIND_WORDS_DEFAULT_LIMIT, AGENT_HISTORY_LIMIT
from app.demo_auth import Caller, require_caller
from app.services.agent import generate_agent_reply

# Hard validation ceiling on the raw `history` array length: a payload-size guard, unrelated to
# AGENT_HISTORY_LIMIT. AGENT_HISTORY_LIMIT is a "turns" concept (one turn = one assistant reply);
# this is a flat message count and stays message-count-based regardless of turns. Don't read
# "10 turns" and "40 messages" as the same kind of limit.
MAX_AGENT_HISTORY = 40
MAX_AGENT_TEXT = 500
# History entries are the server's own past replies (and the user's own past messages) being
# echoed back for context, not new input. Capping them at MAX_AGENT_TEXT (sized for a freshly
# typed message) let one longer-than-500-char reply sit in `history` and 422 every subsequent
# turn until it aged out of `history_limit`. Kept generous but bounded as a payload-size guard.
MAX_AGENT_HISTORY_ENTRY = 4000
# A single tool-calling hop is expected to carry a handful of calls at most (the client executes
# sequentially, even though the wire shape supports an array); cap generously above that.
MAX_AGENT_TOOL_CALLS = 12
MAX_TOOL_PAYLOAD_CHARS = 20_000
MAX_AGENT_CAPABILITIES = 16
MAX_AGENT_CAPABILITY_LENGTH = 40

router = APIRouter(prefix="/v1", tags=["agent"])


def _bounded_json_payload(value: dict[str, Any], *, field_name: str) -> dict[str, Any]:
    try:
        size = len(json.dumps(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be JSON-serializable") from exc
    if size > MAX_TOOL_PAYLOAD_CHARS:
        raise ValueError(
            f"{field_name} must be at most {MAX_TOOL_PAYLOAD_CHARS} characters when serialized"
        )
    return value


class AgentToolExchangeModel(BaseModel):
    """A past propose_add_word call plus how the learner resolved it (replayed to the model as
    a real function_call + function_call_output pair instead of app-written chat text)."""

    call_id: str
    name: Literal["propose_add_word"]
    arguments: dict[str, str] = Field(default_factory=dict)
    outcome: Literal["added", "cancelled", "dismissed"]

    @field_validator("call_id")
    @classmethod
    def call_id_trimmed_nonempty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("call_id must be non-empty")
        if len(stripped) > 200:
            raise ValueError("call_id must be at most 200 characters")
        return stripped

    @field_validator("arguments")
    @classmethod
    def arguments_bounded(cls, value: dict[str, str]) -> dict[str, str]:
        _bounded_json_payload(value, field_name="arguments")
        return value


class AgentTurnModel(BaseModel):
    role: Literal["user", "assistant"]
    # Required non-empty, except on an assistant item carrying `tool_exchange` (content may then
    # be omitted or empty).
    content: str = ""
    tool_exchange: AgentToolExchangeModel | None = None

    @model_validator(mode="after")
    def validate_content(self) -> "AgentTurnModel":
        stripped = self.content.strip()
        if self.tool_exchange is not None and self.role != "assistant":
            raise ValueError("tool_exchange is only allowed on assistant items")
        if not stripped and self.tool_exchange is None:
            raise ValueError("content must be non-empty")
        if len(stripped) > MAX_AGENT_HISTORY_ENTRY:
            raise ValueError(f"content must be at most {MAX_AGENT_HISTORY_ENTRY} characters")
        self.content = stripped
        return self


class AgentToolCallModel(BaseModel):
    """One tool call the server previously asked the client to run (echoed back)."""

    call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)

    @field_validator("call_id", "name")
    @classmethod
    def trimmed_nonempty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must be non-empty")
        if len(stripped) > 200:
            raise ValueError("must be at most 200 characters")
        return stripped

    @field_validator("arguments")
    @classmethod
    def arguments_bounded(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _bounded_json_payload(value, field_name="arguments")


class AgentToolResultModel(BaseModel):
    """The client-executed result for one echoed tool call, opaque to this server."""

    call_id: str
    result: dict[str, Any] = Field(default_factory=dict)

    @field_validator("call_id")
    @classmethod
    def call_id_trimmed_nonempty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("call_id must be non-empty")
        if len(stripped) > 200:
            raise ValueError("call_id must be at most 200 characters")
        return stripped

    @field_validator("result")
    @classmethod
    def result_bounded(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _bounded_json_payload(value, field_name="result")


class AgentContinuationModel(BaseModel):
    """Present only when the client is continuing an in-progress turn after executing tool(s)
    locally. Kept separate from `history`: tool-calling internals never become part of the
    persisted chat log or future-turn context."""

    tool_calls: list[AgentToolCallModel] = Field(
        ..., min_length=1, max_length=MAX_AGENT_TOOL_CALLS
    )
    results: list[AgentToolResultModel] = Field(
        ..., min_length=1, max_length=MAX_AGENT_TOOL_CALLS
    )

    @model_validator(mode="after")
    def results_match_tool_calls(self) -> "AgentContinuationModel":
        call_ids = [call.call_id for call in self.tool_calls]
        result_ids = [result.call_id for result in self.results]
        if len(set(call_ids)) != len(call_ids):
            raise ValueError("tool_calls call_id must be unique")
        if len(set(result_ids)) != len(result_ids):
            raise ValueError("results call_id must be unique")
        if set(call_ids) != set(result_ids):
            raise ValueError("results must match tool_calls call_id exactly")
        return self


class AgentMessageRequest(BaseModel):
    history: list[AgentTurnModel] = Field(
        default_factory=list, max_length=MAX_AGENT_HISTORY
    )
    text: str
    continuation: AgentContinuationModel | None = None
    # True when the client's `history` was trimmed and earlier turns exist beyond what was sent
    # this request. Defaults to False, not Optional/None — a real boolean the server can act on
    # unconditionally, matching clients that omit it on a session's very first message. Standard
    # pydantic v2 lax bool parsing applies (no custom validator): a stray string like "no"
    # coerces true-ish rather than 422ing; the real client only sends a JSON boolean.
    history_truncated: bool = False
    # Features this app build can run (e.g. "app_help" = it executes the get_app_help tool).
    # Optional: older builds omit it and get the pre-addendum behavior. Unknown values are
    # ignored by the service; only the list size and item length are bounded here.
    capabilities: list[str] = Field(default_factory=list, max_length=MAX_AGENT_CAPABILITIES)

    @field_validator("capabilities")
    @classmethod
    def capabilities_bounded(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            stripped = item.strip()
            if not stripped or len(stripped) > MAX_AGENT_CAPABILITY_LENGTH:
                raise ValueError(
                    f"capabilities items must be 1-{MAX_AGENT_CAPABILITY_LENGTH} characters"
                )
            cleaned.append(stripped)
        return cleaned

    @field_validator("text")
    @classmethod
    def text_trimmed_nonempty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("text must be non-empty")
        if len(stripped) > MAX_AGENT_TEXT:
            raise ValueError(f"text must be at most {MAX_AGENT_TEXT} characters")
        return stripped


class AgentToolCallOut(BaseModel):
    call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class AgentFinalResponse(BaseModel):
    type: Literal["final"] = "final"
    reply: str
    history_limit: int = AGENT_HISTORY_LIMIT
    max_text_length: int = MAX_AGENT_TEXT
    find_words_default_limit: int = AGENT_FIND_WORDS_DEFAULT_LIMIT


class AgentToolCallsResponse(BaseModel):
    type: Literal["tool_calls"] = "tool_calls"
    tool_calls: list[AgentToolCallOut]


AgentMessageResponse = Annotated[
    AgentFinalResponse | AgentToolCallsResponse, Field(discriminator="type")
]


@router.post("/agent/message", response_model=AgentMessageResponse)
async def send_agent_message(
    body: AgentMessageRequest,
    caller: Caller = Depends(require_caller),
) -> AgentFinalResponse | AgentToolCallsResponse:
    """Stateless agent Q&A with client-executed, read-only library tools.

    Exactly one OpenAI call per request — the server never loops. `continuation`, when present,
    echoes back the tool calls this endpoint previously requested plus the client's
    locally-executed results; `history`/`text` are always the same full turn a fresh request
    would send.

    `caller` is unused by the agent itself: the endpoint is stateless and the model never learns
    who is asking. It exists so a real deployment can hang auth and quotas off the same
    dependency without touching this handler.
    """
    history: list[dict[str, Any]] = []
    for turn in body.history:
        item: dict[str, Any] = {"role": turn.role, "content": turn.content}
        if turn.tool_exchange is not None:
            item["tool_exchange"] = turn.tool_exchange.model_dump()
        history.append(item)

    tool_calls: list[dict[str, Any]] | None = None
    tool_results: list[dict[str, Any]] | None = None
    if body.continuation is not None:
        tool_calls = [
            {"call_id": call.call_id, "name": call.name, "arguments": call.arguments}
            for call in body.continuation.tool_calls
        ]
        tool_results = [
            {"call_id": result.call_id, "result": result.result}
            for result in body.continuation.results
        ]

    outcome = await generate_agent_reply(
        history,
        body.text,
        tool_calls=tool_calls,
        tool_results=tool_results,
        history_truncated=body.history_truncated,
        capabilities=body.capabilities,
    )

    if isinstance(outcome, list):
        # Tool-calling round: the turn isn't done.
        return AgentToolCallsResponse(
            tool_calls=[
                AgentToolCallOut(call_id=call.call_id, name=call.name, arguments=call.arguments)
                for call in outcome
            ]
        )

    return AgentFinalResponse(
        reply=outcome,
        history_limit=AGENT_HISTORY_LIMIT,
        max_text_length=MAX_AGENT_TEXT,
        find_words_default_limit=AGENT_FIND_WORDS_DEFAULT_LIMIT,
    )
