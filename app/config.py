"""Agent-server settings: the model, its caps, and nothing else.

Quotas, trials, device attestation and billing live outside this service (see README).
"""

from functools import lru_cache

from fastapi import HTTPException
from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

# Recommended number of turns (one turn = one assistant reply) the client should keep in view
# and send as `history` on each turn; returned in the response so the server owns the number,
# not the client. This is a "turns" concept, distinct from MAX_AGENT_HISTORY
# (app/routers/agent.py), which caps the raw `history` array length as a payload-size guard and
# is not turn-aware. Do not read "10 turns" and "40 messages" as the same kind of limit.
AGENT_HISTORY_LIMIT = 10

# `find_words` tool pagination default, used by the client-side tool executor when the model
# omits `limit`. Returned in the response so the server owns the number, same pattern as
# AGENT_HISTORY_LIMIT above. There is no equivalent server-sent max: the hard per-call ceiling
# stays a client-only safety guard, not synced here.
AGENT_FIND_WORDS_DEFAULT_LIMIT = 20

# Reasoning effort for the Agent. "low" keeps short turns fast and cheap; reasoning tokens
# still count against the output cap, which is why that cap carries headroom.
AGENT_REASONING_EFFORT = "low"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = Field(..., min_length=1)
    openai_agent_model: str = "gpt-5.6-luna"
    openai_timeout_seconds: float = 30.0
    # Agent turns carry a tool-calling round trip, so they get a longer timeout than a plain
    # completion.
    openai_chat_timeout_seconds: float = 45.0
    # Hard per-request output-token ceiling: a cost cap, not a quality control. For a reasoning
    # model this covers reasoning tokens too, and a tool-calling turn emits reasoning plus
    # function-call JSON (possibly several calls), so it leaves headroom above the visible reply.
    # Too small a value returns an empty parse (502).
    openai_agent_max_output_tokens: int = Field(default=1024, ge=1)


@lru_cache
def get_settings() -> Settings:
    # pydantic-settings fills `openai_api_key` from the environment; mypy cannot see that.
    return Settings()  # type: ignore[call-arg]


def require_settings() -> Settings:
    try:
        return get_settings()
    except ValidationError as exc:
        raise HTTPException(
            status_code=503, detail="Server misconfigured: OPENAI_API_KEY required"
        ) from exc


def clear_settings_cache() -> None:
    get_settings.cache_clear()
