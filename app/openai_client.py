from functools import lru_cache

from openai import AsyncOpenAI

from app.config import require_settings


@lru_cache
def get_openai_client() -> AsyncOpenAI:
    settings = require_settings()
    return AsyncOpenAI(
        api_key=settings.openai_api_key,
        timeout=settings.openai_timeout_seconds,
    )
