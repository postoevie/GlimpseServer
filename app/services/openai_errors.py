"""Maps OpenAI SDK errors onto HTTP status codes.

The mapped HTTPException never carries OpenAI's own error detail — the client has no use for it,
and the generic messages here are deliberate.
"""

from typing import NoReturn

from fastapi import HTTPException
from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError


def raise_openai_http_error(exc: Exception) -> NoReturn:
    if isinstance(exc, HTTPException):
        raise exc
    if isinstance(exc, RateLimitError):
        raise HTTPException(status_code=503, detail="Upstream rate limited") from exc
    if isinstance(exc, (APITimeoutError, APIConnectionError)):
        raise HTTPException(status_code=503, detail="Upstream unavailable") from exc
    if isinstance(exc, APIStatusError):
        raise HTTPException(status_code=502, detail="Upstream request failed") from exc
    raise HTTPException(status_code=502, detail="Generation failed") from exc
