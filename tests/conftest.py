"""Test fixtures.

The public service has no database, no auth and no quotas, so the fixtures are small: a
`TestClient` over the real app and a fake OpenAI client that records the calls the service makes.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    # `Settings` reads a real `.env` from the working directory when one exists; environment
    # variables win over it, so pinning the key here keeps tests off a developer's real config.
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    from app.config import clear_settings_cache
    from app.openai_client import get_openai_client

    clear_settings_cache()
    get_openai_client.cache_clear()

    from app.main import app

    with TestClient(app) as test_client:
        yield test_client

    clear_settings_cache()
    get_openai_client.cache_clear()


@pytest.fixture()
def agent_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Settings for tests that call `generate_agent_reply` directly, without the app."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    from app.config import clear_settings_cache
    from app.openai_client import get_openai_client

    clear_settings_cache()
    get_openai_client.cache_clear()
    yield
    clear_settings_cache()
    get_openai_client.cache_clear()


class FakeOpenAIClient:
    """Stands in for `AsyncOpenAI` in service tests.

    Records every `responses.create` call so a test can assert on the request the service built,
    and returns a pre-baked response object. `with_options` returns the same instance because the
    service only uses it to override the timeout.
    """

    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []
        self.responses = self

    def with_options(self, **kwargs: Any) -> FakeOpenAIClient:
        return self

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.response


@pytest.fixture()
def fake_openai() -> Any:
    """Factory: `fake_openai(response)` -> a `FakeOpenAIClient` to patch in."""
    return FakeOpenAIClient
