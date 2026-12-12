"""Placeholder identity for the demo.

The production service resolves a caller from a paid subscription id or a Sign in with Apple
identity plus device attestation, then applies quotas and rate limits. None of that is part of
this excerpt: every request is accepted as an anonymous demo caller.

The endpoint only needs an identity to *exist* — the agent itself is stateless and never looks
at who is asking. Swap this dependency for a real one to put the endpoint behind auth.
"""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Header


@dataclass
class Caller:
    """Who is calling. Only a stable id is kept here."""

    id: str


async def require_caller(
    x_demo_user_id: str | None = Header(default=None, alias="X-Demo-User-Id"),
) -> Caller:
    return Caller(id=(x_demo_user_id or "anonymous").strip() or "anonymous")
