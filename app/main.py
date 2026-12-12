"""Agent API.

A single stateless endpoint that runs one model round trip per request and lets the client
execute the model's tools against its own local data.
"""

from fastapi import FastAPI

from app.routers import agent, health

app = FastAPI(
    title="Vocabulary Agent API",
    description="Stateless agent endpoint with client-executed library tools.",
    version="1.0.0",
)

app.include_router(health.router)
app.include_router(agent.router)


@app.get("/")
async def root() -> dict[str, str]:
    return {"service": "vocabulary-agent", "docs": "/docs"}
