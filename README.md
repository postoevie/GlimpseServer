# Vocabulary Agent API

[![CI](https://github.com/postoevie/GlimpseServer/actions/workflows/ci.yml/badge.svg)](https://github.com/postoevie/GlimpseServer/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A stateless FastAPI relay for an LLM function-calling agent. One endpoint, one model round trip per
request, and a design decision worth reading: **the server never has access to the learner's data.**

The server half of an AI assistant embedded in a vocabulary app — plus the part most agent demos
skip: a 43-scenario eval harness that tests model *behavior*, not just plumbing.

## Where to look first

| If you want to see | Read |
|---|---|
| How the prompt and tools are designed | [`app/services/agent.py`](app/services/agent.py) |
| How model behavior is regression-tested | [`evals/agent/`](evals/agent/) |
| How the request is validated | [`app/routers/agent.py`](app/routers/agent.py) |
| Why it is built this way | [`docs/architecture.md`](docs/architecture.md) |

## The idea

The assistant can search the learner's saved words and folders, and can propose new words to
add. All of that data lives on the device. So instead of giving the server a database and a
search index, the server relays a function-calling round trip:

```
client                          server                        OpenAI
  │  POST /v1/agent/message        │                              │
  │  history + text                │                              │
  ├───────────────────────────────>│  one Responses API call      │
  │                                ├─────────────────────────────>│
  │                                │  tool_calls                  │
  │  {type: "tool_calls", ...}     │<─────────────────────────────┤
  │<───────────────────────────────┤                              │
  │                                │                              │
  │  runs find_words locally       │                              │
  │  against its own store         │                              │
  │                                │                              │
  │  POST ... + continuation       │                              │
  │  (the same calls + results)    │  one Responses API call      │
  ├───────────────────────────────>├─────────────────────────────>│
  │  {type: "final", reply: ...}   │                              │
  │<───────────────────────────────┤                              │
```

Consequences that fall out of this shape:

- **The server is stateless.** No sessions, no database, no chat log. A turn is whatever the
  client sends.
- **Exactly one model call per request.** The server never loops; the client drives the loop by
  calling again with `continuation`.
- **The server owns the numbers, the client owns the data.** History window, text caps and the
  default page size come back in the response, so they can change server-side without shipping
  an app update.
- **Tool internals never enter the chat log.** `continuation` is a separate field from
  `history`, so a tool-calling round can't leak into future-turn context.

## Endpoints

### `GET /health`

```json
{ "status": "ok" }
```

### `POST /v1/agent/message`

Request:

| Field | Type | Required | Description |
|---|---|---|---|
| `text` | `string` | yes | The learner's message, 1–500 chars, trimmed |
| `history` | `object[]` | no | Prior turns, at most 40 messages; each `{role, content}` |
| `continuation` | `object` | no | Tool calls the server asked for last round, plus the client's results |
| `history_truncated` | `bool` | no | True when older turns were dropped from `history` |
| `capabilities` | `string[]` | no | Features this app build can run, e.g. `["app_help"]` |

Response is a discriminated union on `type`:

```json
{ "type": "final", "reply": "...", "history_limit": 10,
  "max_text_length": 500, "find_words_default_limit": 20 }
```

```json
{ "type": "tool_calls",
  "tool_calls": [{ "call_id": "call_abc", "name": "find_words", "arguments": { "query": "viaje" } }] }
```

The client runs each call locally, then posts the same turn again with:

```json
{ "text": "what did I save about travel?",
  "continuation": {
    "tool_calls": [{ "call_id": "call_abc", "name": "find_words", "arguments": { "query": "viaje" } }],
    "results":    [{ "call_id": "call_abc", "result": { "items": [], "total_count": 0, "truncated": false } }]
  } }
```

## Tools the model can call

| Tool | Runs on | What it does |
|---|---|---|
| `find_words` | client | Search/list/filter saved words by literal text, folder, or a fixed criterion. Paged via `offset`/`limit`. |
| `list_folders` | client | Every folder with its source language. |
| `get_app_help` | client | The shipped app description, so app questions are answered from real text. Only offered when the client advertises the `app_help` capability. |
| `propose_add_word` | client | Proposes 1–10 words; the app shows one confirmation. The call itself adds nothing. |

`propose_add_word` is the interesting one: the model cannot write, only propose. The
confirmation the learner taps is built by the app from the arguments, so what gets saved is
exactly what was shown. A resolved proposal comes back in `history` as a real
`function_call` + `function_call_output` pair with an `outcome` of `added`, `cancelled` or
`dismissed` — which lets the model treat a follow-up like "no, put it in Travel" as a
correction rather than a new question.

## Payload guards

Validation is the server's only defensive surface here, so it is explicit:

| Cap | Value |
|---|---|
| `history` messages | 40 |
| `text` | 500 chars |
| One `history` entry | 4,000 chars |
| Tool calls per round | 12 |
| Serialized `arguments` / `result` | 20,000 chars each |
| `capabilities` | 16 items, 40 chars each |
| Output tokens per call | 1,024 (incl. reasoning) |

## Run

```bash
uv sync                       # dependencies from the committed uv.lock
cp .env.example .env          # add OPENAI_API_KEY
uv run uvicorn app.main:app --reload --port 8000
```

Interactive docs at `http://localhost:8000/docs`.

Dependencies, tooling config and pytest settings all live in `pyproject.toml`, and `uv.lock` pins
the full resolved tree — a build in CI, in Docker and on your machine gets identical versions.

Or with Docker, no local Python needed:

```bash
docker build -t glimpseserver .
docker run -p 8000:8000 -e OPENAI_API_KEY=sk-... glimpseserver
```

## Tests

```bash
uv run pytest
```

100 tests, no network and no API key beyond a dummy value. They cover the payload guards from the
table above (written as literals, so the tests pin the contract rather than mirror the constants),
the router's request translation, prompt assembly, tool schemas, and the wire encoding of
`propose_add_word` — including the JSON-string `words` and decimal-string `skipped_count` the
client decodes.

## Behavior evals

`evals/agent/` is a manual regression harness that runs the agent against the **real** model and
plays the iOS client in-process: it executes `find_words` / `list_folders` / `get_app_help` against a
fake library and feeds the results back as `continuation` until the turn ends in text or a proposal.
43 scenarios with deterministic checks (exactly one proposal per turn, correct folder / term /
languages / translation, no markdown, no narration next to a tool call, at most 4 tool round trips,
no leaked internals) plus an optional LLM judge.

These catch what mocked unit tests cannot: a prompt edit that makes the agent ask instead of propose,
pick the wrong folder, or start writing markdown. Not part of CI — it costs real tokens and the model
is non-deterministic, so it is a report, not a gate.

```bash
uv run python -m evals.agent.run_eval --list
uv run python -m evals.agent.run_eval --scenario add-fits-custom-folder --runs 2
uv run python -m evals.agent.run_eval --runs 1
```

See `evals/agent/README.md` for flags and how to read results.

## What is deliberately missing

This is an excerpt, not the production service. Left out on purpose:

- **Identity and quotas** — `app/demo_auth.py` accepts every request as an anonymous caller.
  The real deployment resolves a paid subscriber or a Sign in with Apple identity plus device
  attestation, then applies per-identity rate limits, a monthly token budget and trial gates.
- **Content moderation** of inbound messages.
- **Telemetry** — tracing spans, cost accounting, access logs.
- **Persistence** — nothing is stored, so nothing is migrated.

The handler keeps a `caller` dependency it never reads. That is the seam: auth and quota
enforcement hang off it without changing the endpoint's shape.
