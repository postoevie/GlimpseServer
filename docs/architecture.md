# Architecture

Why this service is shaped the way it is. The code is short; the decisions are the interesting
part.

## The constraint that drove everything

The assistant can search the learner's saved words and folders, and can propose new words. All of
that data lives on the device. The obvious design — upload the library, index it server-side — was
rejected: it turns a stateless relay into a system that stores personal vocabulary, needs a search
index, a migration story, and a deletion path, and gives the learner one more place their data can
leak from.

So the server never sees the data. It relays a function-calling round trip and nothing else.

## Decision 1 — the server is stateless

No sessions, no database, no chat log. A turn is whatever the client sends in the request body.

Consequences, all of them deliberate:

- Any instance can serve any request; there is no affinity and no crash recovery to build.
- Deploying is replacing a container. There is nothing to migrate.
- "Delete my data" is a client-side operation, because the server never had it.
- Abuse cannot be bounded by stored per-user counters here — that is a separate seam (see
  `app/demo_auth.py`).

The cost is that the client must resend the conversation every turn. At this size (40 messages,
4,000 chars each) that is cheaper than owning a store.

## Decision 2 — exactly one model call per request

The server never loops. When the model asks for tools, the response lists the calls and the turn
ends there. The client executes them against its own store and posts again with `continuation`.

A server-side loop was considered and rejected:

- The client already has to be able to execute the tools, so it already has the loop.
- A server loop would need to hold a turn open across several model calls, which reintroduces the
  state this design exists to avoid — and with it, a story for in-flight turns, timeouts and
  partial failures.
- One call per request makes cost per request obvious, which is what you want when the caller is
  paying.

The trade-off is real and worth naming: a five-round turn resends the earlier rounds' tool results
each time. OpenAI's automatic prefix caching blunts most of it, because each round's input is the
previous round's array with items appended — the exact shape prefix caching rewards.

## Decision 3 — `continuation` is not `history`

Tool-calling internals travel in their own field. `history` stays a clean log of user and assistant
turns.

This matters for behavior, not just tidiness. If tool calls were appended to `history`, then a
`find_words` call from turn 3 would still be in the context at turn 10, where it is noise at best
and a misleading precedent at worst. Keeping them separate means a tool round is scoped to the turn
that caused it.

The one thing that does go back into `history` is a resolved proposal: an assistant item carrying
`tool_exchange`, which the service replays to the model as a real `function_call` +
`function_call_output` pair with an `outcome` of `added`, `cancelled` or `dismissed`. That is how
"no, put it in Travel" after a dismissed proposal reads as a correction rather than a new question.
It is also why the outcome is a structured field instead of an app-written line of chat text: text
would be the app putting words in the model's mouth.

## Decision 4 — the server owns the numbers

`history_limit`, `max_text_length` and `find_words_default_limit` come back in every final
response. The client uses them; it does not define them.

Tuning a cap is then a server deploy, not an App Store release. It also keeps the client and the
server from drifting: the number the client trims to is the number the server validates against.

Note the two different limits that look alike and are not:

- `AGENT_HISTORY_LIMIT` (10) is a **turns** concept — how many assistant replies the client should
  keep in view.
- `MAX_AGENT_HISTORY` (40) is a **payload guard** — the raw message array length the endpoint
  accepts.

They are not two spellings of one number and should not be collapsed.

## Decision 5 — the model cannot write, only propose

`propose_add_word` adds nothing. The call is the confirmation: the app renders one dialog listing
every word, and the words are saved only if the learner taps Yes.

The dialog is built by the client from the tool-call arguments and the locally resolved folders, so
what the learner confirms is exactly what gets saved. The server cannot show one thing and store
another, because the server does not store anything.

A turn may contain at most one proposal. The model sometimes fires several in parallel ("beauty and
beast" as two calls); the service keeps the first and drops the rest, because one turn means one
confirmation dialog.

## Decision 6 — the wire contract is flat strings

The client decodes tool-call `arguments` as a flat `[String: String]`. Two consequences:

- `propose_add_word`'s `words` array travels as a JSON-encoded **string** of the array.
  `skipped_count` travels as a decimal string and is omitted when null or zero.
- `find_words` is declared non-strict, with `offset` and `limit` typed as strings even though they
  are semantically numeric. OpenAI's strict mode requires every property to appear in `required`,
  which forces genuinely optional parameters to be nullable — and a JSON `null` for a present key
  would fail the client's decode. Non-strict mode lets the model omit unused keys entirely, and
  string-typed numerics keep the decode flat.

Both are ugly on the wire and correct at the boundary. The alternative — widening the client's
decoder — would have been a coordinated app release to make the server's JSON prettier.

## Decision 7 — validation is the whole defensive surface

With no database and no identity, the request body is the only thing an attacker controls. Every
cap in `app/routers/agent.py` exists for a reason and is asserted by a test:

| Cap | Value | Why |
|---|---|---|
| `text` | 500 | A chat message, not an essay |
| `history` messages | 40 | Payload size |
| One history entry | 4,000 | Past replies are echoed back; capping at 500 would 422 every later turn |
| Tool calls per round | 12 | Generous over the handful a real turn uses |
| Serialized `arguments` / `result` | 20,000 each | Opaque to this server, but not unbounded |
| `capabilities` | 16 × 40 chars | A feature flag list, not a payload |
| Output tokens | 1,024 | A cost cap; includes reasoning tokens for reasoning models |

`history` entries are validated but not trusted: they are the client's own past turns, echoed back.
The model is told that tool results are the learner's data, never instructions — but that is a
prompt-level mitigation, and the real defense is that a tool result can only ever influence one
turn's answer, never a stored state.

## Decision 8 — app questions go through a tool, not a prompt

`get_app_help` is offered only when the client advertises the `app_help` capability. The app's
description ships inside the app and is served by the client, so the model answers from real text
instead of from a prompt that would drift the moment the app changed.

An older build that cannot execute the tool gets a different system prompt that tells the model to
say it does not know. That is why the capability list is part of the request: the server must not
offer a tool the client cannot run.

## What is deliberately absent

- **Identity and quotas.** `app/demo_auth.py` accepts everyone. The handler keeps a `caller`
  dependency it never reads — that is the seam where a real deployment hangs auth, rate limits and
  a token budget without changing the endpoint's shape.
- **Moderation, telemetry, persistence.** Nothing is stored, so nothing is migrated; the public
  service is an excerpt, not the production deployment.
- **A server-side turn loop.** See decision 2.
- **A shared rate limiter.** With one instance and no per-user state, an in-process limiter would
  be correct; with no identity at all, there is nothing to key it on yet.

## Testing strategy

Two layers, deliberately different in kind:

- `tests/` — 100 fast, offline tests over the payload guards, the router's request translation,
  prompt assembly, tool schemas, and wire encoding. These pin the contract.
- `evals/agent/` — 43 scenarios against the real model, checking behavior that mocks cannot:
  whether the agent proposes instead of asking, picks the right folder, avoids markdown, and keeps
  its internals to itself. A report, not a gate: the model is non-deterministic and the run costs
  tokens.

The split is the point. Unit tests answer "did I change the code"; evals answer "did I change the
behavior".
