# Agent evals (manual)

Model-behavior regression checks for the Agent (`app/services/agent.py`) against the **real** OpenAI
model. These catch what mocked unit tests cannot: prompt or model changes that make the Agent ask
instead of propose, narrate before a proposal, pick the wrong folder, leak markdown, and so on.

Run by hand. Not part of pytest/CI: nothing here is named `test_*`, and these call the real API.

## Run

From the repo root (uses `.env` / settings like the server; secrets are never printed):

```
.venv/bin/python -m evals.agent.run_eval --list
.venv/bin/python -m evals.agent.run_eval --scenario add-fits-custom-folder --runs 2
.venv/bin/python -m evals.agent.run_eval                      # all scenarios, 3 runs each
.venv/bin/python -m evals.agent.run_eval --runs 1 --write-results
.venv/bin/python -m evals.agent.run_eval --judge              # also run LLM-judge rubrics
```

Flags: `--runs N` (default 3), `--scenario ID ...`, `--judge` (+ `--judge-model`, default
`gpt-4o-mini`), `--write-results` (append a dated block to `results.md`), `--concurrency K`
(default 4), `--list`. Exit code is always 0: it is a report, not a gate.

## Cost

Real API calls with the configured `OPENAI_AGENT_MODEL`. One full pass (43 scenarios, 1 run) is about
55 model calls and roughly 200k input tokens (the system prompt is large) — a few cents. The default
3 runs is about 3x that. The judge adds a handful of tiny calls. Token counts are printed at the end.

## How it works

- `run_eval.py` plays the iOS client in-process: it calls `generate_agent_reply`, executes
  `find_words` / `list_folders` / `get_app_help` against `fake_library.py` (the app text is `app_help_fixture.py`, a copy of the app's AgentAppHelp.swift: keep in sync; requests send `capabilities: ["app_help"]`), and feeds `tool_calls` / `tool_results`
  back until the outcome is final text or a `propose_add_word` (a proposal ends the turn).
- Tool-result JSON mirrors the real client (`AgentFeature.toolResultWireValue` in the iOS app).
- Multi-turn: after a proposal the scenario's `outcome` (`added` / `cancelled` / `dismissed`) goes into
  history as a `tool_exchange` item; text replies go in as plain assistant turns. No app-written
  "Add ...?" / "Added ..." lines are ever sent.
- `scenarios.py`: scenarios and expectations. `checks.py`: deterministic checks (outcome kind, exactly
  one proposal, folder / term / languages / translation, note rules, plain text with no markdown or
  "propose", no text next to a tool call, <= 4 tool round trips, tool usage).
- `--judge` only applies to scenarios with a `judge` rubric (currently one).

## Reading results

Per scenario: `passed/runs`. A run passes only if every check of every checked turn passes. The model
is non-deterministic, so `2/3` means flaky, not necessarily broken: compare the rate before and after
a prompt/model change, and use `--runs 5+` on suspects. Failures print the offending arguments or text.
`results.md` keeps the history; add a note when a failure is a scenario problem rather than a regression.
Do not loosen a scenario just to turn it green.

## Limitations

- Fake library is small and fixed; real libraries are bigger (pagination / truncation is not exercised).
- Prior turns in a multi-turn scenario use what the model really did, so a turn-1 surprise cascades.
- A proposal turn that also calls other tools in parallel is reduced to the proposal by the server
  (as in production); narration is detected from the raw response.
- Pass/fail is only as good as the checks; the judge is optional and itself a model.
