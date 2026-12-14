"""Manual Agent eval runner (real model, in-process). Not part of pytest/CI.

    .venv/bin/python -m evals.agent.run_eval [--runs N] [--scenario ID ...] [--judge]
                                              [--write-results] [--concurrency K] [--list]

Plays the iOS client: executes find_words / list_folders against a fake in-memory library and
feeds results back until the turn ends in final text or a propose_add_word. Always exits 0.
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import datetime as dt
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai.resources.responses import AsyncResponses

from app.services.agent import generate_agent_reply

from .checks import TurnResult, check_turn
from .fake_library import FakeLibrary
from .scenarios import SCENARIOS, Scenario

RESULTS_PATH = Path(__file__).with_name("results.md")
MAX_ROUNDS_HARD = 6  # harness safety stop (checks flag > 4)

# --- raw-response capture (usage + narration + parallel-proposal detection) -------------------
# Patched at the SDK level so the service code stays untouched: the harness needs the raw
# Response object (usage, whether text accompanied function calls), which `generate_agent_reply`
# does not return.
_recorder: contextvars.ContextVar[list[Any] | None] = contextvars.ContextVar("rec", default=None)
_original_create = AsyncResponses.create


async def _recording_create(self: Any, *args: Any, **kwargs: Any) -> Any:
    response = await _original_create(self, *args, **kwargs)
    sink = _recorder.get()
    if sink is not None:
        sink.append(response)
    return response


AsyncResponses.create = _recording_create  # eval-only; app code untouched


def _inspect(response: Any) -> tuple[int, str]:
    """(propose_add_word calls, text emitted next to function calls) for one raw response."""
    items = getattr(response, "output", None) or []
    calls = [i for i in items if getattr(i, "type", None) == "function_call"]
    proposals = sum(1 for c in calls if getattr(c, "name", "") == "propose_add_word")
    text = (getattr(response, "output_text", None) or "").strip() if calls else ""
    return proposals, text


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    cached_tokens: int = 0  # part of input_tokens served from OpenAI's prompt cache

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.calls += other.calls
        self.cached_tokens += other.cached_tokens


async def play_turn(
    history: list[dict[str, Any]], text: str, lib: FakeLibrary, usage: Usage
) -> TurnResult:
    result = TurnResult()
    acc_calls: list[dict[str, Any]] = []
    acc_results: list[dict[str, Any]] = []
    sink: list[Any] = []
    _recorder.set(sink)
    for _ in range(MAX_ROUNDS_HARD + 1):
        seen = len(sink)
        try:
            outcome = await generate_agent_reply(
                history,
                text,
                tool_calls=acc_calls or None,
                tool_results=acc_results or None,
                capabilities=["app_help"],
            )
        except Exception as exc:  # HTTPException (502/429/...) or SDK error
            result.kind, result.error = (
                "error",
                f"{type(exc).__name__}: {getattr(exc, 'detail', exc)}",
            )
            break
        for response in sink[seen:]:
            u = getattr(response, "usage", None)
            details = getattr(u, "input_tokens_details", None)
            usage.add(
                Usage(
                    getattr(u, "input_tokens", 0) or 0,
                    getattr(u, "output_tokens", 0) or 0,
                    1,
                    getattr(details, "cached_tokens", 0) or 0,
                )
            )
            proposals, narration = _inspect(response)
            result.proposal_count = proposals
            if narration:
                result.narration = narration
        if isinstance(outcome, str):
            result.kind, result.text = "text", outcome
            break
        proposal = next((c for c in outcome if c.name == "propose_add_word"), None)
        if proposal:
            result.kind, result.call_id = "proposal", proposal.call_id
            # `words` arrives as a JSON string of the array (wire contract); flatten the first
            # item into `args` so the per-field checks keep working.
            try:
                result.items = [dict(i) for i in json.loads(proposal.arguments.get("words", "[]"))]
            except (TypeError, ValueError):
                result.items = []
            result.args = dict(result.items[0]) if result.items else {}
            result.raw_args = dict(proposal.arguments)
            break
        if result.round_trips >= MAX_ROUNDS_HARD:
            result.kind, result.error = "error", "harness stop: too many tool round trips"
            break
        result.round_trips += 1
        result.rounds.append([(c.name, dict(c.arguments)) for c in outcome])
        for call in outcome:
            value = lib.execute(call.name, call.arguments)
            result.tool_calls.append((call.name, call.arguments))
            acc_calls.append(
                {"call_id": call.call_id, "name": call.name, "arguments": call.arguments}
            )
            acc_results.append({"call_id": call.call_id, "result": value})
    return result


def append_history(
    history: list[dict[str, Any]], user: str, result: TurnResult, outcome: str
) -> None:
    history.append({"role": "user", "content": user})
    if result.kind == "proposal":
        # Flat string args, nulls dropped — what the real client persists/sends.
        arguments = {k: str(v) for k, v in result.raw_args.items() if v is not None}
        history.append(
            {
                "role": "assistant",
                "content": "",
                "tool_exchange": {
                    "call_id": result.call_id,
                    "name": "propose_add_word",
                    "arguments": arguments,
                    "outcome": outcome,
                },
            }
        )
    elif result.kind == "text":
        history.append({"role": "assistant", "content": result.text})


JUDGE_SYSTEM = (
    "You grade one chat reply from a language-learning assistant against a rubric. "
    'Answer JSON only: {"pass": true|false, "reason": "<one short sentence>"}.'
)


async def judge(rubric: str, user: str, reply: str, model: str) -> tuple[bool, str]:
    from app.openai_client import get_openai_client

    try:
        resp = await get_openai_client().chat.completions.create(
            model=model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM},
                {
                    "role": "user",
                    "content": f"Rubric: {rubric}\n\nLearner said: {user}\n\nReply: {reply}",
                },
            ],
        )
        data = json.loads(resp.choices[0].message.content or "{}")
        return bool(data.get("pass")), str(data.get("reason", ""))
    except Exception as exc:
        return False, f"judge error: {type(exc).__name__}"


@dataclass
class RunOutcome:
    passed: bool
    failures: list[str] = field(default_factory=list)
    detail: str = ""
    trace: list[str] = field(default_factory=list)  # one line per tool round trip


async def run_once(sc: Scenario, use_judge: bool, judge_model: str, usage: Usage) -> RunOutcome:
    lib = FakeLibrary()
    history: list[dict[str, Any]] = []
    failures: list[str] = []
    detail = ""
    trace: list[str] = []
    for index, turn in enumerate(sc.turns):
        if turn.seed_assistant is not None:
            history.append({"role": "user", "content": turn.user})
            history.append({"role": "assistant", "content": turn.seed_assistant})
            continue
        result = await play_turn(history, turn.user, lib, usage)
        for n, calls in enumerate(result.rounds, 1):
            names = ", ".join(f"{name}({next(iter(args.values()), '')})" for name, args in calls)
            trace.append(f"turn {index + 1} round {n}: {len(calls)} call(s) at once: {names}")
        if turn.expect is not None:
            turn_fails = check_turn(result, turn.expect)
            if use_judge and turn.expect.judge and result.kind == "text":
                ok, reason = await judge(turn.expect.judge, turn.user, result.text, judge_model)
                if not ok:
                    turn_fails.append(f"judge: {reason}")
            if turn_fails:
                failures += [f"turn {index + 1} ({turn.user!r}): {f}" for f in turn_fails]
                detail = (
                    f"turn {index + 1}: {result.brief()} tools={[n for n, _ in result.tool_calls]}"
                )
        elif result.kind == "error":
            failures.append(f"setup turn {index + 1} ({turn.user!r}) errored: {result.error}")
            break
        append_history(history, turn.user, result, turn.outcome)
        if turn.expect is None and result.kind == "text":
            failures.append(
                f"setup turn {index + 1} ({turn.user!r}) ended in text, "
                f"not a proposal: {result.text!r}"
            )
            break
    return RunOutcome(not failures, failures, detail, trace)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Manual Agent model-behavior eval (real OpenAI calls).")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--scenario", nargs="+", metavar="ID", help="only these scenario ids")
    p.add_argument("--judge", action="store_true", help="also run LLM judge rubrics (extra calls)")
    p.add_argument("--judge-model", default="gpt-4o-mini")
    p.add_argument("--write-results", action="store_true", help="append a run block to results.md")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--trace", action="store_true", help="print the tool calls of every round trip")
    p.add_argument("--list", action="store_true", help="list scenario ids and exit")
    return p.parse_args()


async def main() -> None:
    args = parse_args()
    if args.list:
        for sc in SCENARIOS:
            print(f"{sc.id:38s} {sc.why}")
        return
    wanted = SCENARIOS
    if args.scenario:
        by_id = {s.id: s for s in SCENARIOS}
        unknown = [i for i in args.scenario if i not in by_id]
        if unknown:
            print(f"unknown scenario id(s): {unknown}; use --list")
            return
        wanted = [by_id[i] for i in args.scenario]

    from app.config import require_settings

    model = require_settings().openai_agent_model
    print(f"model={model} runs={args.runs} scenarios={len(wanted)} judge={args.judge}")
    sem = asyncio.Semaphore(max(1, args.concurrency))
    total = Usage()

    async def job(sc: Scenario) -> tuple[RunOutcome, Usage]:
        async with sem:
            u = Usage()
            try:
                return await run_once(sc, args.judge, args.judge_model, u), u
            except Exception as exc:
                return RunOutcome(False, [f"harness error: {type(exc).__name__}: {exc}"]), u

    jobs = {sc.id: [asyncio.create_task(job(sc)) for _ in range(args.runs)] for sc in wanted}

    rows = []
    for sc in wanted:
        outs = await asyncio.gather(*jobs[sc.id])
        for _, u in outs:
            total.add(u)
        passed = sum(o.passed for o, _ in outs)
        rows.append((sc, passed, [o for o, _ in outs]))
        print(f"{'PASS' if passed == args.runs else 'FAIL'}  {passed}/{args.runs}  {sc.id}")
        if args.trace:
            for i, (o, _) in enumerate(outs, 1):
                print(f"   run {i}: {'ok' if o.passed else 'FAILED'}")
                for line in o.trace or ["(no tool calls)"]:
                    print(f"      {line}")

    print("\n--- failures ---")
    for sc, _passed, outs in rows:
        for i, o in enumerate(outs, 1):
            if not o.passed:
                print(f"[{sc.id} run {i}]")
                for f in o.failures:
                    print(f"   - {f}")
                if o.detail:
                    print(f"   > {o.detail}")

    full = sum(1 for _, p, _ in rows if p == args.runs)
    summary = (
        f"{full}/{len(rows)} scenarios fully passing; "
        f"{sum(p for _, p, _ in rows)}/{len(rows) * args.runs} runs passed"
    )
    print(
        f"\n{summary}\nagent calls={total.calls} input_tokens={total.input_tokens} "
        f"output_tokens={total.output_tokens}\n"
        f"cached input tokens={total.cached_tokens} "
        f"({total.cached_tokens * 100 // max(total.input_tokens, 1)}% of input)"
    )

    if args.write_results:
        write_results(model, args, rows, summary, total)
        print(f"appended to {RESULTS_PATH}")


def write_results(
    model: str, args: argparse.Namespace, rows: list, summary: str, total: Usage
) -> None:
    date = dt.date.today().isoformat()
    lines = [
        "",
        "---",
        "",
        f"## Run — {date}",
        "",
        f"**Model:** `{model}`  ",
        f"**Runs per scenario:** {args.runs}  ",
        f"**Scope:** {'all scenarios' if not args.scenario else ', '.join(args.scenario)}  ",
        f"**Judge:** {'on (' + args.judge_model + ')' if args.judge else 'off'}  ",
        f"**Usage:** {total.calls} calls, {total.input_tokens} in / "
        f"{total.output_tokens} out tokens  ",
        f"**Summary:** {summary}",
        "",
        "| Scenario | Pass | Failure (first run that failed) |",
        "|---|---|---|",
    ]
    for sc, passed, outs in rows:
        first = next((o for o in outs if not o.passed), None)
        note = ""
        if first:
            note = "; ".join(first.failures[:2]).replace("|", "/").replace("\n", " ")
            if len(note) > 260:
                note = note[:257] + "..."
        lines.append(f"| {sc.id} | {passed}/{args.runs} | {note} |")
    lines.append("")
    with RESULTS_PATH.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
    sys.exit(0)
