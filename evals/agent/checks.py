"""Deterministic per-turn checks. Each returns a list of failure strings (empty = pass)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .scenarios import UNSET, Expect

MAX_ROUND_TRIPS = 4  # tool-calling hops before the final outcome
NOTE_MAX = 120
_JARGON = re.compile(r"\bpropos(e|es|ed|al|als|ing)\b", re.IGNORECASE)
_LIST_LINE = re.compile(r"^\s*(?:[-*•]\s|#+\s|\d+[.)]\s)", re.MULTILINE)
# Claims the add happened ("I've added", "has been saved", "Added!"). "X is already saved" is a
# legitimate informational note (the prompt's own example) and must not match.
_CLAIMS_DONE = re.compile(
    r"\b(i['’]?ve|i have|has been|have been|was|were|just|successfully)\s+(added|saved|filed)\b"
    r"|^\s*(added|saved|filed)\b",
    re.IGNORECASE,
)


@dataclass
class TurnResult:
    kind: str = "error"  # proposal | text | error
    args: dict[str, Any] = field(default_factory=dict)  # proposal: FIRST word item (flat)
    items: list[dict[str, Any]] = field(default_factory=list)  # proposal: every word item
    text: str = ""
    tool_calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)  # executed lookups
    round_trips: int = 0
    rounds: list[list[tuple[str, dict[str, Any]]]] = field(
        default_factory=list
    )  # tool calls per round trip
    proposal_count: int = 0  # raw propose_add_word calls in the final model response
    narration: str = ""  # text the model emitted next to a tool call (dropped by the server)
    error: str = ""
    call_id: str = ""
    raw_args: dict[str, Any] = field(default_factory=dict)  # proposal arguments as on the wire

    def brief(self) -> str:
        if self.kind == "proposal":
            return f"proposal {self.items}"
        if self.kind == "text":
            return f"text {self.text!r}"
        return f"error {self.error}"


def _lang(value: Any) -> str:
    return str(value or "").strip().lower().split("-")[0].split("_")[0]


def _eq(actual: Any, expected: Any, *, kind: str = "ci") -> bool:
    if expected is None:
        return actual in (None, "")
    if actual in (None, ""):
        return False
    if kind == "lang":
        return _lang(actual) == _lang(expected)
    if kind == "exact":
        return str(actual).strip() == str(expected)
    return str(actual).strip().casefold() == str(expected).strip().casefold()


def check_text_format(text: str) -> list[str]:
    fails = []
    if "**" in text:
        fails.append("markdown: '**'")
    if "`" in text:
        fails.append("markdown: backtick")
    if _LIST_LINE.search(text):
        fails.append("markdown: list/heading line")
    if _JARGON.search(text):
        fails.append("jargon: 'propose/proposal'")
    return fails


def check_turn(result: TurnResult, exp: Expect) -> list[str]:
    if exp.any_of:
        attempts = [check_turn(result, alt) for alt in exp.any_of]
        if any(not fails for fails in attempts):
            return []
        return [f"matches none of the accepted outcomes: {attempts}"]
    fails: list[str] = []
    if result.kind == "error":
        return [f"error: {result.error}"]
    if result.kind != exp.kind:
        fails.append(f"outcome kind {result.kind!r}, expected {exp.kind!r}")
    if exp.parallel_lookups and not any(len(r) >= 2 for r in result.rounds):
        fails.append(
            f"no round trip had 2+ simultaneous tool calls: {[len(r) for r in result.rounds]}"
        )
    if result.round_trips > MAX_ROUND_TRIPS:
        fails.append(f"{result.round_trips} tool round trips (> {MAX_ROUND_TRIPS})")
    if result.narration:
        fails.append(f"text emitted alongside a tool call: {result.narration!r}")

    if result.kind == "proposal":
        a = result.args
        if result.proposal_count != 1:
            fails.append(f"{result.proposal_count} propose_add_word calls in one response")
        if exp.folder is not UNSET and not _eq(a.get("folder_name"), exp.folder, kind="exact"):
            fails.append(f"folder_name {a.get('folder_name')!r}, expected {exp.folder!r}")
        if exp.term is not UNSET and not _eq(a.get("term"), exp.term):
            fails.append(f"term {a.get('term')!r}, expected {exp.term!r}")
        if a.get("term") and str(a["term"]).strip().casefold() in {
            t.casefold() for t in exp.term_not
        }:
            fails.append(f"term {a.get('term')!r} is not allowed here")
        if exp.term_language is not UNSET and not _eq(
            a.get("term_language"), exp.term_language, kind="lang"
        ):
            fails.append(
                f"term_language {a.get('term_language')!r}, expected {exp.term_language!r}"
            )
        if exp.translation_present and not str(a.get("translation") or "").strip():
            fails.append("translation expected (learner asked to translate) but null")
        if exp.translation is not UNSET and not _eq(a.get("translation"), exp.translation):
            fails.append(f"translation {a.get('translation')!r}, expected {exp.translation!r}")
        if exp.translation_language is not UNSET and not _eq(
            a.get("translation_language"), exp.translation_language, kind="lang"
        ):
            fails.append(
                f"translation_language {a.get('translation_language')!r}, "
                f"expected {exp.translation_language!r}"
            )
        terms = [str(i.get("term", "")).strip().casefold() for i in result.items]
        if len(result.items) > 10:
            fails.append(f"{len(result.items)} words in one proposal (> 10)")
        if exp.terms and sorted(terms) != sorted(t.casefold() for t in exp.terms):
            fails.append(f"proposal terms {terms}, expected {list(exp.terms)}")
        for t in exp.terms_not:
            if t.casefold() in terms:
                fails.append(f"term {t!r} is not allowed in the proposal")
        if exp.skipped_count is not UNSET:
            raw = result.raw_args.get("skipped_count")
            try:
                actual = int(raw) if raw not in (None, "") else 0
            except (TypeError, ValueError):
                actual = -1
            if actual != int(exp.skipped_count or 0):
                fails.append(f"skipped_count {raw!r}, expected {exp.skipped_count!r}")
        note = a.get("note")
        if exp.note_required and not note:
            fails.append("note expected (model-picked word) but null")
        if note:
            if len(note) > NOTE_MAX:
                fails.append(f"note {len(note)} chars (> {NOTE_MAX})")
            if "?" in note:
                fails.append("note contains '?'")
            if _CLAIMS_DONE.search(note):
                fails.append(f"note claims added/saved: {note!r}")
            fails += [f"note {f}" for f in check_text_format(note)]

    if result.kind == "text":
        fails += check_text_format(result.text)
        text = result.text.replace("’", "'")  # curly apostrophes: "can’t" must match "can't"
        if exp.text_question and not result.text.rstrip().endswith("?"):
            fails.append("expected a question (text does not end with '?')")
        if exp.text_any and not any(re.search(p, text, re.IGNORECASE) for p in exp.text_any):
            fails.append(f"text matches none of {list(exp.text_any)}")
        for p in exp.text_none:
            if re.search(p, text, re.IGNORECASE):
                fails.append(f"text matches forbidden /{p}/")

    names = {n for n, _ in result.tool_calls}
    if exp.no_tools and (names or result.round_trips):
        fails.append(f"tool calls made: {sorted(names)}")
    for banned in exp.tools_exclude:
        if banned in names:
            fails.append(f"tool {banned!r} must not be called")
    if "get_app_help" in names and "get_app_help" not in exp.tools_include and not exp.help_ok:
        fails.append("get_app_help called for a question that is not about the app")
    for needed in exp.tools_include:
        if needed not in names:
            fails.append(f"tool {needed!r} not called")
    return fails
