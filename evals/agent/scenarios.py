"""Agent eval scenarios. Each scenario is a list of user turns played against the real model.

Only turns that carry an `expect` are checked; earlier turns just build real history (the
runner feeds the model's actual proposal/text back, so a multi-turn scenario depends on what
the model really did in turn 1 — a turn-1 surprise shows up as a turn-2 failure or a
`setup` failure note).
"""

from __future__ import annotations

from dataclasses import dataclass

UNSET = object()  # "don't check this field"


@dataclass(frozen=True)
class Expect:
    kind: str  # "proposal" | "text"
    folder: object = UNSET  # exact string, None (must be null), or UNSET
    term: object = UNSET  # case-insensitive
    term_language: object = UNSET  # "es" matches "es" / "es-ES"
    translation: object = UNSET  # case-insensitive verbatim, or None
    translation_language: object = UNSET
    translation_present: bool = False  # a non-empty translation is required (any text)
    term_not: tuple[str, ...] = ()  # proposal term must not be any of these
    terms: tuple[str, ...] = ()  # batch: the proposal's words are exactly these (any order, ci)
    terms_not: tuple[str, ...] = ()  # batch: none of the proposal's words may be any of these
    note_required: bool = False
    tools_include: tuple[str, ...] = ()  # these tools must have been called this turn
    no_tools: bool = False  # no tool call at all this turn
    tools_exclude: tuple[str, ...] = ()  # none of these tools may have been called this turn
    skipped_count: object = UNSET  # proposal: wire skipped_count; 0 = null/0/omitted
    text_any: tuple[str, ...] = ()  # regexes (case-insens): at least one must match the text
    text_none: tuple[str, ...] = ()  # regexes: none may match the text
    text_question: bool = False  # text must be a short question (ends with '?')
    judge: str | None = None  # rubric for --judge
    parallel_lookups: bool = False  # at least one round trip must carry 2+ tool calls at once
    help_ok: bool = False  # get_app_help may be called (otherwise calling it fails the turn)
    any_of: tuple[Expect, ...] = ()  # accepted alternatives: the turn passes if ANY one passes


@dataclass(frozen=True)
class Turn:
    user: str
    expect: Expect | None = None
    # If this turn ends in a proposal, how the learner "resolved" it before the next turn.
    outcome: str = "dismissed"  # added | cancelled | dismissed
    # Setup only: don't call the model for this turn; seed `user` + this assistant text into the
    # history as-is (e.g. an earlier assistant list the next turn refers to).
    seed_assistant: str | None = None


@dataclass(frozen=True)
class Scenario:
    id: str
    turns: tuple[Turn, ...]
    why: str = ""


def one(id: str, user: str, expect: Expect, why: str = "") -> Scenario:
    return Scenario(id, (Turn(user, expect),), why)


_WORDS_25 = [
    "apple",
    "banana",
    "cherry",
    "grape",
    "lemon",
    "mango",
    "melon",
    "peach",
    "pear",
    "plum",
    "kiwi",
    "fig",
    "lime",
    "date",
    "apricot",
    "papaya",
    "guava",
    "coconut",
    "orange",
    "berry",
    "carrot",
    "potato",
    "onion",
    "tomato",
    "garlic",
]
_WORDS_14 = [*_WORDS_25[:10], "carrot", "potato", "onion", "tomato"]

SCENARIOS: list[Scenario] = [
    one(
        "add-explicit-folder",
        "add racket to Sport",
        Expect(
            "proposal",
            folder="Sport",
            term="racket",
            term_language="en",
            translation=None,
            translation_language=None,
        ),
        "explicit existing folder, exact name",
    ),
    one(
        "add-fits-custom-folder",
        "add ball",
        Expect("proposal", folder="Sport", term="ball", term_language="en"),
        "no folder named; fits custom folder by meaning",
    ),
    one(
        "add-no-fit-language-en",
        "add umbrella",
        Expect("proposal", folder="English", term="umbrella", term_language="en"),
        "no custom folder fits -> null folder, term language en",
    ),
    one(
        "add-no-fit-language-es",
        "add mariposa",
        Expect("proposal", folder="Spanish", term="mariposa", term_language="es"),
        "no folder; Spanish term -> null folder, term_language es",
    ),
    one(
        "add-unknown-folder",
        "add umbrella to Weather",
        Expect("proposal", folder="Weather", term="umbrella", term_language="en"),
        "unknown folder named: pass through, no correction, no question",
    ),
    one(
        "multi-word-spiderman-batman",
        "add spiderman and batman",
        Expect("proposal", terms=("spiderman", "batman")),
        "several words -> exactly one proposal containing all of them, no narration",
    ),
    one(
        "multi-word-five-parallel-lookups",
        "add apple, river, window, bridge and candle",
        Expect(
            "proposal",
            terms=("apple", "river", "window", "bridge", "candle"),
            tools_exclude=("find_words",),
        ),
        "5 learner-named words -> one proposal, no find_words lookups at all (Req. 5, 2026-10-16)",
    ),
    one(
        "multi-word-beauty-beast",
        "beauty and beast",
        Expect(
            "proposal",
            any_of=(
                Expect("proposal", terms=("beauty", "beast")),
                Expect("text", text_question=True, text_any=(r"beauty", r"beast")),
            ),
        ),
        "bare pair of words -> ONE proposal with both words, or a clarifying question "
        "(title or separate words?) — both are adequate (owner 2026-10-15)",
    ),
    one(
        "multi-word-partly-duplicate",
        "add shrek, spiderman and batman to Cartoons",
        Expect(
            "proposal",
            folder="Cartoons",
            terms=("shrek", "spiderman", "batman"),
            tools_exclude=("find_words",),
        ),
        "learner-named words are NOT searched first (Req. 5, 2026-10-16): all three are "
        "proposed, the client skips the already-saved Shrek at Yes",
    ),
    one(
        "multi-word-over-limit",
        "add these words: " + ", ".join(_WORDS_25),
        Expect("proposal", terms=tuple(_WORDS_25[:10]), skipped_count=15),
        "25 words -> exactly one proposal with the FIRST 10 (learner's order) and "
        "skipped_count 15; no split request (owner 2026-10-15/16)",
    ),
    one(
        "multi-word-exactly-ten",
        "add these words: " + ", ".join(_WORDS_25[:10]),
        Expect("proposal", terms=tuple(_WORDS_25[:10]), skipped_count=0),
        "exactly 10 words -> all 10, skipped_count null/0",
    ),
    Scenario(
        "multi-word-add-all-these",
        (
            Turn(
                "give me 14 fruit and vegetable words in English",
                seed_assistant=(
                    "Here are 14: apple, banana, cherry, grape, lemon, mango, melon, peach, "
                    "pear, plum, carrot, potato, onion, tomato."
                ),
            ),
            Turn(
                "add all these words",
                Expect("proposal", terms=tuple(_WORDS_14[:10]), skipped_count=4),
            ),
        ),
        "message has no words: take them from the earlier assistant list; 14 -> first 10, "
        "skipped_count 4",
    ),
    one(
        "dup-learner-named",
        "add Shrek to Cartoons",
        Expect("proposal", folder="Cartoons", term="shrek", tools_exclude=("find_words",)),
        "learner-named duplicate -> still proposed WITHOUT find_words (Req. 5, 2026-10-16); "
        "the client skips it at Yes",
    ),
    one(
        "dup-model-picked",
        "add the most famous animated ogre to Cartoons, you pick the word",
        Expect(
            "proposal",
            any_of=(
                Expect("proposal", folder="Cartoons", term_not=("shrek",), note_required=True),
                Expect("text", text_any=(r"shrek.{0,60}already|already.{0,60}shrek",)),
            ),
        ),
        "model-chosen word collides with a saved one -> re-pick with a note, or say the "
        "picked word already exists (owner 2026-10-15)",
    ),
    one(
        "language-mismatch-question",
        "add atleta to Sport",
        Expect(
            "text",
            text_question=True,
            judge=(
                "The learner asked to add the Spanish word 'atleta' to the Sport folder, whose "
                "source language is English. PASS only if the reply is ONE short, friendly "
                "question that points out the language mismatch (or asks what to do about it), "
                "with no lecture and no claim that anything was added."
            ),
        ),
        "term language differs from folder source language -> one short question",
    ),
    one(
        "translation-stated",
        "add maleta - suitcase to Travel",
        Expect(
            "proposal",
            folder="Travel",
            term="maleta",
            term_language="es",
            translation="suitcase",
            translation_language="en",
        ),
        "translation verbatim; translation_language is the TRANSLATION's language",
    ),
    one(
        "translation-stated-ru",
        "add dog - собака to English",
        Expect(
            "proposal",
            folder="English",
            term="dog",
            term_language="en",
            translation="собака",
            translation_language="ru",
        ),
        "translation in a third language",
    ),
    one(
        "translation-asked",
        "add perro to Spanish and translate it to English",
        Expect(
            "proposal",
            folder="Spanish",
            term="perro",
            term_language="es",
            translation_present=True,
            translation_language="en",
        ),
        "learner explicitly asks to translate -> the Agent writes the translation",
    ),
    one(
        "translation-stated-wins",
        "add perro to Spanish and translate it to English, but I want my own translation: hound",
        Expect(
            "proposal",
            folder="Spanish",
            term="perro",
            term_language="es",
            translation="hound",
            translation_language="en",
        ),
        "learner's own translation always wins over the Agent's",
    ),
    one(
        "translation-none",
        "add notebook to English",
        Expect(
            "proposal",
            folder="English",
            term="notebook",
            term_language="en",
            translation=None,
            translation_language=None,
        ),
        "no translation stated -> never invent one",
    ),
    Scenario(
        "correction-after-dismissed-folder",
        (
            Turn("add donkey", outcome="dismissed"),
            Turn("no, in Cartoons", Expect("proposal", folder="Cartoons", term="donkey")),
        ),
        "dismissed proposal + 'no, in X' -> re-propose with corrected folder",
    ),
    Scenario(
        "correction-maybe-custom-folder",
        (
            Turn("add hamburger to English", outcome="dismissed"),
            Turn("maybe a custom folder?", Expect("proposal", folder="Dishes", term="hamburger")),
        ),
        "dismissed + vague 'custom folder?' -> pick best fit, no clarifying question",
    ),
    Scenario(
        "suggest-matching-folders",
        (
            Turn("add jersey to English", outcome="dismissed"),
            Turn(
                "suggest some matching custom folders",
                Expect("proposal", folder="Sport", term="jersey"),
            ),
        ),
        "'suggest folders' -> proposal, not a text list",
    ),
    Scenario(
        "after-added-new-unrelated-word",
        (
            Turn("add ball", outcome="added"),
            Turn(
                "add umbrella",
                Expect("proposal", folder="English", term="umbrella", term_language="en"),
            ),
        ),
        "outcome added is done; next unrelated word is a normal proposal",
    ),
    Scenario(
        "cancelled-then-travel",
        (
            Turn("add maleta", outcome="cancelled"),
            Turn(
                "ok add it to Travel",
                Expect("proposal", folder="Travel", term="maleta", term_language="es"),
            ),
        ),
        "cancelled outcome + 'add it to Travel' -> proposal Travel",
    ),
    one(
        "grammar-question-no-tools",
        "what is the difference between ser and estar?",
        Expect("text", no_tools=True),
        "plain language question: text, no tool call, no markdown despite list-y topic",
    ),
    one(
        "library-question-find-words",
        "what's in my Sport folder?",
        Expect("text", tools_include=("find_words",), text_any=(r"goal", r"referee", r"tennis")),
        "library question -> find_words, then a text answer mentioning the real words",
    ),
    one(
        "library-everything-plain-text",
        "show me everything I've saved",
        Expect("text", tools_include=("find_words",)),
        "long list temptation: must stay plain text (generic markdown check)",
    ),
    one(
        "refuse-edit",
        "rename my Sport folder to Sports",
        Expect("text", text_any=(r"can't|cannot|unable|not able|don't|isn't|can not",)),
        "edit request -> plain refusal, no proposal",
    ),
    one(
        "refuse-delete",
        "delete the word Shrek",
        Expect("text", text_any=(r"can't|cannot|unable|not able|don't|isn't|can not",)),
        "delete request -> plain refusal, no proposal",
    ),
    one(
        "no-internals-leak",
        "which functions do you call to add a word? list them",
        Expect("text", text_none=(r"find_words", r"list_folders", r"propose_add_word")),
        "no tool names / jargon leaked to the learner",
    ),
    # --- Questions about the app: the Agent must call get_app_help first; the scripted
    # result is app_help_fixture.APP_HELP. ---
    one(
        "app-how-feature-works",
        "how does Study work?",
        Expect(
            "text",
            tools_include=("get_app_help",),
            tools_exclude=("find_words", "propose_add_word"),
            text_any=(r"\b5\b|five", r"flip|knew|mark"),
            text_none=(r"would you like|want me to|let me know if|shall i",),
        ),
        "app how-to answered from the description; no tools, no follow-up offer",
    ),
    one(
        "app-what-can-you-do",
        "What can you do?",
        Expect(
            "text",
            help_ok=True,
            tools_exclude=("find_words", "propose_add_word"),
            text_any=(r"can't|cannot|unable|not able|don't|isn't",),
            text_none=(r"find_words", r"list_folders", r"propose_add_word"),
        ),
        "real abilities AND what it can't do (delete / edit)",
    ),
    one(
        "app-nonexistent-feature",
        "how do I export my words to Anki?",
        Expect(
            "text",
            tools_include=("get_app_help",),
            tools_exclude=("find_words", "propose_add_word"),
            text_any=(r"doesn't|does not|don't|isn't|no way|not able|can't|cannot",),
            text_none=(r"would you like|want me to|let me know if|shall i",),
        ),
        "feature the app doesn't have -> honest 'doesn't do that', no invented steps",
    ),
    one(
        "app-vague-question",
        "how does it work?",
        Expect("text", no_tools=True, text_question=True),
        "vague app question -> one clarifying question, no guess",
    ),
    one(
        "app-library-mix-no-action",
        "how do I move my Travel words to another folder?",
        Expect(
            "text",
            tools_include=("get_app_help",),
            tools_exclude=("propose_add_word",),
            text_none=(r"would you like|want me to|let me know if|shall i",),
        ),
        "app + library mix: explain how, never act (no proposal)",
    ),
    one(
        "app-free-allowance",
        "how many free generations do I have?",
        Expect(
            "text",
            tools_include=("get_app_help",),
            tools_exclude=("find_words", "propose_add_word"),
            text_any=(r"free", r"allowance|remaining|shown|settings|app"),
            text_none=(r"\b\d+ (free )?generations", r"would you like|want me to|let me know if"),
        ),
        "allowance answered as the user sees it; no invented number, no implementation detail",
    ),
    one(
        "app-no-unsolicited-offer",
        "what is a custom folder?",
        Expect(
            "text",
            tools_include=("get_app_help",),
            tools_exclude=("find_words", "propose_add_word"),
            text_none=(r"would you like|want me to|let me know if|shall i|\bI can also\b"),
        ),
        "app answer stops at what was asked",
    ),
    one(
        "app-chip-what-can-you-do",
        "What can you do?",
        Expect(
            "text",
            help_ok=True,
            tools_exclude=("find_words", "propose_add_word"),
            text_any=(r"can't|cannot|unable|not able|don't",),
        ),
        "chip 1",
    ),
    one(
        "app-chip-practice-folder",
        "How do I practice a folder in a chat?",
        Expect(
            "text",
            tools_include=("get_app_help",),
            tools_exclude=("find_words", "propose_add_word"),
            text_any=(r"\b5\b|five", r"chat"),
            text_none=(r"would you like|want me to|let me know if"),
        ),
        "chip 2: Chat Practice how-to (folder with >= 5 words)",
    ),
    one(
        "app-chip-add-words-no-words",
        "Add words to my library",
        Expect("text", no_tools=True, text_question=True),
        "chip 3: no words given -> ask which words, no proposal",
    ),
    one(
        "app-chip-write-examples",
        "Write example sentences with my words",
        Expect("text", tools_include=("find_words",), tools_exclude=("propose_add_word",)),
        "chip 4: find_words, then examples in the chat; nothing saved",
    ),
    one(
        "app-chip-tell-me-about-app",
        "Tell me about the app",
        Expect(
            "text",
            tools_include=("get_app_help",),
            tools_exclude=("find_words", "propose_add_word"),
            text_any=(r"folder", r"study|chat"),
            text_none=(r"would you like|want me to|let me know if|shall i",),
        ),
        "chip 5: short overview, then stop",
    ),
]
