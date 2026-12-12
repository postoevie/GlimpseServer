"""In-memory stand-in for the iOS client's library + tool executor.

Mirrors the wire shapes the real client sends back as `continuation.results[i].result`
(`toolResultWireValue` / `findResultWireValue` / `foldersResultWireValue` in the app's
AgentFeature.swift, matching semantics from AgentLibraryTool.swift):

  find_words hit   {"found": true, "items": [{word, meanings, folder, source_language?,
                    target_language?}], "total_count": int, "truncated": bool}
  find_words miss  {"found": false, "available_folders": [names]}   (unknown folder_name only)
  list_folders     {"folders": [names], "folder_details": [{name, source_language?}]}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .app_help_fixture import APP_HELP

MAX_LIMIT = 50
DEFAULT_LIMIT = 20


@dataclass(frozen=True)
class Word:
    word: str
    meanings: tuple[str, ...]
    source_language: str
    target_language: str
    custom_folder: str | None = None


LANGUAGE_FOLDERS: list[tuple[str, str]] = [("English", "en"), ("Spanish", "es")]
CUSTOM_FOLDERS: list[tuple[str, str]] = [
    ("Sport", "en"),
    ("Cartoons", "en"),
    ("Dishes", "en"),
    ("Travel", "es"),
]

WORDS: list[Word] = [
    Word("goal", ("meta",), "en", "es", "Sport"),
    Word("referee", ("arbitro",), "en", "es", "Sport"),
    Word("tennis", ("tenis",), "en", "es", "Sport"),
    Word("Shrek", ("an ogre",), "en", "es", "Cartoons"),
    Word("Tom and Jerry", ("a cat and a mouse",), "en", "es", "Cartoons"),
    Word("plate", ("plato",), "en", "es", "Dishes"),
    Word("spatula", ("espatula",), "en", "es", "Dishes"),
    Word("weather", ("tiempo",), "en", "es"),
    Word("aeropuerto", ("airport",), "es", "en", "Travel"),
    Word("billete", ("ticket",), "es", "en", "Travel"),
    Word("pasaporte", ("passport",), "es", "en", "Travel"),
    Word("hola", ("hello",), "es", "en"),
]


@dataclass
class FakeLibrary:
    words: list[Word] = field(default_factory=lambda: list(WORDS))

    def folder_names(self) -> list[str]:
        return [n for n, _ in LANGUAGE_FOLDERS] + [n for n, _ in CUSTOM_FOLDERS]

    def _folder_words(self, name: str) -> list[Word] | None:
        lowered = name.strip().lower()
        for custom, _ in CUSTOM_FOLDERS:  # custom first, then language (as the real client)
            if custom.lower() == lowered:
                return [w for w in self.words if w.custom_folder == custom]
        for lang_name, code in LANGUAGE_FOLDERS:
            if lang_name.lower() == lowered:
                return [w for w in self.words if w.source_language == code]
        return None

    @staticmethod
    def _display_folder(word: Word) -> str:
        if word.custom_folder:
            return word.custom_folder
        return dict((c, n) for n, c in LANGUAGE_FOLDERS)[word.source_language]

    def find_words(self, args: dict[str, Any]) -> dict[str, Any]:
        query = (args.get("query") or "").strip()
        folder_name = (args.get("folder_name") or "").strip()
        criterion = args.get("criterion") or ""
        try:
            offset = max(0, int(args.get("offset") or 0))
        except (TypeError, ValueError):
            offset = 0
        try:
            limit = min(max(1, int(args.get("limit") or DEFAULT_LIMIT)), MAX_LIMIT)
        except (TypeError, ValueError):
            limit = DEFAULT_LIMIT

        pool = self.words
        if folder_name:
            scoped = self._folder_words(folder_name)
            if scoped is None:
                return {"found": False, "available_folders": self.folder_names()}
            pool = scoped
        if query:
            q = query.lower()
            pool = [
                w for w in pool if q in w.word.lower() or any(q in m.lower() for m in w.meanings)
            ]
        if criterion == "unfilled_meaning":
            pool = [w for w in pool if not any(m.strip() for m in w.meanings)]

        page = pool[offset : offset + limit]
        items = [
            {
                "word": w.word,
                "meanings": list(w.meanings),
                "folder": self._display_folder(w),
                "source_language": w.source_language,
                "target_language": w.target_language,
            }
            for w in page
        ]
        return {
            "found": True,
            "items": items,
            "total_count": len(pool),
            "truncated": offset + limit < len(pool),
        }

    def list_folders(self) -> dict[str, Any]:
        details = [{"name": n, "source_language": c} for n, c in LANGUAGE_FOLDERS + CUSTOM_FOLDERS]
        return {"folders": [d["name"] for d in details], "folder_details": details}

    def execute(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "find_words":
            return self.find_words(args)
        if name == "list_folders":
            return self.list_folders()
        if name == "get_app_help":
            return {"help": APP_HELP}
        return {"error": "unknown_tool"}
