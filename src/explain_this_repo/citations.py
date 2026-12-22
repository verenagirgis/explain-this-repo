"""`[path:start-end]` citations: parse them, and check them against what the model was shown."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import quote

from .store import Store

MAX_CITED_LINES = 80

# Paths may contain spaces and balanced brackets (Next.js routes look like `app/[id]/page.tsx`).
# The lookbehind keeps slices such as `items[1:2]` out.
_CITATION = re.compile(
    r"(?<![\w\]])\[`?((?:[^\[\]\n:`]|\[[^\[\]\n]*\])+):L?(\d{1,7})(?:\s?[-\u2013]\s?L?(\d{1,7}))?`?\]"
)


@dataclass(frozen=True)
class Citation:
    path: str
    start: int
    end: int

    def __str__(self) -> str:
        return f"[{self.path}:{self.start}-{self.end}]"


class Ledger:
    """Every line the model has been shown in this session."""

    def __init__(self) -> None:
        self._seen: dict[str, set[int]] = {}

    def record(self, path: str, start: int, end: int) -> None:
        self._seen.setdefault(path, set()).update(range(start, end + 1))

    def covers(self, c: Citation) -> bool:
        return self._seen.get(c.path, set()).issuperset(range(c.start, c.end + 1))


def _citation(match: re.Match) -> Citation:
    path, start, end = match.groups()
    return Citation(path.strip().removeprefix("./"), int(start), int(end or start))


def parse(text: str) -> list[Citation]:
    """Unique citations in order of appearance."""
    return list(dict.fromkeys(_citation(m) for m in _CITATION.finditer(text)))


def problem(c: Citation, store: Store, ledger: Ledger) -> str | None:
    """Why this citation can't be trusted, or None. The text goes back to the model."""
    file = store.files.get(c.path)
    if file is None:
        return f"{c}: no such file in the index"
    if not 1 <= c.start <= c.end <= file.lines:
        return f"{c}: the file has lines 1-{file.lines}"
    if c.end - c.start + 1 > MAX_CITED_LINES:
        return f"{c}: cite at most {MAX_CITED_LINES} lines; point to the lines that matter"
    if not ledger.covers(c):
        return f"{c}: you have not opened all of these lines in this session"
    return None


def malformed(text: str) -> list[str]:
    """Brackets that look like citations but can't be checked, such as `[a.py:1-2, b.py:3-4]`."""
    return re.findall(r"\[[^\[\]\n]*\.\w+:L?\d[^\[\]\n]*\](?!\()", _CITATION.sub("", text))


def normalize(text: str) -> str:
    """Rewrite every citation in the one form the UI links."""
    return _CITATION.sub(lambda m: str(_citation(m)), text)


def remove(text: str, bad: set[Citation]) -> str:
    text = _CITATION.sub(lambda m: "" if _citation(m) in bad else str(_citation(m)), text)
    return re.sub(r"[ \t]+([.,;:)]|$)", r"\1", text, flags=re.M)


def permalink(repo_url: str, commit: str, c: Citation) -> str:
    """A GitHub link pinned to the commit, so the lines stay correct after the repo changes."""
    plain = "?plain=1" if c.path.lower().endswith((".md", ".markdown", ".rst")) else ""
    return f"{repo_url}/blob/{commit}/{quote(c.path)}{plain}#L{c.start}-L{c.end}"
