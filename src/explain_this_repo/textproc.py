"""Tokenization for keyword search over code."""

from __future__ import annotations

import re

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]{2,}")
_PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")

STOPWORDS = frozenset(
    """a an and any are as at be by can could do does for from get gets happen happens has have how i if in
    into is it its me my new of on or repo repository should show that the their them there this to use used
    uses using was what when where which who why will with would you your code codebase file project add
    adding work works handled handle find explain implemented implement defined located""".split()
)


def subwords(word: str) -> list[str]:
    """`dispatchRequest` and `dispatch_request` both become ['dispatch', 'request']."""
    return [p.lower() for p in _PART.findall(word)]


def index_text(text: str) -> str:
    """Emit each identifier whole and in parts, so both exact and natural-language queries match."""
    out: list[str] = []
    for word in _WORD.findall(text):
        parts = subwords(word)
        out.append(word.lower())
        if len(parts) > 1:
            out.extend(parts)
    return " ".join(out)


def query_terms(query: str) -> list[str]:
    terms: list[str] = []
    for word in _WORD.findall(query):
        parts = subwords(word)
        for term in [word.lower(), *(parts if len(parts) > 1 else [])]:
            if term not in STOPWORDS and len(term) > 1:
                terms.append(term)
    return list(dict.fromkeys(terms))


def identifiers(query: str) -> list[str]:
    """Words that look like code: snake_case, camelCase, dotted, called or in backticks."""
    quoted = re.findall(r"`([^`]+)`", query)
    words = _WORD.findall(" ".join(quoted))
    for word in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*(?:\(\))?", query):
        core = word.removesuffix("()")
        if word.endswith("()") or "_" in core or re.search(r"[a-z][A-Z]", core) or "." in core.strip("."):
            words.extend(p for p in core.split(".") if p)
    return list(dict.fromkeys(words))
