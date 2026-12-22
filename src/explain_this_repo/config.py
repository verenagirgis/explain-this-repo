"""Limits, model settings and prices. Everything tunable lives here."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Bump when chunking, schema or embedding input changes, so old indexes are rebuilt.
INDEX_VERSION = 3


@dataclass(frozen=True)
class FetchLimits:
    clone_timeout_s: float = 90
    resolve_timeout_s: float = 20
    max_clone_bytes: int = 300 * 1024 * 1024
    max_files: int = 8_000
    max_file_bytes: int = 400_000
    max_total_bytes: int = 40 * 1024 * 1024
    max_chunks: int = 40_000


@dataclass(frozen=True)
class AgentLimits:
    max_turns: int = 14
    max_cost_usd: float = 0.50
    max_seconds: float = 180
    max_tokens_per_turn: int = 8_000


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    output: float
    cache_write: float
    cache_read: float


# https://platform.claude.com/docs/en/about-claude/pricing (checked 2026-12-22)
PRICES = {
    "claude-opus-5-6": Price(4.00, 20.00, 5.00, 0.20),
    "claude-sonnet-5-6": Price(2.00, 10.00, 2.50, 0.10),
}
# Unknown models are billed at the highest rates we know of, so limits stay safe.
FALLBACK_PRICE = Price(10.00, 50.00, 12.50, 1.00)

JUDGE_MODEL = "claude-sonnet-5-6"


def answer_model() -> str:
    return os.environ.get("EXPLAIN_MODEL") or "claude-opus-5-6"


def cache_dir() -> Path:
    raw = os.environ.get("EXPLAIN_CACHE_DIR") or "~/.cache/explain-this-repo"
    return Path(raw).expanduser()
