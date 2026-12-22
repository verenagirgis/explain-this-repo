"""Shared by the eval scripts: questions, pinned indexes and the hit rule."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from explain_this_repo.config import INDEX_VERSION, FetchLimits, cache_dir
from explain_this_repo.embed import load_embedder
from explain_this_repo.fetch import RepoRef, Snapshot, fetch, split_lines
from explain_this_repo.indexer import build_index
from explain_this_repo.store import Store

HERE = Path(__file__).parent
RESULTS = HERE / "results"


@dataclass(frozen=True)
class Gold:
    path: str
    start: int
    end: int
    anchor: str


@dataclass(frozen=True)
class Question:
    id: str
    split: str
    type: str
    question: str
    gold: tuple[Gold, ...]


@dataclass(frozen=True)
class RepoSet:
    key: str
    ref: RepoRef
    commit: str
    language: str
    questions: tuple[Question, ...]


def load_sets(only: list[str] | None = None) -> list[RepoSet]:
    sets = []
    for path in sorted((HERE / "questions").glob("*.json")):
        if only and path.stem not in only:
            continue
        data = json.loads(path.read_text())
        owner, name = data["repo"].split("/")
        questions = tuple(Question(**{**q, "gold": tuple(Gold(**g) for g in q["gold"])}) for q in data["questions"])
        sets.append(RepoSet(path.stem, RepoRef(owner, name), data["commit"], data["language"], questions))
    return sets


def overlaps(gold: Gold, path: str, start: int, end: int) -> bool:
    """A real overlap: at least half of the shorter of the two ranges.

    One shared line is not enough, and the rule is the same for every chunking style, so neither large
    windows nor small functions get an advantage.
    """
    if path != gold.path:
        return False
    shared = min(end, gold.end) - max(start, gold.start) + 1
    return shared >= min(end - start, gold.end - gold.start) / 2 + 0.5


_snapshots: dict[str, Snapshot] = {}


def eval_index(repo: RepoSet, *, chunking: str, embedding_model: str | None) -> Store:
    tag = (embedding_model or "none").split("/")[-1]
    path = cache_dir() / "evals" / f"{repo.key}_{repo.commit[:12]}_{chunking}_{tag}_v{INDEX_VERSION}.sqlite"
    if not path.exists():
        snapshot = _snapshots.get(repo.key) or fetch(repo.ref, repo.commit, FetchLimits())
        _snapshots[repo.key] = snapshot
        embedder = load_embedder(embedding_model) if embedding_model else None
        build_index(snapshot, path, embedder=embedder, limits=FetchLimits(), chunking=chunking)
    store = Store(path)
    check_anchors(repo, store)
    return store


def check_anchors(repo: RepoSet, store: Store) -> None:
    """Fail loudly if a label no longer points at the code it was written for."""
    for q in repo.questions:
        for g in q.gold:
            body = "\n".join(split_lines(store.text(g.path) or "")[g.start - 1 : g.end])
            if g.anchor not in body:
                raise SystemExit(f"{q.id}: {g.path}:{g.start}-{g.end} no longer contains {g.anchor!r}")
