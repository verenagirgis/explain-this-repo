"""Retrieval strategies behind one interface, so the eval can compare them."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .config import cache_dir
from .embed import Embedder
from .store import ChunkRow, Store
from .textproc import identifiers, query_terms

log = logging.getLogger(__name__)

RRF_K = 60  # the constant from the original RRF paper; results barely move between 20 and 100
# Candidates taken from each ranker before fusion. Deep on purpose: tests and docs often outnumber the
# implementation, and the structure weights can only promote a source chunk that is still in the pool.
POOL = 200
FTS_WEIGHTS = (2.0, 4.0, 1.0)  # path, symbol, body
ROLE_WEIGHT = {"source": 1.0, "config": 0.7, "docs": 0.6, "example": 0.5, "test": 0.4}
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
RERANK_POOL = 25

_ROLE_WORDS = {
    "test": re.compile(r"\b(tests?|tested|testing|benchmarks?|fixtures?)\b", re.I),
    "docs": re.compile(r"\b(docs?|documentation|documented|readme|changelog|license)\b", re.I),
    "example": re.compile(r"\b(examples?|tutorials?|samples?|demos?)\b", re.I),
    "config": re.compile(r"\b(config files?|dependenc(?:y|ies)|ci|workflow|build|package\.json|go\.mod)\b", re.I),
}


@dataclass(frozen=True)
class Hit:
    chunk: ChunkRow
    score: float


Ranking = list[tuple[int, float]]  # chunk id, score; best first


def keyword(store: Store, query: str, limit: int = POOL) -> Ranking:
    terms = query_terms(query)
    if not terms:
        return []
    # Terms contain only letters, digits and underscores, so quoting makes them inert in FTS5 syntax.
    match = " OR ".join(f'"{t}"' for t in terms)
    rows = store.query(
        "SELECT rowid, bm25(fts, ?, ?, ?) AS s FROM fts WHERE fts MATCH ? ORDER BY s, rowid LIMIT ?",
        (*FTS_WEIGHTS, match, limit),
    )
    return [(row, -score) for row, score in rows]


def vector(store: Store, query: str, embedder: Embedder, limit: int = POOL) -> Ranking:
    matrix = store.vectors
    if matrix is None or not len(matrix):
        return []
    scores = matrix @ embedder.query(query)
    top = np.argsort(-scores, kind="stable")[:limit]
    return [(int(i) + 1, float(scores[i])) for i in top]


def fuse(rankings: list[Ranking], weights: list[float] | None = None) -> Ranking:
    """Reciprocal rank fusion. It uses ranks only, so BM25 and cosine scores need no calibration."""
    weights = weights or [1.0] * len(rankings)
    totals: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, (chunk_id, _) in enumerate(ranking, 1):
            totals[chunk_id] = totals.get(chunk_id, 0.0) + weight / (RRF_K + rank)
    return sorted(totals.items(), key=lambda item: (-item[1], item[0]))


def symbol_matches(store: Store, query: str) -> Ranking:
    """Chunks that define an identifier the question names outright."""
    found: list[tuple[int, float]] = []
    for name in identifiers(query):
        for s in store.symbols(name)[:10]:
            for chunk in store.chunks_covering(s.path, s.start_line):
                found.append((chunk, 1.0))
    return list(dict.fromkeys(found))


def with_structure(store: Store, query: str, ranking: Ranking) -> Ranking:
    """Prefer implementation over tests and docs, unless the question asks about those."""
    asked = {role for role, pattern in _ROLE_WORDS.items() if pattern.search(query)}
    adjusted = []
    for chunk_id, score in ranking:
        role = store.chunks[chunk_id].role
        adjusted.append((chunk_id, score * (1.0 if role in asked else ROLE_WEIGHT[role])))
    return sorted(adjusted, key=lambda item: (-item[1], item[0]))


Scorer = Callable[[str, list[str]], list[float]]


@lru_cache(maxsize=2)
def load_reranker(name: str = RERANK_MODEL) -> Scorer:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    model = TextCrossEncoder(name, cache_dir=str(cache_dir() / "models"))
    return lambda query, texts: [float(s) for s in model.rerank(query, texts)]


def rerank(store: Store, query: str, ranking: Ranking, scorer: Scorer) -> Ranking:
    head = ranking[:RERANK_POOL]
    texts = [f"{c.path} {c.symbol}\n{c.text}"[:1500] for c in (store.chunks[i] for i, _ in head)]
    scored = [(chunk_id, s) for (chunk_id, _), s in zip(head, scorer(query, texts), strict=True)]
    return sorted(scored, key=lambda item: (-item[1], item[0])) + ranking[RERANK_POOL:]


@dataclass(frozen=True)
class Strategy:
    keyword: bool = True
    vector: bool = False
    structure: bool = False
    rerank: bool = False


STRATEGIES = {
    "keyword": Strategy(),
    "vector": Strategy(keyword=False, vector=True),
    "hybrid": Strategy(vector=True),
    "keyword+structure": Strategy(structure=True),
    "hybrid+structure": Strategy(vector=True, structure=True),
    "hybrid+rerank": Strategy(vector=True, rerank=True),
    "hybrid+structure+rerank": Strategy(vector=True, structure=True, rerank=True),
}
DEFAULT_STRATEGY = "hybrid+structure"


class Retriever:
    def __init__(
        self,
        store: Store,
        embedder: Embedder | None,
        strategy: str = DEFAULT_STRATEGY,
        scorer: Scorer | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.strategy = STRATEGIES[strategy]
        self.scorer = scorer

    def search(self, query: str, limit: int = 8, path_prefix: str = "") -> list[Hit]:
        s = self.strategy
        pool = 1000 if path_prefix else POOL  # a filter applied after ranking needs a deeper pool
        rankings: list[Ranking] = []
        if s.keyword or self.embedder is None or self.store.vectors is None:
            rankings.append(keyword(self.store, query, pool))
        if s.vector and self.embedder is not None:
            rankings.append(vector(self.store, query, self.embedder, pool))
        if s.structure:
            rankings.append(symbol_matches(self.store, query))
        ranking = fuse(rankings)
        if s.structure:
            ranking = with_structure(self.store, query, ranking)
        if path_prefix:
            prefix = path_prefix.strip("/")
            chunks = self.store.chunks
            ranking = [r for r in ranking if (chunks[r[0]].path + "/").startswith(prefix + "/")]
        if s.rerank:
            ranking = rerank(self.store, query, ranking, self.scorer or load_reranker())
        return [Hit(self.store.chunks[i], score) for i, score in ranking[:limit]]
