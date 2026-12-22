"""Build an index: fetch, chunk, link, embed, save."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .chunker import Chunk, ParsedFile, chunk_file, window_chunks
from .config import INDEX_VERSION, FetchLimits, cache_dir
from .embed import DEFAULT_MODEL, MAX_EMBED_CHUNKS, Embedder, embedding_text, load_embedder
from .fetch import FetchError, RepoRef, Snapshot, fetch, resolve_commit, split_lines
from .graph import build_edges
from .languages import language_of, role_of
from .store import SCHEMA, Store
from .textproc import index_text

log = logging.getLogger(__name__)
Progress = Callable[[str], None]
EMBED_SLICE = 256


def index_path(ref: RepoRef, commit: str) -> Path:
    return cache_dir() / "indexes" / f"{ref.owner}__{ref.name}__{commit}__v{INDEX_VERSION}.sqlite".lower()


def build_index(
    snapshot: Snapshot,
    path: Path,
    *,
    embedder: Embedder | None,
    limits: FetchLimits,
    chunking: str = "code",
    progress: Progress = lambda _: None,
) -> None:
    """Write a complete index to `path`, atomically. `chunking="lines"` is the eval baseline."""
    timings: dict[str, float] = {}
    clock = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        timings[name] = round(now - clock, 3)
        clock = now

    parsed: dict[str, ParsedFile] = {f.path: chunk_file(f.path, f.text) for f in snapshot.files}
    if chunking == "lines":
        for f in snapshot.files:
            parsed[f.path].chunks = window_chunks(f.path, f.text)
    chunks: list[Chunk] = [c for f in snapshot.files for c in parsed[f.path].chunks]
    if len(chunks) > limits.max_chunks:
        raise FetchError(f"The repo has {len(chunks):,} code chunks; the limit is {limits.max_chunks:,}.")
    if len(chunks) > MAX_EMBED_CHUNKS:
        log.info("%d chunks: too many to embed quickly, using keyword search only", len(chunks))
        embedder = None
    lap("chunk_s")
    edges = build_edges(parsed, {f.path: f.text for f in snapshot.files})
    lap("graph_s")
    vectors = _embed(chunks, embedder, progress) if embedder and chunks else None
    lap("embed_s")

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}.{time.monotonic_ns()}.partial")
    try:
        db = sqlite3.connect(partial)
        try:
            db.executescript(SCHEMA)
            ids: dict[str, int] = {}
            for i, f in enumerate(snapshot.files, 1):
                ids[f.path] = i
                row = (i, f.path, language_of(f.path), role_of(f.path), len(split_lines(f.text)), len(f.text))
                db.execute("INSERT INTO files VALUES (?,?,?,?,?,?,?)", (*row, f.text))
                db.executemany(
                    "INSERT INTO symbols VALUES (?,?,?,?,?,?)",
                    [(s.name, s.scope, s.kind, i, s.start_line, s.end_line) for s in parsed[f.path].symbols],
                )
            for i, c in enumerate(chunks, 1):
                db.execute(
                    "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?)",
                    (i, ids[c.path], c.kind, c.name, c.scope, c.start_line, c.end_line, c.text),
                )
                db.execute(
                    "INSERT INTO fts(rowid, path, symbol, body) VALUES (?,?,?,?)",
                    (i, index_text(c.path), index_text(c.symbol), index_text(c.text)),
                )
            db.executemany(
                "INSERT INTO edges VALUES (?,?,?,?)",
                [(ids[e.src], ids[e.dst], e.kind, e.weight) for e in edges],
            )
            if vectors is not None:
                db.execute("INSERT INTO vectors VALUES (1,?,?,?)", (*vectors.shape, vectors.tobytes()))
            lap("write_s")
            meta = {
                "owner": snapshot.ref.owner,
                "name": snapshot.ref.name,
                "commit": snapshot.commit,
                "skipped": dict(snapshot.skipped),
                "embedding_model": embedder.name if embedder else None,
                "chunking": chunking,
                "timings": timings,
                "counts": {"files": len(ids), "chunks": len(chunks), "edges": len(edges)},
                "index_cost_usd": 0.0,  # no paid API is used while indexing
            }
            db.executemany("INSERT INTO meta VALUES (?,?)", [(k, json.dumps(v)) for k, v in meta.items()])
            db.commit()
        finally:
            db.close()
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def _embed(chunks: list[Chunk], embedder: Embedder, progress: Progress) -> np.ndarray:
    """The slow step, so it reports how far it is."""
    parts = []
    for start in range(0, len(chunks), EMBED_SLICE):
        progress(f"Embedding code sections: {100 * start // len(chunks)}%")
        parts.append(embedder.documents([embedding_text(c) for c in chunks[start : start + EMBED_SLICE]]))
    return np.concatenate(parts)


def open_or_build(
    ref: RepoRef,
    *,
    commit: str | None = None,
    limits: FetchLimits | None = None,
    embedding_model: str | None = DEFAULT_MODEL,
    progress: Progress = lambda _: None,
    refresh: bool = False,
) -> tuple[Store, dict]:
    """Return an index for the repo and how it was obtained."""
    limits = limits or FetchLimits()
    started = time.perf_counter()
    progress("Checking the latest commit")
    commit = commit or resolve_commit(ref, limits)
    path = index_path(ref, commit)
    if path.exists() and not refresh:
        return Store(path), {"cached": True, "total_s": round(time.perf_counter() - started, 3)}

    progress("Downloading the repo")
    mark = time.perf_counter()
    snapshot = fetch(ref, commit, limits)
    fetch_s = round(time.perf_counter() - mark, 3)

    embedder: Embedder | None = None
    if embedding_model:
        progress("Loading the embedding model (downloads once)")
        try:
            embedder = load_embedder(embedding_model)
        except Exception as error:  # offline, disk full or a changed model hub: keyword search still works
            log.warning("Embedding model unavailable, using keyword search only: %s", type(error).__name__)
    progress(f"Indexing {len(snapshot.files):,} files")
    build_index(snapshot, path, embedder=embedder, limits=limits, progress=progress)
    total = round(time.perf_counter() - started, 3)
    return Store(path), {"cached": False, "fetch_s": fetch_s, "total_s": total}
