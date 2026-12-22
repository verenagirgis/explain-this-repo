"""One SQLite file per repo and commit. Written once, then opened read-only."""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from .chunker import Symbol
from .fetch import split_lines
from .graph import Edge

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE files (
  id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, language TEXT NOT NULL, role TEXT NOT NULL,
  lines INTEGER NOT NULL, bytes INTEGER NOT NULL, text TEXT NOT NULL);
CREATE TABLE chunks (
  id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL REFERENCES files(id), kind TEXT NOT NULL,
  name TEXT NOT NULL, scope TEXT NOT NULL, start_line INTEGER NOT NULL, end_line INTEGER NOT NULL,
  text TEXT NOT NULL);
CREATE TABLE symbols (
  name TEXT NOT NULL, scope TEXT NOT NULL, kind TEXT NOT NULL, file_id INTEGER NOT NULL REFERENCES files(id),
  start_line INTEGER NOT NULL, end_line INTEGER NOT NULL);
CREATE INDEX symbols_name ON symbols(name);
CREATE TABLE edges (src INTEGER NOT NULL, dst INTEGER NOT NULL, kind TEXT NOT NULL, weight INTEGER NOT NULL);
CREATE TABLE vectors (id INTEGER PRIMARY KEY CHECK (id = 1), rows INTEGER, dim INTEGER, data BLOB);
CREATE VIRTUAL TABLE fts USING fts5(path, symbol, body, content='', tokenize='porter unicode61');
"""


@dataclass(frozen=True)
class FileRow:
    path: str
    language: str
    role: str
    lines: int
    bytes: int


@dataclass(frozen=True)
class ChunkRow:
    id: int
    path: str
    role: str
    kind: str
    name: str
    scope: str
    start_line: int
    end_line: int
    text: str

    @property
    def symbol(self) -> str:
        return ".".join(p for p in (self.scope, self.name) if p)


_CHUNK_SQL = """SELECT c.id, f.path, f.role, c.kind, c.name, c.scope, c.start_line, c.end_line, c.text
FROM chunks c JOIN files f ON f.id = c.file_id"""


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path
        # Read-only connection shared by server threads; the lock serializes statements.
        self._db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)
        self._lock = threading.Lock()

    def close(self) -> None:
        self._db.close()

    def query(self, sql: str, params: tuple | list = ()) -> list[tuple]:
        with self._lock:
            return self._db.execute(sql, params).fetchall()

    @cached_property
    def meta(self) -> dict:
        return {k: json.loads(v) for k, v in self.query("SELECT key, value FROM meta")}

    @cached_property
    def files(self) -> dict[str, FileRow]:
        rows = self.query("SELECT path, language, role, lines, bytes FROM files ORDER BY path")
        return {r[0]: FileRow(*r) for r in rows}

    def text(self, path: str) -> str | None:
        rows = self.query("SELECT text FROM files WHERE path = ?", (path,))
        return rows[0][0] if rows else None

    def lines(self, path: str) -> list[str]:
        return split_lines(self.text(path) or "")

    def texts(self) -> list[tuple[str, str, str]]:
        return self.query("SELECT path, role, text FROM files ORDER BY path")

    @cached_property
    def chunks(self) -> dict[int, ChunkRow]:
        return {r[0]: ChunkRow(*r) for r in self.query(_CHUNK_SQL + " ORDER BY c.id")}

    def chunks_covering(self, path: str, line: int) -> list[int]:
        rows = self.query(
            """SELECT c.id FROM chunks c JOIN files f ON f.id = c.file_id
               WHERE f.path = ? AND c.start_line <= ? AND c.end_line >= ?""",
            (path, line, line),
        )
        return [r[0] for r in rows]

    def symbols(self, name: str | None = None) -> list[Symbol]:
        sql = """SELECT s.name, s.scope, s.kind, f.path, s.start_line, s.end_line
                 FROM symbols s JOIN files f ON f.id = s.file_id"""
        if name is None:
            rows = self.query(sql + " ORDER BY f.path, s.start_line")
        else:
            rows = self.query(sql + " WHERE s.name = ? ORDER BY f.role = 'test', f.path", (name,))
        return [Symbol(*r) for r in rows]

    @cached_property
    def edges(self) -> list[Edge]:
        rows = self.query(
            """SELECT a.path, b.path, e.kind, e.weight FROM edges e
               JOIN files a ON a.id = e.src JOIN files b ON b.id = e.dst"""
        )
        return [Edge(*r) for r in rows]

    @cached_property
    def vectors(self) -> np.ndarray | None:
        """Unit-length rows; row i belongs to chunk id i + 1."""
        rows = self.query("SELECT rows, dim, data FROM vectors")
        if not rows:
            return None
        n, dim, data = rows[0]
        return np.frombuffer(data, dtype=np.float32).reshape(n, dim)
