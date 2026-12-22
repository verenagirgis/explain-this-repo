"""Local embeddings. No API key, no per-repo cost, and repo text stays on this machine."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Protocol

import numpy as np

from .chunker import Chunk
from .config import cache_dir

log = logging.getLogger(__name__)

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
# 30 to 70 chunks per second on a laptop CPU, depending on load. Past this size indexing would take several
# minutes, and keyword search with structure priors is the next-best setup in the eval, so large repos use that.
MAX_EMBED_CHUNKS = 6_000
THREADS = min(8, os.cpu_count() or 1)  # more is no faster in our measurements and makes the machine sluggish
MAX_EMBED_CHARS = 2_000


class Embedder(Protocol):
    name: str

    def documents(self, texts: list[str]) -> np.ndarray: ...
    def query(self, text: str) -> np.ndarray: ...


def embedding_text(chunk: Chunk) -> str:
    """Prefix code with where it lives. A bare method body rarely says what it belongs to."""
    header = f"{chunk.path} {chunk.kind} {chunk.symbol}".strip()
    return f"{header}\n{chunk.text}"[:MAX_EMBED_CHARS]


def _unit(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


class FastEmbedder:
    def __init__(self, name: str) -> None:
        from fastembed import TextEmbedding

        self.name = name
        self._model = TextEmbedding(name, cache_dir=str(cache_dir() / "models"), threads=THREADS)

    def documents(self, texts: list[str]) -> np.ndarray:
        return _unit(np.array(list(self._model.embed(texts, batch_size=32))))

    def query(self, text: str) -> np.ndarray:
        return _unit(np.array(next(iter(self._model.query_embed(text)))))


@lru_cache(maxsize=4)
def load_embedder(name: str = DEFAULT_MODEL) -> Embedder:
    return FastEmbedder(name)
