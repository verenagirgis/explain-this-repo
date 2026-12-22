"""What the web server and the CLI share: open an index, map it, ask about it."""

from __future__ import annotations

import json
import os
import re
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

from .agent import Agent, Answer, OnStep
from .config import INDEX_VERSION, answer_model, cache_dir
from .embed import load_embedder
from .fetch import FetchError, RepoRef, parse_repo_url
from .indexer import index_path, open_or_build
from .llm import LLMError, make_client
from .repomap import RepoMap, build_map
from .retrieval import Retriever
from .store import Store

MAP_VERSION = 1
OPEN_STORES = 8
NO_KEY = "Set ANTHROPIC_API_KEY in the .env file (see .env.example) and restart to ask questions."
_REPO_ID = re.compile(r"([A-Za-z0-9-]{1,39})/([A-Za-z0-9._-]{1,100})@([0-9a-f]{40})")


class Service:
    def __init__(self, client: Any | None = None, *, find_client: bool = True) -> None:
        self.client = client or (make_client() if find_client else None)
        self._stores: OrderedDict[str, Store] = OrderedDict()
        self._lock = threading.Lock()
        self._indexing = threading.Lock()

    def index(self, url: str, progress: Callable[[str], None] = lambda _: None, *, refresh: bool = False) -> dict:
        ref = parse_repo_url(url)
        if self._indexing.locked():
            progress("Waiting for another repo to finish")
        with self._indexing:  # one at a time: cloning and embedding are heavy
            store, how = open_or_build(ref, progress=progress, refresh=refresh)
        repo_id = f"{store.meta['owner']}/{store.meta['name']}@{store.meta['commit']}"
        self._keep(repo_id, store)
        return self.stats(store) | {"id": repo_id, **how}

    @staticmethod
    def stats(store: Store) -> dict:
        meta = store.meta
        languages: dict[str, int] = {}
        for f in store.files.values():
            if f.role == "source":
                languages[f.language] = languages.get(f.language, 0) + f.lines
        return {
            "owner": meta["owner"],
            "name": meta["name"],
            "commit": meta["commit"],
            "counts": meta["counts"],
            "skipped": meta["skipped"],
            "timings": meta["timings"],
            "index_cost_usd": meta["index_cost_usd"],
            "search": "hybrid" if meta["embedding_model"] else "keyword",
            "languages": sorted(languages, key=lambda k: -languages[k])[:4],
        }

    def _keep(self, repo_id: str, store: Store) -> None:
        with self._lock:
            self._stores[repo_id] = store
            self._stores.move_to_end(repo_id)
            while len(self._stores) > OPEN_STORES:
                self._stores.popitem(last=False)  # closed when the last request using it lets go

    def store(self, repo_id: str) -> Store:
        with self._lock:
            if repo_id in self._stores:
                self._stores.move_to_end(repo_id)
                return self._stores[repo_id]
        match = _REPO_ID.fullmatch(repo_id)
        path = index_path(RepoRef(match[1], match[2]), match[3]) if match else None
        if path is None or not path.exists():
            raise FetchError("This repo isn't indexed. Load it again.")
        store = Store(path)
        self._keep(repo_id, store)
        return store

    def map(self, repo_id: str, *, refresh: bool = False) -> dict:
        """The map for a commit never changes, so a paid one is made once per model."""
        store, model = self.store(repo_id), answer_model()
        name = re.sub(r"[^\w.-]", "_", f"{repo_id}__{model}__v{INDEX_VERSION}.{MAP_VERSION}.json".lower())
        path = cache_dir() / "maps" / name
        if self.client and path.exists() and not refresh:
            return json.loads(path.read_text()) | {"cached": True}
        result: RepoMap = build_map(store, self.client, model=model)
        data = result.to_dict()
        if result.source == "model":
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.partial")
            partial.write_text(json.dumps(data))
            os.replace(partial, path)
        return data | {"cached": False}

    def ask(
        self,
        repo_id: str,
        question: str,
        history: list[tuple[str, str]] | None = None,
        on_step: OnStep = lambda _: None,
    ) -> Answer:
        if self.client is None:
            raise LLMError(NO_KEY)
        store = self.store(repo_id)
        embedding = store.meta["embedding_model"]
        try:
            embedder = load_embedder(embedding) if embedding else None
        except Exception:  # the model cache was deleted while offline; keyword search still works
            embedder = None
        return Agent(store, Retriever(store, embedder), self.client).ask(question, history, on_step)

    def lines(self, repo_id: str, path: str, start: int, end: int, context: int = 8) -> dict:
        store = self.store(repo_id)
        file = store.files.get(path)
        if file is None or not 1 <= start <= end <= file.lines:
            raise FetchError("Those lines are not in the index.")
        first, last = max(1, start - context), min(file.lines, end + context, start + 400)
        return {"path": path, "first": first, "start": start, "end": end, "lines": store.lines(path)[first - 1 : last]}
