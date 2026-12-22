"""The agent's tools. All of them read the index: none can write, execute, or reach disk or network."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable

from .citations import Ledger
from .retrieval import Retriever
from .store import Store

SEARCH_RESULTS = 8
SEARCH_LINES = 60  # per result
OPEN_LINES = 250
DIR_ENTRIES = 200
REFERENCES = 40
MAX_LINE_CHARS = 400


def _schema(required: list[str], **properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


_STR = {"type": "string"}
_INT = {"type": "integer"}

TOOLS = [
    {
        "name": "search_code",
        "description": (
            "Search the repo by meaning and keywords. Returns the best matching code sections with line numbers. "
            "Works with natural language and with identifiers. If the first search misses, try the names the code "
            "would use. Use path_prefix to stay inside a folder."
        ),
        "input_schema": _schema(["query"], query=_STR, path_prefix=_STR),
    },
    {
        "name": "open_file",
        "description": (
            f"Read a file with line numbers, at most {OPEN_LINES} lines per call. Give start_line and end_line to "
            "read a section. Use it to see code around a search result before you rely on it."
        ),
        "input_schema": _schema(["path"], path=_STR, start_line=_INT, end_line=_INT),
    },
    {
        "name": "list_directory",
        "description": "List a folder: files with size and main definitions, and subfolders. Omit path for the root.",
        "input_schema": _schema([], path=_STR),
    },
    {
        "name": "find_references",
        "description": (
            "Find where a function, class or variable is defined and every line that mentions it. The match is on "
            "the exact name, not on types, so unrelated things with the same name also appear."
        ),
        "input_schema": _schema(["symbol"], symbol=_STR),
    },
    {
        "name": "submit_answer",
        "description": (
            "Give the final answer. Call it exactly once, alone, when you have the evidence. Every citation is "
            "checked. If one fails you get an error that says why: fix it and submit again."
        ),
        "input_schema": _schema(
            ["status", "answer"],
            status={"type": "string", "enum": ["answered", "not_found"]},
            answer={"type": "string", "description": "Markdown with citations such as [src/app.py:10-24]."},
        ),
    },
]


class ToolError(Exception):
    """Bad input from the model. The message tells it how to recover."""


class Toolbox:
    def __init__(self, store: Store, retriever: Retriever) -> None:
        self.store = store
        self.retriever = retriever
        self.ledger = Ledger()
        self.calls: Counter = Counter()

    def run(self, name: str, args: object) -> tuple[str, bool]:
        """Return (JSON text, is_error). JSON encoding keeps repo text from posing as message structure."""
        handlers: dict[str, Callable[[dict], dict]] = {
            "search_code": self._search,
            "open_file": self._open,
            "list_directory": self._list,
            "find_references": self._references,
        }
        try:
            if name not in handlers:
                raise ToolError(f"There is no tool named {name}.")
            if not isinstance(args, dict):
                raise ToolError("Tool input must be an object.")
            result = handlers[name](args)
        except ToolError as error:
            return json.dumps({"error": str(error)}), True
        self.calls[name] += 1
        return json.dumps(result, ensure_ascii=False), False

    @staticmethod
    def _text(args: dict, key: str, *, required: bool = True) -> str:
        value = args.get(key, "")
        if not isinstance(value, str) or (required and not value.strip()):
            raise ToolError(f"`{key}` must be a non-empty string.")
        return value.strip()[:500]

    def _path(self, args: dict, *, required: bool = True) -> str:
        path = self._text(args, "path", required=required).removeprefix("./").strip("/")
        return "" if path == "." else path

    def _show(self, path: str, start: int, end: int) -> str:
        """Numbered lines, recorded as seen. The only way code reaches the model."""
        lines = self.store.lines(path)[start - 1 : end]
        self.ledger.record(path, start, start + len(lines) - 1)
        return "\n".join(f"{n}\t{line[:MAX_LINE_CHARS]}" for n, line in enumerate(lines, start))

    def _search(self, args: dict) -> dict:
        query = self._text(args, "query")
        prefix = self._text(args, "path_prefix", required=False)
        hits = self.retriever.search(query, SEARCH_RESULTS, prefix)
        results = []
        for hit in hits:
            c = hit.chunk
            end = min(c.end_line, c.start_line + SEARCH_LINES - 1)
            item = {"path": c.path, "lines": f"{c.start_line}-{end}", "symbol": c.symbol}
            if end < c.end_line:
                item["note"] = f"cut; the section continues to line {c.end_line}"
            results.append(item | {"code": self._show(c.path, c.start_line, end)})
        return {"results": results} if results else {"results": [], "note": "Nothing matched."}

    def _open(self, args: dict) -> dict:
        path = self._path(args)
        file = self.store.files.get(path)
        if file is None:
            name = path.rsplit("/", 1)[-1]
            similar = [p for p in self.store.files if p.rsplit("/", 1)[-1] == name][:5]
            raise ToolError(f"No file {path!r} in the index." + (f" Did you mean: {similar}" if similar else ""))
        if file.lines == 0:
            return {"path": path, "total_lines": 0, "code": ""}
        start, end = args.get("start_line") or 1, args.get("end_line")
        if not isinstance(start, int) or not isinstance(end, int | None):
            raise ToolError("start_line and end_line must be integers.")
        end = min(end or file.lines, file.lines)
        if not 1 <= start <= end:
            raise ToolError(f"Invalid range. {path} has lines 1-{file.lines}.")
        last = min(end, start + OPEN_LINES - 1)
        result = {"path": path, "lines": f"{start}-{last}", "total_lines": file.lines}
        if last < end:
            result["note"] = f"cut at {OPEN_LINES} lines; call again from line {last + 1}"
        return result | {"code": self._show(path, start, last)}

    def _list(self, args: dict) -> dict:
        path = self._path(args, required=False)
        base = path + "/" if path else ""
        inside = [f for f in self.store.files.values() if f.path.startswith(base)]
        if not inside:
            raise ToolError(f"No folder {path!r} in the index.")
        folders: Counter = Counter()
        files = []
        for f in inside:
            head, _, rest = f.path[len(base) :].partition("/")
            if rest:
                folders[head + "/"] += 1
            else:
                files.append(f)
        names = self._main_symbols()
        entries: list[dict] = [{"name": n, "files": c} for n, c in sorted(folders.items())]
        for f in files:
            entries.append({"name": f.path[len(base) :], "lines": f.lines, "defines": names.get(f.path, [])[:6]})
        result: dict = {"path": path or ".", "entries": entries[:DIR_ENTRIES]}
        if len(entries) > DIR_ENTRIES:
            result["note"] = f"{len(entries) - DIR_ENTRIES} more entries not shown"
        return result

    def _main_symbols(self) -> dict[str, list[str]]:
        names: dict[str, list[str]] = {}
        for s in self.store.symbols():
            if not s.scope:
                names.setdefault(s.path, []).append(s.name)
        return names

    def _references(self, args: dict) -> dict:
        symbol = self._text(args, "symbol").removesuffix("()")
        name = re.split(r"\.|::|#", symbol)[-1]
        if not re.fullmatch(r"[A-Za-z_$][\w$]*", name):
            raise ToolError("`symbol` must be one identifier, such as create_order.")
        definitions = self.store.symbols(name)[:10]
        pattern = re.compile(rf"(?<![\w$]){re.escape(name)}(?![\w$])")
        order = {"source": 0, "config": 1, "example": 2, "docs": 3, "test": 4}
        found, total = [], 0
        for path, _, text in sorted(self.store.texts(), key=lambda row: (order[row[1]], row[0])):
            if name not in text:
                continue
            for n, line in enumerate(self.store.lines(path), 1):
                if pattern.search(line):
                    total += 1
                    if len(found) < REFERENCES:
                        found.append(
                            {"path": path, "line": n, "code": self._show(path, n, n).split("\t", 1)[1].strip()}
                        )
        result: dict = {
            "definitions": [
                {"path": s.path, "lines": f"{s.start_line}-{s.end_line}", "kind": s.kind} for s in definitions
            ],
            "mentions": found,
        }
        if total > len(found):
            result["note"] = f"{total} mentions in all; source files are listed first"
        return result
