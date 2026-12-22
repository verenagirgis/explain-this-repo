"""Split files into chunks that follow the code's own structure.

Invariants, checked by property tests:
- Code chunks never overlap, and every line with content is in exactly one of them.
  Fragments without a letter or digit, such as a lone closing brace, are dropped.
- `start_line` and `end_line` are 1-based, inclusive and exact in the original file.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from tree_sitter import Node

from .fetch import split_lines
from .languages import SPECS, Spec, language_of, parse, text_of

MAX_LINES = 80
MIN_LINES = 6  # unnamed fragments shorter than this join a neighbor
MAX_CHARS = 6_000
WINDOW_LINES = 50
WINDOW_OVERLAP = 10
PARSE_TIMEOUT_S = 5.0
_COMMENTS = {"comment", "line_comment", "block_comment", "attribute_item", "attribute_list"}
_FUNCTION_VALUES = {"arrow_function", "function_expression", "function", "generator_function", "class"}


@dataclass(frozen=True)
class Chunk:
    path: str
    start_line: int
    end_line: int
    text: str
    kind: str  # function, class, module, window, ...
    name: str = ""
    scope: str = ""

    @property
    def symbol(self) -> str:
        return ".".join(p for p in (self.scope, self.name) if p)


@dataclass(frozen=True)
class Symbol:
    name: str
    scope: str
    kind: str
    path: str
    start_line: int
    end_line: int


@dataclass
class ParsedFile:
    chunks: list[Chunk] = field(default_factory=list)
    symbols: list[Symbol] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _Definition:
    node: Node  # outermost node, including decorators and `export`
    inner: Node
    kind: str
    name: str
    scope: str = ""


def _declarator_name(node: Node) -> str:
    """C and C++ bury the name inside nested declarators."""
    current: Node | None = node.child_by_field_name("declarator")
    while current is not None:
        if current.type in {"identifier", "field_identifier", "qualified_identifier", "type_identifier"}:
            return text_of(current)
        current = current.child_by_field_name("declarator")
    return ""


def _go_receiver(node: Node) -> str:
    receiver = node.child_by_field_name("receiver")
    stack = [receiver] if receiver else []
    while stack:
        current = stack.pop()
        if current.type == "type_identifier":
            return text_of(current)
        stack.extend(reversed(current.children))
    return ""


def _definition(node: Node, spec: Spec) -> _Definition | None:
    """Return the definition this node holds, looking through exports and decorators."""
    inner = node
    while inner.type in spec.wrappers:
        found = next((c for c in inner.named_children if c.type in spec.definitions or c.type in spec.wrappers), None)
        if found is None:
            return None
        inner = found
    kind = spec.definitions.get(inner.type)
    if kind is None:
        return None
    scope = ""
    name_node = inner.child_by_field_name("name") or inner.child_by_field_name("property")
    name = text_of(name_node) if name_node else ""
    if kind in {"variable", "field"} and spec.name in {"javascript", "typescript", "tsx"}:
        # `const cors = (options) => {...}` is a function in all but syntax. `const x = 1` is not.
        holder = inner
        if kind == "variable":
            holder = next((c for c in inner.named_children if c.type == "variable_declarator"), None)
            if holder is None:
                return None
            target = holder.child_by_field_name("name")
            if target is None or target.type != "identifier":
                return None
            name = text_of(target)
        value = holder.child_by_field_name("value")
        multiline = node.end_point.row - node.start_point.row >= 3
        if value is None or not (value.type in _FUNCTION_VALUES or multiline):
            return None
        if value.type in _FUNCTION_VALUES:
            kind = "function" if kind == "variable" else "method"
    elif inner.type == "type_declaration":  # Go: `type Engine struct {...}`
        specs = [c for c in inner.named_children if c.type in {"type_spec", "type_alias"}]
        name = ", ".join(text_of(s.child_by_field_name("name")) for s in specs if s.child_by_field_name("name"))
    elif inner.type == "impl_item":
        type_node = inner.child_by_field_name("type")
        name = text_of(type_node) if type_node else ""
    elif spec.name == "go" and kind == "method":
        scope = _go_receiver(inner)
    elif not name:
        name = _declarator_name(inner)
    if not name:
        return None
    return _Definition(node, inner, kind, name[:200], scope)


class _FileChunker:
    def __init__(self, path: str, lines: list[str], spec: Spec) -> None:
        self.path = path
        self.lines = lines
        self.spec = spec
        self.out = ParsedFile()

    def emit(self, start: int, end: int, kind: str, name: str = "", scope: str = "") -> None:
        """Emit lines start..end, trimmed of blank edges and split if over budget."""
        while start <= end and not self.lines[start - 1].strip():
            start += 1
        while end >= start and not self.lines[end - 1].strip():
            end -= 1
        while start <= end:
            stop, size = start - 1, 0
            while stop < end and stop - start + 1 < MAX_LINES:
                size += len(self.lines[stop]) + 1
                if size > MAX_CHARS and stop >= start:
                    break
                stop += 1
            text = "\n".join(self.lines[start - 1 : stop])
            if any(ch.isalnum() for ch in text):  # a lone closing brace is not worth retrieving
                self.out.chunks.append(Chunk(self.path, start, stop, text, kind, name, scope))
            start = stop + 1

    def fits(self, start: int, end: int) -> bool:
        return end - start < MAX_LINES and sum(len(line) + 1 for line in self.lines[start - 1 : end]) <= MAX_CHARS

    def symbol(self, d: _Definition, scope: str) -> None:
        self.out.symbols.append(
            Symbol(d.name, scope, d.kind, self.path, d.node.start_point.row + 1, d.node.end_point.row + 1)
        )

    def member_symbols(self, container: _Definition, scope: str) -> None:
        for child in self._members(container):
            if d := _definition(child, self.spec):
                self.symbol(d, scope)
                if d.inner.type in self.spec.containers:
                    self.member_symbols(d, f"{scope}.{d.name}")

    @staticmethod
    def _members(container: _Definition) -> list[Node]:
        body = container.inner.child_by_field_name("body")
        return body.children if body else container.inner.children

    def walk(self, nodes: list[Node], start: int, end: int, scope: str, filler: str) -> None:
        """Chunk lines start..end, where `nodes` are the syntax nodes inside them."""
        cursor = start  # first line not yet emitted
        comment_start: int | None = None  # start of the comment block touching the next node
        previous_end = 0
        for node in nodes:
            first, last = node.start_point.row + 1, node.end_point.row + 1
            if node.type in _COMMENTS:
                if node.type == "line_comment" and node.end_point.column == 0:
                    last -= 1  # Rust doc comments include their newline
                if comment_start is None or first > previous_end + 1:
                    comment_start = first
                previous_end = last
                continue
            d = _definition(node, self.spec)
            if d is None:
                comment_start = None
                previous_end = last
                continue
            own_scope = d.scope or scope
            self.symbol(d, own_scope)
            if comment_start is not None and first <= previous_end + 1:
                first = comment_start
            comment_start, previous_end = None, last
            first, last = max(first, cursor), min(last, end)
            if first > last:
                continue  # shares its only line with the previous definition
            if first > cursor:
                self.emit(cursor, first - 1, filler, "", scope)
            is_container = d.inner.type in self.spec.containers
            inner_scope = f"{own_scope}.{d.name}" if own_scope else d.name
            if is_container and not self.fits(first, last):
                self.walk(self._members(d), first, last, inner_scope, d.kind)
            else:
                if is_container:
                    self.member_symbols(d, inner_scope)
                self.emit(first, last, d.kind, d.name, own_scope)
            cursor = last + 1
        if cursor <= end:
            self.emit(cursor, end, filler, "", scope)


def _absorb_fragments(chunks: list[Chunk], lines: list[str]) -> list[Chunk]:
    """Join tiny unnamed fragments to the chunk that follows them (or precedes, at the end).

    A two-line import header or a stray class attribute scores well in BM25 because it is short, and pushes
    real functions out of the results.
    """
    out: list[Chunk] = []

    def join(first: Chunk, second: Chunk, named: Chunk) -> Chunk | None:
        size = second.end_line - first.start_line + 1
        text = "\n".join(lines[first.start_line - 1 : second.end_line])
        if size > MAX_LINES or len(text) > MAX_CHARS:
            return None
        return replace(named, start_line=first.start_line, end_line=second.end_line, text=text)

    for chunk in chunks:
        if out and _is_fragment(out[-1]) and (merged := join(out[-1], chunk, chunk)):
            out[-1] = merged
        else:
            out.append(chunk)
    if len(out) > 1 and _is_fragment(out[-1]) and (merged := join(out[-2], out[-1], out[-2])):
        out[-2:] = [merged]
    return out


def _is_fragment(chunk: Chunk) -> bool:
    return not chunk.name and chunk.end_line - chunk.start_line + 1 < MIN_LINES


def _imports(root: Node, spec: Spec) -> list[str]:
    """Collect raw import targets. Resolution to files happens in graph.py."""
    found: list[str] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in spec.imports:
            if spec.name in {"javascript", "typescript", "tsx"}:
                source = node.child_by_field_name("source")
                if node.type == "call_expression":
                    function = node.child_by_field_name("function")
                    args = node.child_by_field_name("arguments")
                    if function and args and text_of(function) in {"require", "import"} and args.named_children:
                        source = args.named_children[0]
                if source and source.type == "string":
                    found.append(text_of(source).strip("'\""))
            elif spec.name == "go":
                if target := node.child_by_field_name("path"):
                    found.append(text_of(target).strip('"`'))
            elif spec.name == "rust" and node.type == "mod_item":
                if node.child_by_field_name("body") is None and (n := node.child_by_field_name("name")):
                    found.append("mod " + text_of(n))
            else:
                found.append(" ".join(text_of(node).split()))
        stack.extend(reversed(node.children))
    return list(dict.fromkeys(found))


def window_chunks(path: str, text: str, size: int = WINDOW_LINES, overlap: int = WINDOW_OVERLAP) -> list[Chunk]:
    """Overlapping line windows: the fallback for prose, and the baseline in the retrieval eval."""
    lines = split_lines(text)
    chunks = []
    for start in range(0, max(1, len(lines) - overlap), size - overlap):
        part = lines[start : start + size]
        body = "\n".join(part)
        if body.strip():
            chunks.append(Chunk(path, start + 1, start + len(part), body, "window"))
    return chunks


def chunk_file(path: str, text: str) -> ParsedFile:
    language = language_of(path)
    spec = SPECS.get(language)
    if spec is None:
        return ParsedFile(chunks=window_chunks(path, text))
    try:
        tree = parse(language, text.encode("utf-8"), timeout_s=PARSE_TIMEOUT_S)
    except (ValueError, RuntimeError):
        tree = None
    if tree is None:
        return ParsedFile(chunks=window_chunks(path, text))
    lines = split_lines(text)
    chunker = _FileChunker(path, lines, spec)
    chunker.walk(tree.root_node.children, 1, len(lines), "", "module")
    chunker.out.chunks = _absorb_fragments(chunker.out.chunks, lines)
    chunker.out.imports = _imports(tree.root_node, spec)
    return chunker.out
