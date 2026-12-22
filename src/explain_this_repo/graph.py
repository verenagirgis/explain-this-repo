"""File-level dependency graph: resolved imports plus references to uniquely named symbols."""

from __future__ import annotations

import json
import posixpath
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .chunker import ParsedFile
from .languages import is_code, language_of

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")
_JS_EXTS = ("", ".ts", ".tsx", ".mts", ".js", ".jsx", ".mjs", ".cjs", "/index.ts", "/index.tsx", "/index.js")


@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    kind: str  # import | reference
    weight: int


class ImportResolver:
    """Maps import strings to files in the repo. Anything external resolves to nothing."""

    def __init__(self, texts: dict[str, str]) -> None:
        self.paths = set(texts)
        self.by_dir: dict[str, list[str]] = defaultdict(list)
        self.python: dict[str, str] = {}
        self.java: dict[str, str] = {}
        for path in sorted(texts):
            self.by_dir[posixpath.dirname(path)].append(path)
            if path.endswith(".py"):
                module = path[:-3].removesuffix("/__init__").replace("/", ".")
                self.python.setdefault(module, path)
                for root in ("src.", "lib."):  # src layout: importable name omits the root
                    if module.startswith(root):
                        self.python.setdefault(module[len(root) :], path)
            elif path.endswith(".java"):
                tail = re.split(r"(?:^|/)java/", path)[-1]
                self.java[tail[:-5].replace("/", ".")] = path
        self.go_modules = {
            m.group(1): posixpath.dirname(path)
            for path, text in texts.items()
            if posixpath.basename(path) == "go.mod" and (m := re.search(r"^module\s+(\S+)", text, re.M))
        }

        self.packages = dict(filter(None, (_package(p, t) for p, t in texts.items() if p.endswith("package.json"))))

    def resolve(self, path: str, raw: str) -> list[str]:
        language = language_of(path)
        if language == "python":
            return self._python(path, raw)
        if language in {"javascript", "typescript", "tsx"}:
            return self._js(path, raw)
        if language == "go":
            return self._go(raw)
        if language == "java":
            name = raw.removeprefix("import ").removeprefix("static ").rstrip("; ")
            return [self.java[name]] if name in self.java else []
        if language == "rust":
            return self._rust(path, raw)
        return []

    def _python(self, path: str, raw: str) -> list[str]:
        if m := re.match(r"from\s+(\.*)([\w.]*)\s+import\s+(.+)", raw):
            dots, module, names = m.groups()
            if dots:
                parts = posixpath.dirname(path).split("/") if posixpath.dirname(path) else []
                parts = parts[: len(parts) - (len(dots) - 1)] if len(dots) > 1 else parts
                module = ".".join([*parts, *([module] if module else [])])
            targets = []
            for name in re.findall(r"(\w+)(?:\s+as\s+\w+)?", names):
                targets.append(self.python.get(f"{module}.{name}") or self.python.get(module))
            return [t for t in dict.fromkeys(targets) if t]
        modules = [part.split(" as ")[0].strip() for part in raw.removeprefix("import ").split(",")]
        return [self.python[m] for m in modules if m in self.python]

    def _js(self, path: str, raw: str) -> list[str]:
        if not raw.startswith("."):
            return self._workspace(raw)
        base = posixpath.normpath(posixpath.join(posixpath.dirname(path), raw))
        return self._js_file(base)

    def _workspace(self, raw: str) -> list[str]:
        """An import by package name, when that package lives in this repo (common in monorepos)."""
        parts = raw.split("/")
        size = 2 if raw.startswith("@") else 1
        package = self.packages.get("/".join(parts[:size]))
        if package is None:
            return []
        root, exports = package
        sub = "/".join(parts[size:])
        target = _export_target(exports.get("./" + sub if sub else "."))
        # Packages export build output, which isn't in the repo. The source sits at the same path under src/.
        built = re.sub(r"^(\./)?(dist|build|lib|out)/", "src/", target) if target else ""
        for option in (target, built, f"src/{sub or 'index'}", sub or "index"):
            if option and (found := self._js_file(posixpath.normpath(posixpath.join(root, option)))):
                return found
        return []

    def _js_file(self, base: str) -> list[str]:
        stem = re.sub(r"\.[cm]?jsx?$", "", base)  # TypeScript imports `./x.js` for `./x.ts`
        for candidate in dict.fromkeys((base, stem)):
            for ext in _JS_EXTS:
                if candidate + ext in self.paths:
                    return [candidate + ext]
        return []

    def _go(self, raw: str) -> list[str]:
        for module, root in self.go_modules.items():
            if raw == module or raw.startswith(module + "/"):
                folder = posixpath.normpath(posixpath.join(root, raw[len(module) :].lstrip("/")))
                folder = "" if folder == "." else folder
                return [p for p in self.by_dir[folder] if p.endswith(".go") and not p.endswith("_test.go")]
        return []

    def _rust(self, path: str, raw: str) -> list[str]:
        folder, name = posixpath.split(path)
        if raw.startswith("mod "):
            here = folder if name in {"lib.rs", "main.rs", "mod.rs"} else path[:-3]
            options = [posixpath.join(here, f"{raw[4:]}{end}") for end in (".rs", "/mod.rs")]
            return [o for o in options if o in self.paths][:1]
        if m := re.search(r"crate::((?:\w+::)*\w+)", raw):
            root = path.split("src/")[0] + "src/"
            parts = m.group(1).split("::")
            for n in range(len(parts), 0, -1):
                for end in (".rs", "/mod.rs"):
                    if (candidate := root + "/".join(parts[:n]) + end) in self.paths:
                        return [candidate]
        return []


def _package(path: str, text: str) -> tuple[str, tuple[str, dict]] | None:
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("name"), str):
        return None
    exports = data.get("exports")
    if not isinstance(exports, dict):
        exports = {".": exports or data.get("module") or data.get("main")}
    return data["name"], (posixpath.dirname(path), exports)


def _export_target(entry: object) -> str:
    """The file behind a package.json export, which may be a string or nested conditions."""
    for _ in range(5):
        if isinstance(entry, str):
            return entry
        if not isinstance(entry, dict):
            return ""
        entry = entry.get("import") or entry.get("default") or entry.get("require")
    return ""


def build_edges(parsed: dict[str, ParsedFile], texts: dict[str, str]) -> list[Edge]:
    resolver = ImportResolver(texts)
    edges: Counter = Counter()
    for path, result in parsed.items():
        for raw in result.imports:
            for target in resolver.resolve(path, raw):
                if target != path:
                    edges[path, target, "import"] += 1

    # A name defined in exactly one file is an unambiguous link to that file. Names defined in several
    # places are skipped: guessing would put false arrows in the diagram.
    owners: dict[str, set[str]] = defaultdict(set)
    for path, result in parsed.items():
        for symbol in result.symbols:
            owners[symbol.name].add(path)
    unique = {name: next(iter(paths)) for name, paths in owners.items() if len(paths) == 1 and len(name) > 3}
    for path in parsed:
        if not is_code(language_of(path)):
            continue
        family = _family(path)
        for name in set(_IDENT.findall(texts[path])):
            target = unique.get(name)
            if target and target != path and _family(target) == family:
                edges[path, target, "reference"] += 1
    return [Edge(s, d, k, w) for (s, d, k), w in sorted(edges.items())]


# Imports of these languages are resolved to files, so a shared name without an import proves nothing...
_IMPORTS_RESOLVED = {"python", "javascript", "typescript", "tsx", "go", "java", "rust"}
# ...except inside one Go or Java package, where files use each other without importing.
_PACKAGE_SCOPED = {"go", "java"}


def is_dependency(edge: Edge) -> bool:
    """Whether an edge is strong enough to be drawn as an arrow."""
    language = language_of(edge.src)
    if edge.kind == "import" or language not in _IMPORTS_RESOLVED:
        return True
    return language in _PACKAGE_SCOPED and posixpath.dirname(edge.src) == posixpath.dirname(edge.dst)


def _family(path: str) -> str:
    language = language_of(path)
    if language in {"javascript", "typescript", "tsx"}:
        return "js"
    return "c" if language in {"c", "cpp"} else language
