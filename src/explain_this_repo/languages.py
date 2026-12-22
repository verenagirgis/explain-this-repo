"""Per-language knowledge: grammars, which syntax nodes are definitions, and how imports look."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from pathlib import PurePosixPath

import tree_sitter_c
import tree_sitter_c_sharp
import tree_sitter_cpp
import tree_sitter_go
import tree_sitter_java
import tree_sitter_javascript
import tree_sitter_php
import tree_sitter_python
import tree_sitter_ruby
import tree_sitter_rust
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser, Tree


@dataclass(frozen=True)
class Spec:
    name: str
    grammar: Callable[[], object]
    definitions: dict[str, str]  # node type -> kind shown to users
    containers: frozenset[str] = frozenset()  # definitions whose members are definitions too
    wrappers: frozenset[str] = frozenset()  # nodes around a definition: `export`, decorators, templates
    imports: frozenset[str] = field(default_factory=frozenset)


_JS_DEFS = {
    "function_declaration": "function",
    "generator_function_declaration": "function",
    "class_declaration": "class",
    "method_definition": "method",
    "lexical_declaration": "variable",
    "variable_declaration": "variable",
    "public_field_definition": "field",
    "field_definition": "field",
}
_TS_DEFS = _JS_DEFS | {
    "abstract_class_declaration": "class",
    "interface_declaration": "interface",
    "type_alias_declaration": "type",
    "enum_declaration": "enum",
    "function_signature": "function",
    "internal_module": "namespace",
}
_JS_CONTAINERS = frozenset({"class_declaration", "abstract_class_declaration", "internal_module"})
_JS_IMPORTS = frozenset({"import_statement", "export_statement", "call_expression"})
_C_DEFS = {
    "function_definition": "function",
    "struct_specifier": "struct",
    "enum_specifier": "enum",
    "type_definition": "type",
}

SPECS = {
    "python": Spec(
        "python", tree_sitter_python.language,
        {"function_definition": "function", "class_definition": "class"},
        frozenset({"class_definition"}), frozenset({"decorated_definition"}),
        frozenset({"import_statement", "import_from_statement"}),
    ),
    "javascript": Spec(
        "javascript", tree_sitter_javascript.language, _JS_DEFS, _JS_CONTAINERS,
        frozenset({"export_statement"}), _JS_IMPORTS,
    ),
    "typescript": Spec(
        "typescript", tree_sitter_typescript.language_typescript, _TS_DEFS, _JS_CONTAINERS,
        frozenset({"export_statement", "ambient_declaration", "expression_statement"}), _JS_IMPORTS,
    ),
    "tsx": Spec(
        "tsx", tree_sitter_typescript.language_tsx, _TS_DEFS, _JS_CONTAINERS,
        frozenset({"export_statement", "ambient_declaration", "expression_statement"}), _JS_IMPORTS,
    ),
    "go": Spec(
        "go", tree_sitter_go.language,
        {"function_declaration": "function", "method_declaration": "method", "type_declaration": "type"},
        imports=frozenset({"import_spec"}),
    ),
    "java": Spec(
        "java", tree_sitter_java.language,
        {"class_declaration": "class", "interface_declaration": "interface", "enum_declaration": "enum",
         "record_declaration": "class", "method_declaration": "method", "constructor_declaration": "method"},
        frozenset({"class_declaration", "interface_declaration", "enum_declaration", "record_declaration"}),
        imports=frozenset({"import_declaration"}),
    ),
    "rust": Spec(
        "rust", tree_sitter_rust.language,
        {"function_item": "function", "struct_item": "struct", "enum_item": "enum", "trait_item": "trait",
         "impl_item": "impl", "mod_item": "module", "macro_definition": "macro", "type_item": "type"},
        frozenset({"impl_item", "trait_item", "mod_item"}),
        imports=frozenset({"use_declaration", "mod_item"}),
    ),
    "ruby": Spec(
        "ruby", tree_sitter_ruby.language,
        {"method": "method", "singleton_method": "method", "class": "class", "module": "module"},
        frozenset({"class", "module"}),
    ),
    "c": Spec("c", tree_sitter_c.language, _C_DEFS),
    "cpp": Spec(
        "cpp", tree_sitter_cpp.language,
        _C_DEFS | {"class_specifier": "class", "namespace_definition": "namespace"},
        frozenset({"class_specifier", "struct_specifier", "namespace_definition"}),
        frozenset({"template_declaration"}),
    ),
    "csharp": Spec(
        "csharp", tree_sitter_c_sharp.language,
        {"class_declaration": "class", "interface_declaration": "interface", "struct_declaration": "struct",
         "record_declaration": "class", "enum_declaration": "enum", "method_declaration": "method",
         "constructor_declaration": "method", "property_declaration": "field",
         "namespace_declaration": "namespace"},
        frozenset({"class_declaration", "interface_declaration", "struct_declaration", "record_declaration",
                   "namespace_declaration"}),
    ),
    "php": Spec(
        "php", tree_sitter_php.language_php,
        {"function_definition": "function", "class_declaration": "class", "interface_declaration": "interface",
         "trait_declaration": "trait", "enum_declaration": "enum", "method_declaration": "method"},
        frozenset({"class_declaration", "interface_declaration", "trait_declaration"}),
    ),
}  # fmt: skip

_EXTENSIONS = {
    ".py": "python", ".pyi": "python", ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript",
    ".cjs": "javascript", ".ts": "typescript", ".mts": "typescript", ".cts": "typescript", ".tsx": "tsx",
    ".go": "go", ".java": "java", ".rs": "rust", ".rb": "ruby", ".c": "c", ".h": "c", ".cc": "cpp",
    ".cpp": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp", ".cs": "csharp", ".php": "php",
}  # fmt: skip
_OTHER = {
    ".md": "markdown", ".mdx": "markdown", ".rst": "restructuredtext", ".txt": "text", ".json": "json",
    ".yml": "yaml", ".yaml": "yaml", ".toml": "toml", ".html": "html", ".css": "css", ".sh": "shell",
    ".sql": "sql", ".kt": "kotlin", ".swift": "swift", ".scala": "scala", ".lua": "lua",
}  # fmt: skip


def language_of(path: str) -> str:
    p = PurePosixPath(path)
    ext = p.suffix.lower()
    if p.name in {"Dockerfile", "Makefile"}:
        return p.name.lower()
    return _EXTENSIONS.get(ext) or _OTHER.get(ext) or "other"


def is_code(language: str) -> bool:
    return language in SPECS


@cache
def _grammar(language: str) -> Language:
    return Language(SPECS[language].grammar())


def parse(language: str, source: bytes, *, timeout_s: float) -> Tree | None:
    """Parse source, or return None if it takes longer than `timeout_s`.

    A new Parser each time, because tree-sitter parsers are bound to one thread. The source goes in through
    a read callback, because tree-sitter ignores the progress callback (our timeout) for plain bytes.
    """
    deadline = time.monotonic() + timeout_s
    try:
        return Parser(_grammar(language)).parse(
            lambda offset, _point: source[offset : offset + 65_536],
            progress_callback=lambda *_: time.monotonic() > deadline,
        )
    except ValueError:  # how tree-sitter reports a cancelled parse
        return None


_ROLE_TEST = re.compile(
    r"(^|/)(tests?|__tests__|spec|specs|testdata|fixtures|runtime-tests|benchmarks?)/"
    r"|(^|/)(test_[^/]*|conftest)\.py$|_test\.(go|py|rb|cc|cpp)$|\.(test|spec|bench)\.[cm]?[jt]sx?$"
    r"|(Test|Tests)\.(java|cs)$|_spec\.rb$"
)
_ROLE_EXAMPLE = re.compile(r"(^|/)(examples?|samples?|demos?|tutorials?)/")
_ROLE_DOCS = re.compile(r"(^|/)(docs?|documentation)/|\.(md|mdx|rst|txt)$|(^|/)(LICENSE|CHANGELOG|AUTHORS)")


def role_of(path: str) -> str:
    """Classify a file by its path: source, test, example, docs or config."""
    if _ROLE_TEST.search(path):
        return "test"
    if _ROLE_EXAMPLE.search(path):
        return "example"
    if _ROLE_DOCS.search(path):
        return "docs"
    return "source" if is_code(language_of(path)) else "config"


def text_of(node: Node) -> str:
    return node.text.decode("utf-8", "replace") if node.text else ""
