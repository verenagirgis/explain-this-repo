from __future__ import annotations

import json

import pytest

from explain_this_repo.chunker import chunk_file
from explain_this_repo.graph import Edge, ImportResolver, build_edges, is_dependency


def edges(files):
    parsed = {p: chunk_file(p, t) for p, t in files.items()}
    return {(e.src, e.dst, e.kind) for e in build_edges(parsed, files)}


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        (
            {"src/pkg/a.py": "from .b import thing\n", "src/pkg/b.py": "thing = 1\n"},
            ("src/pkg/a.py", "src/pkg/b.py"),
        ),
        ({"pkg/s/a.py": "from ..b import x\n", "pkg/b.py": "x = 1\n"}, ("pkg/s/a.py", "pkg/b.py")),
        ({"t.py": "import pkg.b as q\n", "src/pkg/b.py": "x = 1\n"}, ("t.py", "src/pkg/b.py")),
        (
            {"src/a.ts": "import { b } from './b'\n", "src/b.ts": "export const b = 1\n"},
            ("src/a.ts", "src/b.ts"),
        ),
        (
            {"src/a.ts": "export * from './b/index.js'\n", "src/b/index.ts": "1\n"},
            ("src/a.ts", "src/b/index.ts"),
        ),
        ({"a.js": "const b = require('./lib')\n", "lib/index.js": "1\n"}, ("a.js", "lib/index.js")),
        (
            {
                "go.mod": "module ex.com/m\n",
                "a.go": 'package m\nimport "ex.com/m/b"\n',
                "b/b.go": "package b\n",
            },
            ("a.go", "b/b.go"),
        ),
        ({"src/lib.rs": "mod util;\n", "src/util.rs": "fn a() {}\n"}, ("src/lib.rs", "src/util.rs")),
        ({"src/a.rs": "use crate::util::x;\n", "src/util.rs": "fn x() {}\n"}, ("src/a.rs", "src/util.rs")),
        (
            {"src/main/java/c/A.java": "import c.B;\nclass A {}\n", "src/main/java/c/B.java": "class B {}\n"},
            ("src/main/java/c/A.java", "src/main/java/c/B.java"),
        ),
    ],
)
def test_import_resolution(files, expected):
    assert (*expected, "import") in edges(files)


def test_external_imports_resolve_to_nothing():
    assert edges({"a.py": "import os\nfrom flask import Flask\n"}) == set()


def test_reference_edges_need_an_unambiguous_name():
    files = {
        "a.go": "package m\nfunc main() { newTree(); handle() }\n",
        "b.go": "package m\nfunc newTree() {}\nfunc handle() {}\n",
        "c.go": "package m\nfunc handle() {}\n",
    }
    found = edges(files)
    assert ("a.go", "b.go", "reference") in found  # newTree is only in b.go
    assert ("a.go", "c.go", "reference") not in found  # handle is in two files


def test_a_shared_name_is_not_a_dependency_when_imports_are_known():
    assert is_dependency(Edge("a/x.py", "b/y.py", "import", 1))
    assert not is_dependency(Edge("a/x.py", "b/y.py", "reference", 9))
    assert is_dependency(Edge("gin.go", "context.go", "reference", 1))  # same Go package
    assert not is_dependency(Edge("render/json.go", "context.go", "reference", 9))
    assert is_dependency(Edge("a.rb", "b.rb", "reference", 1))  # Ruby imports are not resolved


def test_monorepo_packages_are_resolved_by_name():
    root = {"name": "hono", "exports": {".": {"default": "./dist/index.js"}, "./ws": {"import": "./dist/ws/index.js"}}}
    texts = {
        "package.json": json.dumps(root),
        "adapters/bun/package.json": json.dumps({"name": "@hono/bun", "main": "./dist/index.js"}),
        "broken/package.json": "[" * 5000,
        "src/index.ts": "", "src/ws/index.ts": "", "adapters/bun/src/index.ts": "",
    }  # fmt: skip
    resolver = ImportResolver(texts)
    assert resolver.resolve("adapters/bun/src/index.ts", "hono") == ["src/index.ts"]
    assert resolver.resolve("adapters/bun/src/index.ts", "hono/ws") == ["src/ws/index.ts"]
    assert resolver.resolve("src/index.ts", "@hono/bun") == ["adapters/bun/src/index.ts"]
    assert resolver.resolve("src/index.ts", "react") == []
