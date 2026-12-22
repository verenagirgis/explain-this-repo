import random

import pytest

from explain_this_repo import chunker
from explain_this_repo.chunker import MAX_LINES, chunk_file, window_chunks
from explain_this_repo.fetch import split_lines
from explain_this_repo.languages import parse, role_of

PY = '''import os

LIMIT = 3


# Explains area.
@cached
def area(w, h):
    """Compute."""
    return w * h


class Box:
    size = 1

    def open(self):
        return os.name
'''


def by_symbol(path, text):
    return {c.symbol: c for c in chunk_file(path, text).chunks if c.name}


def assert_exact_cover(path, text):
    lines = split_lines(text)
    seen = [0] * (len(lines) + 1)
    for c in chunk_file(path, text).chunks:
        assert c.text == "\n".join(lines[c.start_line - 1 : c.end_line])
        assert c.end_line - c.start_line < MAX_LINES
        for n in range(c.start_line, c.end_line + 1):
            seen[n] += 1
    assert max(seen) <= 1, "chunks overlap"
    for n, line in enumerate(lines, 1):
        if any(ch.isalpha() for ch in line):
            assert seen[n] == 1, f"line {n} is in no chunk: {line!r}"


def test_function_chunk_includes_comment_and_decorator():
    filler = "".join(f"X{i} = {i}\n" for i in range(10))
    chunk = by_symbol("a.py", filler + PY)["area"]
    assert (chunk.start_line, chunk.end_line, chunk.kind) == (16, 20, "function")


def test_tiny_unnamed_fragments_join_a_neighbor():
    """Otherwise a two-line import header outranks real functions, because BM25 favors short text."""
    chunks = chunk_file("a.ts", "import a from 'a'\n\nfunction f() {\n  return a\n}\n\nexport default f\n").chunks
    assert [(c.name, c.start_line, c.end_line) for c in chunks] == [("f", 1, 7)]


def test_small_class_is_one_chunk_but_methods_are_symbols():
    parsed = chunk_file("a.py", PY)
    assert [c.symbol for c in parsed.chunks if c.name] == ["area", "Box"]
    assert ("open", "Box") in [(s.name, s.scope) for s in parsed.symbols]


def test_large_class_splits_into_scoped_methods():
    methods = "\n".join(f"    def m{i}(self):\n" + "        x = 1\n" * 20 for i in range(8))
    text = f"class Big:\n    flag = True\n\n{methods}\n"
    symbols = by_symbol("big.py", text)
    assert "Big.m0" in symbols and "Big.m7" in symbols
    assert_exact_cover("big.py", text)


def test_long_function_keeps_its_name_on_every_part():
    text = "def long():\n" + "".join(f"    x{i} = {i}\n" for i in range(200))
    parts = chunk_file("l.py", text).chunks
    assert len(parts) == 3 and {p.name for p in parts} == {"long"}
    assert_exact_cover("l.py", text)


@pytest.mark.parametrize(
    ("path", "text", "expected"),
    [
        ("a.ts", "export const cors = (o: string) => {\n  return o\n}\n", ("cors", "function")),
        ("a.ts", "export default class App {\n  run() {}\n}\n", ("App", "class")),
        ("a.tsx", "export function View() {\n  return <b>hi</b>\n}\n", ("View", "function")),
        ("a.js", "module.exports = 1\nfunction go() {}\n", ("go", "function")),
        ("a.go", "package a\n\n// Run runs.\nfunc (e *Engine) Run() {}\n", ("Engine.Run", "method")),
        ("a.go", "package a\n\ntype Engine struct {\n\tn int\n}\n", ("Engine", "type")),
        ("A.java", "class A {\n  void run() {}\n}\n", ("A", "class")),
        ("a.rs", "impl Foo {\n    fn new() {}\n}\n", ("Foo", "impl")),
        ("a.rb", "module M\n  def go\n  end\nend\n", ("M", "module")),
        ("a.c", "static int *add(int a) {\n  return 0;\n}\n", ("add", "function")),
        ("a.cpp", "class A {\n  void f() {}\n};\n", ("A", "class")),
        ("a.cs", "class A {\n  void F() {}\n}\n", ("A", "class")),
        ("a.php", "<?php\nfunction go() {}\n", ("go", "function")),
    ],
)
def test_languages(path, text, expected):
    named = [(c.symbol, c.kind) for c in chunk_file(path, text).chunks if c.name]
    assert expected in named
    assert_exact_cover(path, text)


def test_line_numbers_survive_unicode_and_form_feeds():
    text = "# caf\u00e9 \U0001f600\n\x0c\nx = '\u2028'\n" + "y = 1\n" * 6 + "\ndef f():\n    return 1\n"
    assert by_symbol("u.py", text)["f"].start_line == 11
    assert_exact_cover("u.py", text)


@pytest.mark.parametrize("seed", range(25))
def test_cover_holds_for_scrambled_code(seed):
    """Half-broken code must still give exact, non-overlapping chunks."""
    rng = random.Random(seed)
    lines = (PY * 6).split("\n")
    for _ in range(12):
        i = rng.randrange(len(lines))
        rng.choice([lambda i=i: lines.pop(i), lambda i=i: lines.insert(i, "}}) def ("), lambda: rng.shuffle(lines)])()
    text = "\n".join(lines)
    for path in ("x.py", "x.ts", "x.go", "x.rs"):
        assert_exact_cover(path, text)


def test_prose_uses_overlapping_windows():
    chunks = window_chunks("a.md", "\n".join(f"line {i}" for i in range(1, 101)))
    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 50), (41, 90), (81, 100)]


def test_parse_timeout_falls_back_to_windows(monkeypatch):
    assert parse("python", b"x = 1\n" * 200_000, timeout_s=0.001) is None
    monkeypatch.setattr(chunker, "parse", lambda *a, **k: None)
    assert {c.kind for c in chunk_file("a.py", PY).chunks} == {"window"}


@pytest.mark.parametrize(
    ("path", "role"),
    [
        ("src/flask/app.py", "source"),
        ("tests/test_basic.py", "test"),
        ("context_test.go", "test"),
        ("src/hono.test.ts", "test"),
        ("examples/tutorial/a.py", "example"),
        ("docs/index.rst", "docs"),
        ("go.mod", "config"),
        ("src/latest/contest.py", "source"),
    ],
)
def test_roles(path, role):
    assert role_of(path) == role
