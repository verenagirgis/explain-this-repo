from __future__ import annotations

import pytest

from explain_this_repo.citations import Citation, Ledger, malformed, normalize, parse, permalink, problem, remove


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("See [shop/app.py:3-9].", [Citation("shop/app.py", 3, 9)]),
        ("One line [a.py:7].", [Citation("a.py", 7, 7)]),
        ("Ticks [`a.py:1-2`] and en dash [b.go:3\u20134]", [Citation("a.py", 1, 2), Citation("b.go", 3, 4)]),
        ("GitHub style [a.py:L3-L4]", [Citation("a.py", 3, 4)]),
        ("Route [app/[id]/page.tsx:5-6]", [Citation("app/[id]/page.tsx", 5, 6)]),
        ("Space [my docs/a b.md:1-2]", [Citation("my docs/a b.md", 1, 2)]),
        ("Twice [a.py:1-2] [a.py:1-2]", [Citation("a.py", 1, 2)]),
        ("Not citations: arr[1:2], [link](http://x.y:80), [TODO], [a.py]", []),
    ],
)
def test_parse(text, expected):
    assert parse(text) == expected


@pytest.mark.parametrize(
    ("citation", "reason"),
    [
        (Citation("shop/app.py", 1, 3), None),
        (Citation("shop/missing.py", 1, 3), "no such file"),
        (Citation("../../etc/passwd", 1, 1), "no such file"),
        (Citation("shop/app.py", 1, 900), "the file has lines"),
        (Citation("shop/app.py", 0, 2), "the file has lines"),
        (Citation("shop/app.py", 3, 1), "the file has lines"),
        (Citation("shop/app.py", 2, 5), "not opened"),
        (Citation("shop/auth.py", 1, 2), "not opened"),
    ],
)
def test_only_lines_that_were_shown_can_be_cited(store, citation, reason):
    ledger = Ledger()
    ledger.record("shop/app.py", 1, 4)
    found = problem(citation, store, ledger)
    assert found is None if reason is None else reason in found


def test_normalize_and_remove():
    assert normalize("x [`a.py:3`]") == "x [a.py:3-3]"
    assert remove("One [a.py:1-2]. Two [b.py:1-2].", {Citation("b.py", 1, 2)}) == "One [a.py:1-2]. Two."


def test_permalink_is_pinned_and_escaped():
    url = permalink("https://github.com/acme/shop", "a" * 40, Citation("app/[id]/a b#.py", 2, 3))
    assert url == f"https://github.com/acme/shop/blob/{'a' * 40}/app/%5Bid%5D/a%20b%23.py#L2-L3"
    assert "?plain=1#L1-L2" in permalink("https://x", "c", Citation("README.md", 1, 2))


def test_brackets_that_cannot_be_checked_are_reported():
    text = "Good [a.py:1-2]. Joined [a.py:1-2, b.py:3-4]. List [a.py:1-2,7]. Fine [see notes], [x](http://h.io:80)."
    assert malformed(text) == ["[a.py:1-2, b.py:3-4]", "[a.py:1-2,7]"]
