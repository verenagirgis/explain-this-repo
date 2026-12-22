"""The scoring code decides what we believe, so it is tested too."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from test_agent import FakeClient, reply

sys.path.insert(0, str(Path(__file__).parent.parent / "evals"))
import answer_eval  # noqa: E402
from common import Gold, load_sets, overlaps  # noqa: E402

GOLD = Gold("a.py", 10, 29, "x")


@pytest.mark.parametrize(
    ("path", "start", "end", "hit"),
    [
        ("a.py", 10, 29, True),
        ("b.py", 10, 29, False),
        ("a.py", 29, 60, False),  # one shared line is not a hit
        ("a.py", 1, 200, True),
        ("a.py", 15, 18, True),
        ("a.py", 20, 60, True),
    ],
)
def test_overlap_rule(path, start, end, hit):
    assert overlaps(GOLD, path, start, end) is hit


def test_question_sets_are_complete():
    sets = load_sets()
    assert len({s.language for s in sets}) == 3
    for s in sets:
        assert len(s.commit) == 40 and len(s.questions) >= 15
        assert len({q.id for q in s.questions}) == len(s.questions)
        assert sum(not q.gold for q in s.questions) >= 3
        assert all(g.anchor and g.start <= g.end for q in s.questions for g in q.gold)


def test_claims_keep_their_own_citations():
    text = "First thing. [a.py:1-2] Then `b` runs [b.py:3-4].\n- A bullet [c.py:5-5]\nNo citation here."
    assert [[c.path for c in cited] for _, cited in answer_eval.claims(text)] == [["a.py"], ["b.py"], ["c.py"]]


def test_judge_sees_only_the_cited_lines(store):
    verdict = {"verdicts": [{"reason": "ok", "verdict": "supported"}]}
    client = FakeClient(reply(json.dumps(verdict)))
    verdicts, cost = answer_eval.judge(client, store, "It checks the token [shop/auth.py:9-10].")
    sent = client.requests[0]["messages"][0]["content"]
    assert "def require_user" in sent and "raise AuthError" not in sent
    assert verdicts[0]["verdict"] == "supported" and cost > 0


def test_summary_separates_answerable_from_absent():
    def row(answerable, status, gold=(), verdicts=()):
        return {"answerable": answerable, "status": status, "gold_hits": list(gold), "verified": True, "seconds": 5,
                "cost_usd": 0.1, "verdicts": [{"verdict": v} for v in verdicts]}  # fmt: skip

    rows = [
        row(True, "answered", [True], ["supported", "partial"]),
        row(True, "not_found", [False]),
        row(False, "not_found"),
        row(False, "answered", [], ["unsupported"]),
    ]
    summary = dict(answer_eval.summarize(rows))
    assert summary["Citation accuracy: cited lines fully support the claim"] == "33% (1/3)"
    assert summary['Correct "I couldn\'t find that"'] == "50% (1/2)"
    assert summary["Wrongly said it couldn't find it"] == "50% (1/2)"
