from __future__ import annotations

import json
import re

from conftest import SHOP, make_store
from test_agent import FakeClient, reply

from explain_this_repo.repomap import Component, assign, build_map, draw, evidence

MODEL_MAP = {
    "purpose": "A small order service.",
    "components": [
        {"name": "HTTP app", "description": "Routes.", "paths": ["shop/", "gone/"]},
        {"name": 'Auth"]; click c0 "javascript:alert(1)"', "description": "Sessions.", "paths": ["shop/auth.py"]},
        {"name": "Ghost", "description": "Not real.", "paths": ["nowhere/"]},
    ],
    "entry_points": [
        {"name": "create_app", "description": "Builds it.", "path": "shop/app.py", "start_line": 6, "end_line": 10},
        {"name": "fake", "description": "x", "path": "shop/app.py", "start_line": 6, "end_line": 999},
    ],
    "data_flow": [{"step": "Check token", "path": "shop/auth.py", "start_line": 9, "end_line": 15}],
    "dependencies": [{"name": "left-pad", "used_for": "nothing"}],
}


def test_model_map_is_checked_against_the_repo(store):
    result = build_map(store, FakeClient(reply(json.dumps(MODEL_MAP))))
    assert result.source == "model"
    assert [c.name for c in result.components][0] == "HTTP app" and len(result.components) == 2
    assert [e["name"] for e in result.entry_points] == ["create_app"]
    assert result.dependencies == []
    assert len(result.dropped) == 5  # two paths, one component, one entry point, one dependency
    assert result.cost_usd > 0


def test_edges_come_from_imports_not_from_the_model(store):
    result = build_map(store, FakeClient(reply(json.dumps(MODEL_MAP))))
    assert len(result.edges) == 1
    assert result.edges[0]["from"] == "HTTP app" and result.edges[0]["example"] == "shop/app.py -> shop/auth.py"
    assert "c0 --> c1" in result.diagram and "c1 --> c0" not in result.diagram


def test_labels_cannot_inject_mermaid(store):
    diagram = build_map(store, FakeClient(reply(json.dumps(MODEL_MAP)))).diagram
    allowed = r'flowchart TD|  c\d+\["[\w .,/&+()-]+"\]|  c\d+ --> c\d+'
    assert all(re.fullmatch(allowed, line) for line in diagram.splitlines())


def test_most_specific_path_wins():
    parts = [Component("a", "", ["shop/"]), Component("b", "", ["shop/auth.py"]), Component("c", "", ["./"])]
    owner = assign(["shop/app.py", "shop/auth.py", "main.py", "shopping/x.py"], parts)
    assert owner == {"shop/app.py": 0, "shop/auth.py": 1, "main.py": 2}


def test_map_works_without_a_model(store):
    result = build_map(store, None)
    assert result.source == "structure" and result.cost_usd == 0
    assert {"auth.py", "orders.py"} <= {c.name for c in result.components}
    assert result.entry_points[0]["name"] == "create_app"
    assert "-->" in result.diagram


def test_failed_model_request_falls_back_and_says_why(store):
    result = build_map(store, FakeClient(reply("{", stop="max_tokens")))
    assert result.source == "structure" and "max_tokens" in result.note


def test_evidence_is_bounded_and_sent_as_a_tool_result(tmp_path):
    files = SHOP | {"README.md": "x" * 50_000} | {f"pkg/m{i}/a.py": f"def f{i}(): pass\n" for i in range(400)}
    s = make_store(files, tmp_path / "big.sqlite")
    assert len(json.dumps(evidence(s))) < 60_000
    client = FakeClient(reply(json.dumps(MODEL_MAP)))
    build_map(s, client)
    messages = client.requests[0]["messages"]
    assert messages[0]["content"] == "Map this repo."
    assert messages[2]["content"][0]["type"] == "tool_result"
    s.close()


def test_draw_with_no_links(store):
    diagram, edges, hidden = draw(store, [Component("only", "", ["shop/"])])
    assert edges == [] and hidden == 0 and diagram.count("\n") == 1
