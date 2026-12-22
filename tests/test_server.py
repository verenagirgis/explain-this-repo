from __future__ import annotations

import json
import re

import pytest
from conftest import SHOP
from fastapi.testclient import TestClient
from test_agent import GOOD, OPEN_AUTH, FakeClient, reply, submit

from explain_this_repo import cli, indexer, service
from explain_this_repo.fetch import Snapshot, SourceFile
from explain_this_repo.server import STATIC, create_app
from explain_this_repo.service import Service

COMMIT = "b" * 40
URL = "https://github.com/acme/shop"


@pytest.fixture
def offline(tmp_path, monkeypatch, embedder):
    """The real pipeline with the network and the embedding model replaced."""
    monkeypatch.setenv("EXPLAIN_CACHE_DIR", str(tmp_path / "cache"))
    calls = []

    def fake_fetch(ref, commit, limits):
        calls.append(ref)
        return Snapshot(ref, commit, [SourceFile(p, t) for p, t in sorted(SHOP.items())])

    monkeypatch.setattr(indexer, "resolve_commit", lambda ref, limits: COMMIT)
    monkeypatch.setattr(indexer, "fetch", fake_fetch)
    monkeypatch.setattr(indexer, "load_embedder", lambda name: embedder)
    monkeypatch.setattr(service, "load_embedder", lambda name: embedder)
    return calls


def client_for(*replies):
    svc = Service(FakeClient(*replies)) if replies else Service(find_client=False)
    return TestClient(create_app(svc), base_url="http://localhost")


def events(response):
    return [json.loads(line) for line in response.text.splitlines()]


def test_index_ask_and_open_a_citation(offline):
    http = client_for(reply(OPEN_AUTH), reply(submit(GOOD)))
    done = events(http.post("/api/index", json={"url": URL}))
    assert done[0]["type"] == "progress" and done[-1]["type"] == "result"
    repo = done[-1]["data"]["id"]
    assert repo == f"acme/shop@{COMMIT}"

    got = events(http.post("/api/ask", json={"repo": repo, "question": "Where is auth?"}))
    assert [e["type"] for e in got] == ["step", "result"]
    cited = got[-1]["data"]["citations"][0]
    body = http.post("/api/lines", json={"repo": repo, **{k: cited[k] for k in ("path", "start", "end")}}).json()
    assert "def require_user" in body["lines"][cited["start"] - body["first"]]


def test_second_load_uses_the_cache(offline):
    http = client_for()
    first, second = (events(http.post("/api/index", json={"url": URL}))[-1]["data"] for _ in range(2))
    assert (first["cached"], second["cached"], len(offline)) == (False, True, 1)
    assert client_for().post("/api/map", json={"repo": first["id"]}).status_code == 200  # reopened from disk


def test_without_a_key_the_map_works_and_questions_explain_the_fix(offline):
    http = client_for()
    repo = events(http.post("/api/index", json={"url": URL}))[-1]["data"]["id"]
    assert http.get("/api/config").json()["can_ask"] is False
    assert http.post("/api/map", json={"repo": repo}).json()["source"] == "structure"
    error = events(http.post("/api/ask", json={"repo": repo, "question": "x"}))[-1]
    assert error["type"] == "error" and "ANTHROPIC_API_KEY" in error["message"]


@pytest.mark.parametrize("url", ["file:///etc/passwd", "https://evil.com/a/b", "https://github.com/a"])
def test_bad_urls_are_refused(offline, url):
    assert events(client_for().post("/api/index", json={"url": url}))[-1]["type"] == "error"
    assert offline == []


@pytest.mark.parametrize("repo", ["../../etc/passwd", f"a/b@{COMMIT}", "a/b@../../x", ""])
def test_unknown_repo_ids_are_refused(offline, repo):
    assert client_for().post("/api/map", json={"repo": repo}).status_code == 400


def test_other_websites_cannot_use_the_server(offline):
    http = client_for()
    assert http.get("/", headers={"host": "evil.example"}).status_code == 400
    simple = http.post("/api/index", content=json.dumps({"url": URL}), headers={"content-type": "text/plain"})
    assert simple.status_code == 415
    preflight = http.options(
        "/api/index", headers={"origin": "https://evil.example", "access-control-request-method": "POST"}
    )
    assert "access-control-allow-origin" not in preflight.headers


def test_security_headers(offline):
    response = client_for().get("/")
    policy = response.headers["content-security-policy"]
    assert "script-src 'self';" in policy and "default-src 'none'" in policy
    assert response.headers["x-content-type-options"] == "nosniff"


def test_page_has_no_inline_or_remote_code():
    html, js = (STATIC / "index.html").read_text(), (STATIC / "app.js").read_text()
    assert not re.search(r"<script(?![^>]*\bsrc=\"/static/)", html)
    assert not re.search(r"\son\w+=|https?://[^\"]*\.(js|css)", html)
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(", js)


def test_cli_ask(offline, monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(service, "make_client", lambda: FakeClient(reply(OPEN_AUTH), reply(submit(GOOD))))
    assert cli.main(["ask", URL, "Where is auth?"]) == 0
    assert "shop/auth.py:9-15" in capsys.readouterr().out
    assert cli.main(["ask", "https://example.com/x", "q"]) == 1
