from __future__ import annotations

import pytest
from conftest import SHOP, make_store

from explain_this_repo.retrieval import STRATEGIES, Retriever, fuse, keyword, symbol_matches
from explain_this_repo.textproc import identifiers, index_text, query_terms


def paths(hits):
    return [h.chunk.path for h in hits]


@pytest.mark.parametrize("strategy", [s for s in STRATEGIES if "rerank" not in s])
def test_every_strategy_finds_the_obvious_answer(store, embedder, strategy):
    hits = Retriever(store, embedder, strategy).search("Where is the session token authentication checked?", 5)
    assert "shop/auth.py" in paths(hits)


def test_identifiers_are_searchable_whole_and_in_parts():
    assert index_text("dispatchRequest") == "dispatchrequest dispatch request"
    assert query_terms("How does create_order work?") == ["create_order", "create", "order"]
    assert identifiers("what calls `require_user` or Flask.run()?") == ["require_user", "Flask", "run"]


@pytest.mark.parametrize("query", ['" OR 1', "NEAR(a b)", "path:*", "'; DROP TABLE files;--", "??", ""])
def test_query_syntax_is_inert(store, embedder, query):
    Retriever(store, embedder).search(query)
    keyword(store, query)
    assert store.files  # nothing was dropped and nothing raised


def test_fusion_rewards_agreement():
    ranking = fuse([[(1, 9.0), (2, 8.0)], [(2, 0.4), (3, 0.3)]])
    assert ranking[0][0] == 2


def test_naming_a_symbol_finds_its_definition(store):
    found = [store.chunks[i] for i, _ in symbol_matches(store, "what does `create_order` do?")]
    assert [c.path for c in found] == ["shop/orders.py"]


def test_source_outranks_tests_unless_tests_are_asked_for(tmp_path, embedder):
    files = SHOP | {f"tests/test_more_{i}.py": SHOP["tests/test_auth.py"] for i in range(60)}
    s = make_store(files, tmp_path / "many.sqlite", embedder)
    assert paths(Retriever(s, embedder).search("require_user bad token", 1)) == ["shop/auth.py"]
    roles = [h.chunk.role for h in Retriever(s, embedder).search("which tests check that a bad token rejects?", 3)]
    assert "test" in roles
    s.close()


def test_path_prefix_matches_whole_segments(store, embedder):
    r = Retriever(store, embedder)
    assert set(paths(r.search("user", 10, path_prefix="tests/"))) == {"tests/test_auth.py"}
    assert r.search("user", 10, path_prefix="test") == []


def test_works_without_vectors(tmp_path):
    s = make_store(SHOP, tmp_path / "plain.sqlite", None)
    assert paths(Retriever(s, None).search("create order total"))[0] == "shop/orders.py"
    s.close()


def test_reranker_order_wins_within_its_pool(store, embedder):
    def scorer(query, texts):
        return [1.0 if t.startswith("README.md") else 0.0 for t in texts]

    hits = Retriever(store, embedder, "hybrid+rerank", scorer).search("order service", 3)
    assert hits[0].chunk.path == "README.md"


def test_large_repos_skip_embedding(tmp_path, embedder, monkeypatch):
    monkeypatch.setattr("explain_this_repo.indexer.MAX_EMBED_CHUNKS", 3)
    s = make_store(SHOP, tmp_path / "large.sqlite", embedder)
    assert s.vectors is None and s.meta["embedding_model"] is None
    assert paths(Retriever(s, embedder).search("create order total"))[0] == "shop/orders.py"
    s.close()
