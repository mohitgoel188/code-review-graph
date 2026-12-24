"""A cross-repo search embeds its query once, and the vector cache size is a setting."""

import random
from unittest.mock import patch

import pytest

from code_review_graph.embeddings import (
    EmbeddingStore,
    QueryEmbedding,
    _encode_vector,
    _vector_cache_max_entries,
)
from code_review_graph.graph import GraphStore
from code_review_graph.search import hybrid_search

PROVIDER = "test:provider"


class Provider:
    """Embeds every query as one fixed vector and counts the calls."""

    name = PROVIDER

    def __init__(self, query_vec):
        self.query_vec = list(query_vec)
        self.queries = []

    def embed(self, texts):
        return [list(self.query_vec) for _ in texts]

    def embed_query(self, text):
        self.queries.append(text)
        return list(self.query_vec)

    @property
    def dimension(self):
        return len(self.query_vec)


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch):
    monkeypatch.delenv("CRG_VECTOR_CACHE", raising=False)
    monkeypatch.delenv("CRG_VECTOR_CACHE_ENTRIES", raising=False)
    EmbeddingStore.clear_vector_cache()
    yield
    EmbeddingStore.clear_vector_cache()


def _insert(store, vectors, provider=PROVIDER, prefix="node"):
    start = store.count()
    for offset, vec in enumerate(vectors):
        store._conn.execute(
            "INSERT OR REPLACE INTO embeddings (qualified_name, vector, text_hash, provider) "
            "VALUES (?, ?, ?, ?)",
            (f"{prefix}{start + offset}", _encode_vector(vec), "hash", provider),
        )
    store._conn.commit()


def _random_vectors(rng, rows, dimension):
    return [[rng.uniform(-1.0, 1.0) for _ in range(dimension)] for _ in range(rows)]


class TestQueryEmbeddedOnce:
    def test_shared_across_stores(self, tmp_path):
        rng = random.Random(9)
        provider = Provider(_random_vectors(rng, 1, 8)[0])
        shared = QueryEmbedding("query")
        with patch("code_review_graph.embeddings.get_provider", return_value=provider):
            stores = [EmbeddingStore(tmp_path / f"e{i}.db") for i in range(4)]
        for store in stores:
            _insert(store, _random_vectors(rng, 12, 8))

        with_shared = [store.search("query", limit=5, query_embedding=shared) for store in stores]
        assert provider.queries == ["query"]

        without = [store.search("query", limit=5) for store in stores]
        assert with_shared == without
        assert len(provider.queries) == 5
        for store in stores:
            store.close()

    def test_ignored_for_a_different_query(self, tmp_path):
        provider = Provider([1.0, 0.0])
        with patch("code_review_graph.embeddings.get_provider", return_value=provider):
            store = EmbeddingStore(tmp_path / "e.db")
        _insert(store, [[1.0, 0.0]])

        store.search("another question", query_embedding=QueryEmbedding("query"))
        assert provider.queries == ["another question"]
        store.close()

    def test_failed_embedding_is_retried(self):
        class Flaky(Provider):
            def embed_query(self, text):
                self.queries.append(text)
                if len(self.queries) == 1:
                    raise RuntimeError("model busy")
                return list(self.query_vec)

        provider = Flaky([1.0, 0.0])
        shared = QueryEmbedding("query")
        with pytest.raises(RuntimeError, match="model busy"):
            shared.vector_for(provider)
        assert shared.vector_for(provider) == [1.0, 0.0]
        assert shared.vector_for(provider) == [1.0, 0.0]
        assert len(provider.queries) == 2

    def test_cross_repo_search_embeds_the_query_once(self, tmp_path):
        from code_review_graph.tools import cross_repo_search_func

        rng = random.Random(10)
        provider = Provider(_random_vectors(rng, 1, 8)[0])
        repos = []
        for index in range(3):
            repo = tmp_path / f"repo{index}"
            (repo / ".code-review-graph").mkdir(parents=True)
            db = repo / ".code-review-graph" / "graph.db"
            GraphStore(str(db)).close()
            with patch("code_review_graph.embeddings.get_provider", return_value=provider):
                store = EmbeddingStore(db)
            _insert(store, _random_vectors(rng, 6, 8))
            store.close()
            repos.append({"path": str(repo), "alias": f"repo{index}"})

        with (
            patch("code_review_graph.registry.Registry") as registry_cls,
            patch(
                "code_review_graph.tools.registry_tools.get_db_path",
                side_effect=lambda repo: repo / ".code-review-graph" / "graph.db",
            ),
            patch("code_review_graph.embeddings.get_provider", return_value=provider),
        ):
            registry_cls.return_value.list_repos.return_value = repos
            result = cross_repo_search_func(query="where is the splash screen")

        assert result["status"] == "ok"
        assert result["repos_searched"] == ["repo0", "repo1", "repo2"]
        assert provider.queries == ["where is the splash screen"]

    def test_hybrid_search_still_embeds_per_call_without_a_holder(self, tmp_path):
        provider = Provider([1.0, 0.0])
        db = tmp_path / "graph.db"
        graph = GraphStore(str(db))
        with patch("code_review_graph.embeddings.get_provider", return_value=provider):
            store = EmbeddingStore(db)
            _insert(store, [[1.0, 0.0]])
            store.close()
            hybrid_search(graph, "query")
            hybrid_search(graph, "query")
        graph.close()

        assert provider.queries == ["query", "query"]


class TestVectorCacheEntries:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [(None, 4), ("", 4), ("200", 200), (" 12 ", 12), ("0", 4), ("-3", 4), ("many", 4)],
    )
    def test_setting(self, monkeypatch, raw, expected):
        if raw is not None:
            monkeypatch.setenv("CRG_VECTOR_CACHE_ENTRIES", raw)
        assert _vector_cache_max_entries(4) == expected

    def test_more_stores_stay_cached_when_raised(self, tmp_path, monkeypatch):
        pytest.importorskip("numpy")
        monkeypatch.setenv("CRG_VECTOR_CACHE", "1")
        monkeypatch.setenv("CRG_VECTOR_CACHE_ENTRIES", "6")
        provider = Provider([1.0, 0.0])
        for index in range(6):
            with patch("code_review_graph.embeddings.get_provider", return_value=provider):
                store = EmbeddingStore(tmp_path / f"e{index}.db")
            _insert(store, [[1.0, 0.0]])
            store.search("query")
            store.close()
        assert len(EmbeddingStore._vector_cache) == 6
