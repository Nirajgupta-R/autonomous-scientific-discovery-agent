import pytest

from backend.database.vector_store import InMemoryVectorStore
from backend.integration.vector_store_adapter import (
    VectorStoreSearchAdapter,
    paper_to_record,
)
from backend.schemas import DocumentChunk, Paper


def test_paper_to_record():
    paper = Paper(
        paper_id="paper-001",
        source="arxiv",
        title="Machine Learning Research",
        abstract="Machine learning improves prediction.",
        url="https://example.com/paper",
    )

    record = paper_to_record(paper)

    assert record["paper_id"] == "paper-001"
    assert record["title"] == "Machine Learning Research"
    assert record["abstract"] == "Machine learning improves prediction."
    assert record["url"] == "https://example.com/paper"


def test_paper_to_record_rejects_missing_paper():
    with pytest.raises(ValueError):
        paper_to_record(None)


def test_vector_store_search_adapter_returns_rag_passages():
    store = InMemoryVectorStore()

    paper = Paper(
        paper_id="test-paper-001",
        source="arxiv",
        title="Machine Learning Research",
        abstract="Machine learning models improve prediction accuracy.",
    )

    chunk = DocumentChunk(
        chunk_id="chunk-001",
        paper_id="test-paper-001",
        chunk_index=0,
        element_type="text",
        content=(
            "Machine learning improves predictive performance "
            "through feature engineering and model optimization."
        ),
    )

    store.upsert_papers([paper])
    store.upsert_chunks([chunk])

    adapter = VectorStoreSearchAdapter(store)
    results = adapter.search(
        "machine learning predictive performance",
        top_k=3,
    )

    assert len(results) == 1

    passage = results[0]
    assert passage["paper_id"] == "test-paper-001"
    assert passage["passage_id"] == "chunk-001"
    assert "predictive performance" in passage["text"]
    assert isinstance(passage["score"], (int, float))
