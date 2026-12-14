
import pytest

from src.sparse_retriever import SparseRetriever


@pytest.fixture
def documents():
    return [
        {"id": "D1", "content": "BM25 uses term frequency and inverse document frequency."},
        {"id": "D2", "content": "Dense retrieval uses vector embeddings."},
        {"id": "D3", "content": "Hybrid retrieval combines dense and sparse search."},
    ]


def test_sparse_retriever_returns_relevant_document(documents):
    retriever = SparseRetriever(documents, top_k=2)
    results = retriever.retrieve("BM25 term frequency")

    assert len(results) == 2
    assert results[0]["doc_id"] == "D1"


def test_sparse_retriever_rejects_empty_documents():
    with pytest.raises(ValueError, match="Documents cannot be empty"):
        SparseRetriever([])


def test_sparse_retriever_rejects_empty_query(documents):
    retriever = SparseRetriever(documents)

    with pytest.raises(ValueError, match="Query cannot be empty"):
        retriever.retrieve("  ")
