
import pytest

from src.dense_retriever import DenseRetriever


def test_dense_retriever_rejects_empty_documents():
    with pytest.raises(ValueError, match="Documents cannot be empty"):
        DenseRetriever(documents=[])


def test_dense_retriever_rejects_invalid_top_k():
    with pytest.raises(ValueError, match="top_k"):
        DenseRetriever.__new__(DenseRetriever).__init__(
            documents=[{"id": "D1", "content": "sample"}],
            top_k=0,
        )


def test_dense_retriever_rejects_missing_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        DenseRetriever(
            documents=[{"id": "D1", "content": "sample"}]
        )
