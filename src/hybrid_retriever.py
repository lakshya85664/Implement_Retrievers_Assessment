
import logging
from typing import Any

from src.dense_retriever import DenseRetriever
from src.sparse_retriever import SparseRetriever

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Combine dense and sparse rankings using Reciprocal Rank Fusion."""

    def __init__(
        self,
        documents: list[dict[str, Any]],
        top_k: int = 5,
        rrf_k: int = 60,
    ):
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if rrf_k < 1:
            raise ValueError("rrf_k must be at least 1.")

        self.dense = DenseRetriever(documents, top_k=len(documents))
        self.sparse = SparseRetriever(documents, top_k=len(documents))
        self.documents = {item["id"]: item for item in documents}
        self.top_k = top_k
        self.rrf_k = rrf_k

    def retrieve(self, query: str) -> list[dict[str, Any]]:
        dense_results = self.dense.retrieve(query)
        sparse_results = self.sparse.retrieve(query)

        scores = {}

        for ranking in (dense_results, sparse_results):
            for rank, item in enumerate(ranking, start=1):
                doc_id = item["doc_id"]
                scores[doc_id] = scores.get(doc_id, 0.0) + (
                    1.0 / (self.rrf_k + rank)
                )

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)

        results = []
        for doc_id, score in ranked[:self.top_k]:
            document = self.documents[doc_id]
            results.append({
                "doc_id": doc_id,
                "content": document["content"],
                "metadata": {
                    key: value for key, value in document.items()
                    if key not in {"id", "content"}
                },
                "score": score,
            })

        logger.info("retriever=hybrid hits=%d", len(results))
        return results
