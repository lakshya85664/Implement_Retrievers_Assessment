
import logging
import re
import time
from typing import Any

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


class SparseRetriever:
    """BM25 sparse retriever over a shared document corpus."""

    def __init__(
        self,
        documents: list[dict[str, Any]],
        top_k: int = 3,
    ):
        if not documents:
            raise ValueError("Documents cannot be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        for item in documents:
            if not item.get("id") or not item.get("content"):
                raise ValueError("Every document requires id and content.")

        self.documents = documents
        self.top_k = top_k
        self.tokenized_docs = [
            self._tokenize(item["content"]) for item in documents
        ]
        self.bm25 = BM25Okapi(self.tokenized_docs)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        if not isinstance(text, str):
            raise ValueError("Text must be a string.")
        return re.findall(r"\b[a-z0-9]+\b", text.lower())

    def retrieve(self, query: str) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        start = time.perf_counter()
        tokens = self._tokenize(query)

        if not tokens:
            raise ValueError("Query contains no searchable tokens.")

        scores = self.bm25.get_scores(tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )[:self.top_k]

        results = []
        for index in ranked_indices:
            document = self.documents[index]
            results.append({
                "doc_id": document["id"],
                "content": document["content"],
                "metadata": {
                    key: value
                    for key, value in document.items()
                    if key not in {"id", "content"}
                },
                "score": float(scores[index]),
            })

        elapsed = time.perf_counter() - start

        logger.info(
            "retriever=sparse hits=%d latency_ms=%.2f",
            len(results), elapsed * 1000,
        )
        return results
