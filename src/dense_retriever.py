
import logging
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()
logger = logging.getLogger(__name__)


class DenseRetriever:
    """FAISS dense retriever with top-k and score-threshold controls."""

    def __init__(
        self,
        documents: list[dict[str, Any]],
        model: str = "text-embedding-3-small",
        top_k: int = 3,
        score_threshold: float | None = None,
        timeout_seconds: float = 30.0,
    ):
        if not documents:
            raise ValueError("Documents cannot be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY is not configured.")

        self.top_k = top_k
        self.score_threshold = score_threshold
        self.timeout_seconds = timeout_seconds

        langchain_docs = []
        for item in documents:
            if not item.get("id") or not item.get("content"):
                raise ValueError("Every document requires id and content.")

            metadata = {
                key: value
                for key, value in item.items()
                if key not in {"id", "content"}
            }
            metadata["doc_id"] = item["id"]

            langchain_docs.append(
                Document(page_content=item["content"], metadata=metadata)
            )

        self.embeddings = OpenAIEmbeddings(model=model)
        self.vector_store = FAISS.from_documents(
            langchain_docs, self.embeddings
        )

    def retrieve(self, query: str) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        start = time.perf_counter()

        # Similarity search with scores uses lower L2 distance as better.
        results = self.vector_store.similarity_search_with_score(
            query, k=self.top_k
        )

        elapsed = time.perf_counter() - start
        if elapsed > self.timeout_seconds:
            raise TimeoutError("Dense retrieval exceeded its time limit.")

        output = []
        for document, score in results:
            numeric_score = float(score)

            if (
                self.score_threshold is not None
                and numeric_score > self.score_threshold
            ):
                continue

            output.append({
                "doc_id": document.metadata["doc_id"],
                "content": document.page_content,
                "metadata": document.metadata,
                "score": numeric_score,
            })

        logger.info(
            "retriever=dense query_length=%d hits=%d latency_ms=%.2f",
            len(query), len(output), elapsed * 1000,
        )
        return output
