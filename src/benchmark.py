
import json
import math
import statistics
import time
from typing import Any


class RetrievalBenchmark:
    """Evaluate retrieval strategies using Recall@5 and p95 latency."""

    @staticmethod
    def recall_at_k(
        results: list[dict[str, Any]],
        relevant_ids: list[str],
        k: int = 5,
    ) -> float:
        if k < 1:
            raise ValueError("k must be at least 1.")
        if not relevant_ids:
            return 0.0

        retrieved = {item["doc_id"] for item in results[:k]}
        relevant = set(relevant_ids)

        return len(retrieved & relevant) / len(relevant)

    @staticmethod
    def p95_latency(latencies_ms: list[float]) -> float:
        if not latencies_ms:
            raise ValueError("Latencies cannot be empty.")

        ordered = sorted(latencies_ms)
        index = max(0, math.ceil(0.95 * len(ordered)) - 1)
        return ordered[index]

    @classmethod
    def evaluate(
        cls,
        retriever,
        queries: list[dict[str, Any]],
        k: int = 5,
    ) -> dict[str, Any]:
        if not queries:
            raise ValueError("Queries cannot be empty.")

        recalls = []
        latencies = []
        traces = []

        for item in queries:
            start = time.perf_counter()
            results = retriever.retrieve(item["query"])
            elapsed = (time.perf_counter() - start) * 1000

            recall = cls.recall_at_k(
                results, item["relevant_doc_ids"], k
            )

            recalls.append(recall)
            latencies.append(elapsed)

            traces.append({
                "query_id": item["query_id"],
                "query": item["query"],
                "retrieved_ids": [r["doc_id"] for r in results],
                "relevant_ids": item["relevant_doc_ids"],
                "recall_at_5": recall,
                "latency_ms": elapsed,
            })

        return {
            "query_count": len(queries),
            "recall_at_5": statistics.mean(recalls),
            "p95_latency_ms": cls.p95_latency(latencies),
            "mean_latency_ms": statistics.mean(latencies),
            "traces": traces,
        }
