
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from src.dense_retriever import DenseRetriever
from src.sparse_retriever import SparseRetriever
from src.hybrid_retriever import HybridRetriever
from src.benchmark import RetrievalBenchmark

load_dotenv(ROOT / ".env")
logging.basicConfig(level=logging.WARNING)


def main():
    documents = json.loads(
        (ROOT / "data/corpus/documents.json").read_text(encoding="utf-8")
    )
    queries = json.loads(
        (ROOT / "data/queries.json").read_text(encoding="utf-8")
    )

    strategies = {
        "dense": DenseRetriever(documents, top_k=5),
        "sparse": SparseRetriever(documents, top_k=5),
        "hybrid": HybridRetriever(documents, top_k=5),
    }

    report = {}

    for name, retriever in strategies.items():
        print(f"Benchmarking {name}...")
        report[name] = RetrievalBenchmark.evaluate(
            retriever, queries, k=5
        )

    report_path = ROOT / "reports/task5_benchmark.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    trace_path = ROOT / "traces/task5_benchmark_trace.json"
    trace_path.parent.mkdir(exist_ok=True)
    trace_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for name, metrics in report.items():
        print(
            f"{name}: Recall@5={metrics['recall_at_5']:.3f}, "
            f"p95={metrics['p95_latency_ms']:.2f} ms"
        )

    print(f"Report saved: {report_path}")
    print(f"Trace saved: {trace_path}")


if __name__ == "__main__":
    main()
