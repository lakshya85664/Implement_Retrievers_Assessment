
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.sparse_retriever import SparseRetriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


def main():
    documents = json.loads(
        (ROOT / "data/corpus/documents.json").read_text(encoding="utf-8")
    )

    retriever = SparseRetriever(documents, top_k=3)
    query = "How does BM25 rank documents using term frequency?"
    results = retriever.retrieve(query)

    output = {
        "task": "task2_sparse",
        "query": query,
        "top_k": 3,
        "hits": results,
    }

    output_path = ROOT / "reports/task2_sparse_output.json"
    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print(json.dumps(output, indent=2))
    print(f"Output saved: {output_path}")
    print("Sparse retrieval completed.")


if __name__ == "__main__":
    main()
