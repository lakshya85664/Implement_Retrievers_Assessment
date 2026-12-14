
import json
import logging
import sys
from pathlib import Path

# Resolve project root and register it before importing src.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from src.dense_retriever import DenseRetriever

load_dotenv(ROOT / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

def main():
    dataset_path = ROOT / "data" / "corpus" / "documents.json"

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Document dataset not found: {dataset_path}"
        )

    documents = json.loads(
        dataset_path.read_text(encoding="utf-8")
    )

    retriever = DenseRetriever(
        documents=documents,
        top_k=3,
        score_threshold=None,
    )

    query = "How does BM25 rank documents using term frequency?"
    results = retriever.retrieve(query)

    output = {
        "task": "task1_dense",
        "query": query,
        "top_k": 3,
        "hits": results,
    }

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)

    output_path = reports_dir / "task1_dense_output.json"
    output_path.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(output, indent=2))
    print(f"Output saved: {output_path}")
    print("Dense retrieval completed.")


if __name__ == "__main__":
    main()
