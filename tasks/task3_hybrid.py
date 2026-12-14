
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from src.hybrid_retriever import HybridRetriever

load_dotenv(ROOT / ".env")
logging.basicConfig(level=logging.INFO)


def main():
    documents = json.loads(
        (ROOT / "data/corpus/documents.json").read_text(encoding="utf-8")
    )

    retriever = HybridRetriever(documents, top_k=5, rrf_k=60)
    query = "How does BM25 rank documents using term frequency?"
    results = retriever.retrieve(query)

    output = {
        "task": "task3_hybrid",
        "query": query,
        "rrf_k": 60,
        "hits": results,
    }

    path = ROOT / "reports/task3_hybrid_output.json"
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
