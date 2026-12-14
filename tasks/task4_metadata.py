
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metadata_filter import MetadataFilter


def main():
    dataset_path = ROOT / "data" / "corpus" / "documents.json"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    documents = json.loads(dataset_path.read_text(encoding="utf-8"))

    results = [
        {
            "doc_id": item["id"],
            "content": item["content"],
            "metadata": {
                key: value
                for key, value in item.items()
                if key not in {"id", "content"}
            },
        }
        for item in documents
    ]

    filters = {"tag": "sparse"}
    filtered_results = MetadataFilter.apply(results, filters)

    output = {
        "task": "task4_metadata",
        "filters": filters,
        "total_documents": len(documents),
        "filtered_count": len(filtered_results),
        "results": filtered_results,
    }

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)

    output_path = reports_dir / "task4_metadata_output.json"
    output_path.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(output, indent=2))
    print(f"Output saved: {output_path}")
    print("Metadata filtering completed.")


if __name__ == "__main__":
    main()
