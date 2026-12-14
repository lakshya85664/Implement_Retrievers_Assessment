
import pytest

from src.metadata_filter import MetadataFilter
from src.benchmark import RetrievalBenchmark


@pytest.fixture
def results():
    return [
        {"doc_id": "D1", "metadata": {"tag": "sparse", "source": "a.pdf", "date": "2026-01-01"}},
        {"doc_id": "D2", "metadata": {"tag": "dense", "source": "b.pdf", "date": "2026-02-01"}},
        {"doc_id": "D3", "metadata": {"tag": "sparse", "source": "a.pdf", "date": "2026-03-01"}},
    ]


def test_metadata_filter_by_tag(results):
    filtered = MetadataFilter.apply(results, {"tag": "sparse"})
    assert [item["doc_id"] for item in filtered] == ["D1", "D3"]


def test_metadata_filter_by_date_range(results):
    filtered = MetadataFilter.apply(
        results, {"date": {"from": "2026-02-01", "to": "2026-02-28"}}
    )
    assert [item["doc_id"] for item in filtered] == ["D2"]


def test_metadata_filter_rejects_unknown_field(results):
    with pytest.raises(ValueError, match="Unsupported filters"):
        MetadataFilter.apply(results, {"unknown": "value"})


def test_recall_at_five():
    results = [{"doc_id": "D1"}, {"doc_id": "D2"}, {"doc_id": "D3"}]
    score = RetrievalBenchmark.recall_at_k(results, ["D1", "D3", "D4"], 5)
    assert score == pytest.approx(2 / 3)


def test_recall_at_five_rejects_invalid_k():
    with pytest.raises(ValueError):
        RetrievalBenchmark.recall_at_k([], ["D1"], 0)


def test_p95_latency():
    assert RetrievalBenchmark.p95_latency([10, 20, 30, 40, 50]) == 50


def test_p95_latency_rejects_empty_data():
    with pytest.raises(ValueError):
        RetrievalBenchmark.p95_latency([])
