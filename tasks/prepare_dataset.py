
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

documents = [
    {
        "id": "D001",
        "content": "Dense retrieval converts documents and queries into numerical embeddings. Similarity search retrieves documents whose vectors are close to the query vector.",
        "source": "retrieval_handbook.pdf",
        "page": 1,
        "tag": "dense",
        "date": "2026-01-10",
    },
    {
        "id": "D002",
        "content": "Sparse retrieval uses term matching and lexical statistics. BM25 ranks documents using term frequency, inverse document frequency, and document length normalization.",
        "source": "retrieval_handbook.pdf",
        "page": 2,
        "tag": "sparse",
        "date": "2026-01-11",
    },
    {
        "id": "D003",
        "content": "Hybrid retrieval combines dense semantic search and sparse lexical search. Reciprocal Rank Fusion combines rankings using the reciprocal of each document rank.",
        "source": "retrieval_handbook.pdf",
        "page": 3,
        "tag": "hybrid",
        "date": "2026-01-12",
    },
    {
        "id": "D004",
        "content": "Metadata filtering restricts retrieval results using fields such as source, date, category, and tag. Filters should be applied before returning results.",
        "source": "retrieval_handbook.pdf",
        "page": 4,
        "tag": "metadata",
        "date": "2026-01-13",
    },
    {
        "id": "D005",
        "content": "Recall at five measures the fraction of relevant documents retrieved within the first five results. It is calculated as relevant retrieved documents divided by all relevant documents.",
        "source": "benchmark_guide.pdf",
        "page": 1,
        "tag": "benchmark",
        "date": "2026-02-01",
    },
    {
        "id": "D006",
        "content": "Latency measurement records the time required to complete retrieval. The p95 latency is the value below which 95 percent of measured requests complete.",
        "source": "benchmark_guide.pdf",
        "page": 2,
        "tag": "benchmark",
        "date": "2026-02-02",
    },
    {
        "id": "D007",
        "content": "A dense retriever commonly uses a vector store such as FAISS. The top k parameter controls the maximum number of returned nearest neighbors.",
        "source": "dense_retrieval.pdf",
        "page": 1,
        "tag": "dense",
        "date": "2026-02-03",
    },
    {
        "id": "D008",
        "content": "BM25 is a lexical ranking method. It is useful when exact terms, identifiers, and keyword matches are important for retrieval.",
        "source": "sparse_retrieval.pdf",
        "page": 1,
        "tag": "sparse",
        "date": "2026-02-04",
    },
    {
        "id": "D009",
        "content": "Reciprocal Rank Fusion uses the formula one divided by a constant plus the rank. Scores from multiple ranked lists are added to produce a fused ranking.",
        "source": "hybrid_retrieval.pdf",
        "page": 1,
        "tag": "hybrid",
        "date": "2026-02-05",
    },
    {
        "id": "D010",
        "content": "Retriever evaluation requires a labelled query set with known relevant document identifiers. The same queries and relevance labels should be used for fair strategy comparisons.",
        "source": "benchmark_guide.pdf",
        "page": 3,
        "tag": "benchmark",
        "date": "2026-02-06",
    },
    {
        "id": "D011",
        "content": "A retrieval timeout prevents one slow search request from blocking the entire application. Retry transient failures with capped exponential backoff.",
        "source": "reliability_guide.pdf",
        "page": 1,
        "tag": "reliability",
        "date": "2026-02-07",
    },
    {
        "id": "D012",
        "content": "Structured retrieval traces record the query, retriever strategy, returned document identifiers, latency, and errors. API credentials must be read from environment variables.",
        "source": "reliability_guide.pdf",
        "page": 2,
        "tag": "reliability",
        "date": "2026-02-08",
    },
]

queries = [
    {"query_id": "Q01", "query": "How does semantic vector similarity search work?", "relevant_doc_ids": ["D001", "D007"]},
    {"query_id": "Q02", "query": "Explain BM25 term frequency and inverse document frequency.", "relevant_doc_ids": ["D002", "D008"]},
    {"query_id": "Q03", "query": "How does reciprocal rank fusion combine search rankings?", "relevant_doc_ids": ["D003", "D009"]},
    {"query_id": "Q04", "query": "How can retrieval results be restricted by source and tag?", "relevant_doc_ids": ["D004"]},
    {"query_id": "Q05", "query": "What does recall at five measure?", "relevant_doc_ids": ["D005", "D010"]},
    {"query_id": "Q06", "query": "How is the p95 retrieval latency interpreted?", "relevant_doc_ids": ["D006"]},
    {"query_id": "Q07", "query": "What does the top k setting control in FAISS?", "relevant_doc_ids": ["D007", "D001"]},
    {"query_id": "Q08", "query": "When is BM25 useful for exact keyword matching?", "relevant_doc_ids": ["D008", "D002"]},
    {"query_id": "Q09", "query": "What formula is used by reciprocal rank fusion?", "relevant_doc_ids": ["D009", "D003"]},
    {"query_id": "Q10", "query": "Why should all retrievers use the same labelled query dataset?", "relevant_doc_ids": ["D010", "D005"]},
    {"query_id": "Q11", "query": "How should transient retrieval failures be retried?", "relevant_doc_ids": ["D011"]},
    {"query_id": "Q12", "query": "Which information belongs in structured retrieval traces?", "relevant_doc_ids": ["D012"]},
]

(ROOT / "data" / "corpus" / "documents.json").write_text(
    json.dumps(documents, indent=2), encoding="utf-8"
)
(ROOT / "data" / "queries.json").write_text(
    json.dumps(queries, indent=2), encoding="utf-8"
)

print(f"Created {len(documents)} documents.")
print(f"Created {len(queries)} labelled queries.")
print("Dataset preparation completed.")
