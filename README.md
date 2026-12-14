
# Implement Retrievers Assessment

A practical implementation of dense, sparse, and hybrid retrieval strategies using Python, LangChain, FAISS, and BM25.

## Project Objectives

1. Implement dense vector retrieval.
2. Implement sparse BM25 retrieval.
3. Combine rankings using Reciprocal Rank Fusion (RRF).
4. Apply metadata-based filtering.
5. Evaluate retrieval quality and latency using Recall@5 and p95.

## Technology Stack

- Python 3.13
- LangChain
- OpenAI Embeddings (`text-embedding-3-small`)
- FAISS
- rank-bm25
- NumPy
- Pytest
- Streamlit

## Project Structure

```text
Implement_Retrievers_Assessment/
├── dashboard/
├── data/
│   ├── corpus/
│   └── queries.json
├── docs/
├── evidence/
│   └── assessment_evidence.json
├── reports/
│   ├── task1_dense_output.json
│   ├── task2_sparse_output.json
│   ├── task3_hybrid_output.json
│   ├── task4_metadata_output.json
│   └── task5_benchmark.json
├── src/
│   ├── dense_retriever.py
│   ├── sparse_retriever.py
│   ├── hybrid_retriever.py
│   ├── metadata_filter.py
│   └── benchmark.py
├── tasks/
├── tests/
├── traces/
├── requirements.txt
└── README.md
```

## Retrieval Strategies

### 1. Dense Retrieval

Uses OpenAI embeddings and FAISS similarity search to retrieve semantically similar documents.

### 2. Sparse Retrieval

Uses BM25 lexical scoring based on term frequency, inverse document frequency, and document length normalization.

### 3. Hybrid Retrieval

Combines dense and sparse rankings using Reciprocal Rank Fusion:

`RRF Score(d) = Σ 1 / (k + rank(d))`

### 4. Metadata Filtering

Supports exact filtering by source and tag, along with date-range filtering.

### 5. Benchmarking

Measures:
- Recall@5
- p95 latency
- Mean retrieval latency

## Setup

Create and activate a virtual environment:

```cmd
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```cmd
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key
```

Never commit your real API key.

## Execute Tasks

```cmd
python tasks\prepare_dataset.py
python tasks\task1_dense.py
python tasks\task2_sparse.py
python tasks\task3_hybrid.py
python tasks\task4_metadata.py
python tasks\task5_benchmark.py
```

Generate evidence:

```cmd
python tasks\generate_evidence.py
```

Run automated tests:

```cmd
pytest tests -v
```

## Benchmark Results

| Strategy | Recall@5 | p95 Latency |
|---|---:|---:|
| Dense | 91.7% | 1116.96 ms |
| Sparse BM25 | 91.7% | 0.53 ms |
| Hybrid RRF | 91.7% | 412.54 ms |

Evaluation used 12 labelled queries and a 12-document corpus.

## Automated Testing

- Total tests: 13
- Passed: 13
- Failed: 0

## Evidence

The `evidence/assessment_evidence.json` file records:
- Environment information
- Task completion status
- Test results
- Benchmark metrics

Detailed execution outputs are stored in `reports/`, and benchmark traces are stored in `traces/`.

## Limitations

- The demonstration corpus is small.
- Dense retrieval depends on an external embedding API.
- Benchmark latency depends on network conditions, API response times, and local hardware.
- Larger production datasets require additional indexing, monitoring, and evaluation.

## Conclusion

This project demonstrates dense, sparse, and hybrid retrieval, metadata filtering, and quantitative retrieval evaluation in a reproducible Python implementation.
