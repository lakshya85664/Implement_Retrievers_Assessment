
# Retrieval System Architecture

## 1. Overview

The system implements three retrieval strategies over a shared document corpus:

- Dense vector retrieval
- Sparse lexical retrieval
- Hybrid retrieval using Reciprocal Rank Fusion

Metadata filtering and benchmarking operate on retrieval outputs.

## 2. High-Level Architecture

```mermaid
flowchart TD
    A[Document Corpus] --> B[Dense Retriever]
    A --> C[Sparse BM25 Retriever]

    B --> D[Hybrid Retriever]
    C --> D

    D --> E[Reciprocal Rank Fusion]
    B --> F[Retrieved Results]
    C --> F
    E --> F

    F --> G[Metadata Filter]
    G --> H[Benchmark Evaluation]

    I[Labelled Queries] --> B
    I --> C
    I --> D

    H --> J[Recall@5]
    H --> K[p95 Latency]
    H --> L[Execution Traces]
```

## 3. Components

### Dense Retriever

- Generates document embeddings.
- Builds a FAISS vector index.
- Embeds incoming queries.
- Retrieves semantically similar documents.
- Returns document identifiers, metadata, and similarity scores.

### Sparse Retriever

- Tokenizes documents and queries.
- Builds a BM25 index.
- Calculates lexical relevance scores.
- Returns the highest-ranked documents.

### Hybrid Retriever

- Executes dense and sparse retrieval.
- Combines ranked results using RRF.
- Produces a unified ranking.

### Metadata Filter

Supports:
- Exact source filtering.
- Exact tag filtering.
- Date-range filtering.

### Benchmark Engine

Evaluates retrieval using labelled query data.

Metrics:
- Recall@5: proportion of relevant documents retrieved in the first five results.
- p95 latency: 95th-percentile retrieval latency.

## 4. Reciprocal Rank Fusion

For a document d:

RRF(d) = Σ 1 / (k + rank(d))

The implementation uses k = 60.

The final score is calculated by adding contributions from the dense and sparse ranked lists.

## 5. Data Flow

1. Load documents from the corpus.
2. Initialize the retrieval strategies.
3. Submit a query.
4. Retrieve relevant documents.
5. Optionally apply metadata filters.
6. Evaluate results against labelled relevant document IDs.
7. Record latency and retrieval traces.
8. Save reports and evidence.

## 6. Reliability Considerations

- Validate empty documents and queries.
- Validate top-k and benchmark parameters.
- Keep API credentials in environment variables.
- Record retrieval outputs and benchmark traces.
- Use automated tests to validate expected behavior.

## 7. Current Evaluation Scope

The assessment uses:
- 12 corpus documents.
- 12 labelled queries.
- Recall@5.
- p95 latency.
- 13 automated tests.

Results should be interpreted within this evaluation scope.
