# VectorFlow — Vector Database for AI Applications

**VectorFlow** is a Python-based vector database project focused on storing, indexing, and searching high-dimensional vectors. It explores the core concepts behind vector databases and approximate nearest-neighbor (ANN) search used in semantic search and AI applications.

The project implements vector storage, metadata management, similarity search, and an HNSW graph index.

## Key Features

### 1. Vector Storage
- Fixed-dimensional vector storage using NumPy.
- Memory-mapped file support for efficient data access.
- Dynamic vector storage and capacity management.
- Vector insertion and retrieval.

### 2. Similarity Search

Supports two indexing approaches:

**Flat Index**
- Exact nearest-neighbor search.
- Supports cosine similarity and distance metrics.
- Provides a baseline for evaluating approximate search.

**HNSW Index**
- Hierarchical Navigable Small World graph.
- Approximate nearest-neighbor search.
- Configurable graph parameters such as `M` and `ef_construction`.
- Search parameter `ef` to control the search accuracy and performance trade-off.

### 3. Metadata Management
- SQLite-based metadata storage.
- Associate metadata with vector IDs.
- Store structured JSON metadata.
- Filter vectors using metadata conditions.

### 4. API Foundation
- Pydantic models for API request and response validation.
- FastAPI and Uvicorn included in the project dependencies.
- API schemas and foundations for exposing vector operations through REST endpoints.

### 5. Persistence
- Save and load vector data.
- Persist HNSW index structures.
- SQLite-backed metadata storage.

## Architecture

```text
                 Application
                      |
                      v
              VectorFlow Library
                      |
          +-----------+-----------+
          |                       |
          v                       v
     Vector Store             Metadata Store
     (NumPy / mmap)             (SQLite)
          |
          v
      Index Layer
          |
      +---+---+
      |       |
      v       v
     Flat    HNSW
     Index   Index
      |       |
      +---+---+
          |
          v
    Similarity Search
          |
          v
     Ranked Results
```

## Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.11+ |
| Numerical Computing | NumPy |
| Optimization | Numba |
| Vector Indexing | Flat Index, HNSW |
| Metadata Storage | SQLite |
| API Foundation | FastAPI, Pydantic |
| Testing | Pytest |
| Package Management | pip, setuptools |

## Project Structure

```text
vectorflow/
├── vectorflow/
│   ├── index/
│   │   ├── base.py
│   │   ├── distance.py
│   │   ├── flat.py
│   │   └── hnsw.py
│   │
│   ├── storage/
│   │   ├── vector_store.py
│   │   └── metadata_store.py
│   │
│   ├── api/
│   │   └── models.py
│   │
│   └── utils/
│
├── examples/
│   └── basic_usage.py
│
├── tests/
│   └── unit/
│
├── docs/
├── GETTING_STARTED.md
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.11 or higher
- pip
- Git

### Clone the Repository

```bash
git clone https://github.com/avishkar-004/vectorflow.git
cd vectorflow
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

Alternatively, install the project with its development dependencies:

```bash
pip install -e ".[dev]"
```

### Run the Basic Example

```bash
python examples/basic_usage.py
```

The example demonstrates:

- Creating a vector store.
- Adding sample vectors.
- Storing metadata.
- Creating a Flat Index.
- Performing similarity searches.
- Filtering search results using metadata.
- Saving vector data and index information.

## Usage Example

```python
import numpy as np

from vectorflow.storage.vector_store import VectorStore
from vectorflow.index.flat import FlatIndex

# Create vector storage
store = VectorStore(
    dimension=128,
    filepath="vectors.npy",
    enable_mmap=True
)

# Generate sample vectors
vectors = np.random.rand(1000, 128).astype(np.float32)

# Add vectors to storage
vector_ids = store.add_vectors(vectors)

# Create an exact similarity search index
index = FlatIndex(store, metric="cosine")

# Create a query vector
query = vectors[0]

# Find the top 5 similar vectors
results = index.search(query, top_k=5)

for vector_id, score in results:
    print(f"Vector ID: {vector_id}, Score: {score:.4f}")

# Save vector data and index
store.save()
index.save("index.pkl")
```

## Using HNSW Index

VectorFlow also provides an HNSW implementation for approximate nearest-neighbor search.

```python
from vectorflow.index.hnsw import HNSWIndex

# Create an HNSW index
hnsw = HNSWIndex(
    store,
    M=16,
    ef_construction=200,
    metric="cosine"
)

# Add vectors to the index
hnsw.batch_insert(vector_ids)

# Search for similar vectors
results = hnsw.search(
    query,
    top_k=5,
    ef=50
)

for vector_id, score in results:
    print(f"Vector ID: {vector_id}, Score: {score:.4f}")
```

## Testing

Run the unit tests:

```bash
pytest tests/unit/ -v
```

Run tests with coverage:

```bash
pytest tests/unit/ --cov=vectorflow --cov-report=html
```

## Current Implementation Status

| Component | Status |
|---|---|
| Vector Storage | Implemented |
| Memory-Mapped Storage | Implemented |
| Metadata Storage | Implemented |
| Distance Metrics | Implemented |
| Flat Index | Implemented |
| HNSW Index | Implemented |
| API Data Models | Implemented |
| Complete FastAPI Server | In Progress |
| Write-Ahead Logging | Planned |
| Checkpointing and Recovery | Planned |
| Distributed Sharding | Planned |
| RAG Pipeline Integration | Planned |

## Future Improvements

- Complete the FastAPI server and REST endpoints.
- Implement Write-Ahead Logging and checkpoint-based recovery.
- Add distributed sharding and query routing.
- Improve metadata filtering and query execution.
- Integrate embedding-generation models.
- Build end-to-end semantic search and RAG examples.
- Add reproducible performance benchmarks.

## Learning Objectives

This project explores:

- Vector databases and embedding storage.
- Exact and approximate nearest-neighbor search.
- HNSW graph algorithms.
- Similarity and distance metrics.
- Memory-mapped file operations.
- Metadata management using SQLite.
- Python software architecture and testing.

## References

- [HNSW Research Paper — Malkov and Yashunin (2018)](https://arxiv.org/abs/1603.09320)
- [NumPy Documentation](https://numpy.org/doc/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [SQLite Documentation](https://www.sqlite.org/docs.html)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

**Author:** [Avishkar Pawar](https://github.com/avishkar-004)
