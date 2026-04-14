# VectorFlow Quick Start Guide

## Installation

```bash
cd vectorflow
pip install -r requirements.txt
```

## Quick Examples

### 1. Basic Vector Storage

```python
from vectorflow.storage.vector_store import VectorStore
import numpy as np

# Create store
store = VectorStore(dimension=128)

# Add vectors
vectors = np.random.rand(100, 128).astype(np.float32)
ids = store.add_vectors(vectors)

# Retrieve vector
vec = store.get_vector(0)

# Save to disk
store.save("my_vectors.npy")
```

### 2. Similarity Search

```python
from vectorflow.index.flat import FlatIndex

# Create index
index = FlatIndex(store, metric="cosine")

# Search
query = np.random.rand(128).astype(np.float32)
results = index.search(query, top_k=5)

# Results: [(vector_id, similarity_score), ...]
for vec_id, score in results:
    print(f"ID: {vec_id}, Score: {score:.4f}")
```

### 3. With Metadata

```python
from vectorflow.storage.metadata_store import MetadataStore

# Create metadata store
metadata = MetadataStore("metadata.db")

# Add metadata
metadata.insert_metadata(
    internal_id=0,
    user_id="document_1",
    metadata={"title": "My Document", "category": "tech"}
)

# Filter by metadata
tech_docs = metadata.filter_by_metadata({"category": "tech"})

# Search within filtered results
results = index.search(query, top_k=5, filter_ids=tech_docs)
```

### 4. Complete Example

```python
from vectorflow import VectorStore, FlatIndex, MetadataStore
import numpy as np

# 1. Setup
store = VectorStore(dimension=128, filepath="vectors.npy")
metadata = MetadataStore("metadata.db")
index = FlatIndex(store, metric="cosine")

# 2. Add data
for i in range(100):
    vec = np.random.rand(128).astype(np.float32)
    vec_id = store.add_vector(vec)

    metadata.insert_metadata(
        internal_id=vec_id,
        user_id=f"doc_{i}",
        metadata={"category": f"cat_{i % 5}"}
    )

# 3. Search
query = np.random.rand(128).astype(np.float32)
results = index.search(query, top_k=10)

# 4. Display results with metadata
for vec_id, score in results:
    meta = metadata.get_metadata(vec_id)
    print(f"{meta['user_id']}: {score:.4f} - {meta['metadata']}")

# 5. Save
store.save()
index.save("index.pkl")
```

## Common Operations

### Vector Operations

```python
# Add single vector
vec_id = store.add_vector(vector)

# Add batch
vec_ids = store.add_vectors(batch_of_vectors)

# Update vector
store.update_vector(vec_id, new_vector)

# Delete vector
store.delete_vector(vec_id)

# Get normalized vectors (for cosine similarity)
normalized = store.get_normalized_vectors()

# Get statistics
stats = store.get_stats()
print(f"Vectors: {stats['count']}, Size: {stats['size_mb']} MB")
```

### Index Operations

```python
# Create index
index = FlatIndex(store, metric="cosine")  # or "euclidean", "dot"

# Search
results = index.search(query, top_k=10)

# Search with filter
filtered_results = index.search(query, top_k=10, filter_ids=[1,2,3])

# Save/load
index.save("index.pkl")
index.load("index.pkl")

# Get stats
stats = index.get_stats()
```

### Metadata Operations

```python
# Insert
metadata.insert_metadata(internal_id=0, user_id="doc_0", metadata={...})

# Batch insert
metadata.batch_insert_metadata([
    (0, "doc_0", {"key": "val"}),
    (1, "doc_1", {"key": "val"}),
])

# Get by internal ID
meta = metadata.get_metadata(0)

# Get by user ID
meta = metadata.get_metadata_by_user_id("doc_0")

# Update
metadata.update_metadata(0, {"new_key": "new_val"}, merge=True)

# Filter
ids = metadata.filter_by_metadata({"category": "tech"})

# Delete
metadata.delete_metadata(0)
```

## Distance Metrics

### Cosine Similarity
- **Range:** [-1, 1]
- **Higher is better**
- **Use for:** Text embeddings, normalized vectors
- **Formula:** dot(a, b) / (||a|| * ||b||)

```python
index = FlatIndex(store, metric="cosine")
```

### Euclidean Distance (L2)
- **Range:** [0, ∞)
- **Lower is better**
- **Use for:** Spatial data, unnormalized vectors
- **Formula:** sqrt(sum((a - b)²))

```python
index = FlatIndex(store, metric="euclidean")
```

### Dot Product
- **Range:** (-∞, ∞)
- **Higher is better**
- **Use for:** Pre-normalized vectors
- **Formula:** sum(a * b)

```python
index = FlatIndex(store, metric="dot")
```

## Testing

```bash
# Run all tests
pytest tests/unit/ -v

# Run specific test file
pytest tests/unit/test_vector_store.py -v

# Run with coverage
pytest tests/unit/ --cov=vectorflow --cov-report=html
```

## Performance Tips

1. **Use normalized vectors for cosine similarity**
   ```python
   vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
   store.add_vectors(vectors)
   index = FlatIndex(store, metric="cosine", use_normalized=True)
   ```

2. **Enable memory mapping for large datasets**
   ```python
   store = VectorStore(dimension=128, filepath="vectors.npy", enable_mmap=True)
   ```

3. **Use batch operations**
   ```python
   # Good: batch insert
   ids = store.add_vectors(many_vectors)

   # Slow: single inserts in loop
   for vec in many_vectors:
       store.add_vector(vec)
   ```

4. **Pre-allocate capacity**
   ```python
   store = VectorStore(dimension=128, initial_capacity=100000)
   ```

## Troubleshooting

### "Dimension mismatch" error
```python
# Ensure all vectors have the same dimension
assert vector.shape[-1] == store.dimension
```

### "Out of range" error
```python
# Check vector ID is valid
assert 0 <= vec_id < store.count
```

### Slow search performance
```python
# For >10K vectors, wait for Phase 2 (HNSW index)
# Current flat index is O(n) - suitable for <10K vectors
```

### Memory issues with large datasets
```python
# Enable memory mapping
store = VectorStore(dimension=128, filepath="vectors.npy", enable_mmap=True)
```

## Next Steps

- ✅ Phase 1 Complete: Core vector storage
- ⏳ Phase 2: HNSW index for fast search
- ⏳ Phase 3: REST API with FastAPI
- ⏳ Phase 4: Persistence & recovery
- ⏳ Phase 5: Distributed system
- ⏳ Phase 6: AI integrations

## Resources

- Full example: `examples/basic_usage.py`
- API documentation: `docs/api_reference.md` (coming in Phase 3)
- Architecture: `docs/architecture.md` (coming in Phase 2)
