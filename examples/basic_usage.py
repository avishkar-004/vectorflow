"""
Basic usage example for VectorFlow Phase 1.

This example demonstrates:
- Creating a vector store
- Adding vectors
- Creating an index
- Performing similarity search
- Storing metadata
"""

import numpy as np
from pathlib import Path
import tempfile

from vectorflow.storage.vector_store import VectorStore
from vectorflow.storage.metadata_store import MetadataStore
from vectorflow.index.flat import FlatIndex


def main():
    """Run basic usage example."""
    print("=" * 60)
    print("VectorFlow Phase 1: Basic Usage Example")
    print("=" * 60)
    print()

    # Create temporary directory for this example
    tmpdir = tempfile.mkdtemp()
    print(f"Using temporary directory: {tmpdir}\n")

    # ========================================
    # 1. Create Vector Store
    # ========================================
    print("1. Creating Vector Store")
    print("-" * 60)

    dimension = 128
    vector_store = VectorStore(
        dimension=dimension,
        filepath=str(Path(tmpdir) / "vectors.npy"),
        enable_mmap=True
    )

    print(f"✓ Created vector store with dimension {dimension}")
    print(f"  Initial capacity: {vector_store.capacity}")
    print()

    # ========================================
    # 2. Add Vectors
    # ========================================
    print("2. Adding Vectors")
    print("-" * 60)

    # Generate random vectors
    num_vectors = 1000
    vectors = np.random.rand(num_vectors, dimension).astype(np.float32)

    # Normalize vectors for better cosine similarity results
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    vector_ids = vector_store.add_vectors(vectors)

    print(f"✓ Added {num_vectors} vectors")
    print(f"  Vector IDs: {vector_ids[:5]}... (showing first 5)")
    print(f"  Current count: {vector_store.count}")
    print(f"  Storage size: {vector_store.get_stats()['size_mb']:.2f} MB")
    print()

    # ========================================
    # 3. Create Metadata Store
    # ========================================
    print("3. Creating Metadata Store")
    print("-" * 60)

    metadata_store = MetadataStore(str(Path(tmpdir) / "metadata.db"))

    # Add metadata for some vectors
    for i in range(100):  # Add metadata for first 100 vectors
        category = f"category_{i % 5}"  # 5 different categories
        metadata_store.insert_metadata(
            internal_id=i,
            user_id=f"vec_{i}",
            metadata={
                "category": category,
                "value": np.random.randint(0, 100),
                "description": f"Vector {i}"
            }
        )

    print(f"✓ Added metadata for 100 vectors")
    print(f"  Total entries: {metadata_store.count()}")
    print(f"  Database size: {metadata_store.get_stats()['db_size_mb']:.4f} MB")
    print()

    # ========================================
    # 4. Create Index
    # ========================================
    print("4. Creating Flat Index")
    print("-" * 60)

    index = FlatIndex(vector_store, metric="cosine")

    print(f"✓ Created flat index")
    print(f"  Metric: {index.metric}")
    print(f"  Vectors indexed: {len(index)}")
    print()

    # ========================================
    # 5. Perform Search
    # ========================================
    print("5. Performing Similarity Search")
    print("-" * 60)

    # Create a query vector (similar to first vector)
    query = vectors[0] + np.random.randn(dimension).astype(np.float32) * 0.1
    query = query / np.linalg.norm(query)  # Normalize

    top_k = 5
    results = index.search(query, top_k=top_k)

    print(f"✓ Search completed")
    print(f"  Query vector shape: {query.shape}")
    print(f"  Top {top_k} results:")
    print()

    for rank, (vec_id, score) in enumerate(results, 1):
        # Get metadata if available
        metadata = metadata_store.get_metadata(vec_id)
        user_id = metadata['user_id'] if metadata else f"vec_{vec_id}"

        print(f"  Rank {rank}:")
        print(f"    Vector ID: {vec_id}")
        print(f"    User ID: {user_id}")
        print(f"    Similarity Score: {score:.4f}")

        if metadata and metadata['metadata']:
            print(f"    Metadata: {metadata['metadata']}")
        print()

    # ========================================
    # 6. Filter by Metadata
    # ========================================
    print("6. Searching with Metadata Filter")
    print("-" * 60)

    # Filter by category
    filtered_ids = metadata_store.filter_by_metadata({"category": "category_0"})

    print(f"✓ Filtered by category='category_0'")
    print(f"  Matching vectors: {len(filtered_ids)}")

    # Search only within filtered vectors
    filtered_results = index.search(query, top_k=3, filter_ids=filtered_ids)

    print(f"  Top 3 results within filter:")
    for rank, (vec_id, score) in enumerate(filtered_results, 1):
        metadata = metadata_store.get_metadata(vec_id)
        print(f"    {rank}. ID={vec_id}, Score={score:.4f}, "
              f"Category={metadata['metadata']['category']}")
    print()

    # ========================================
    # 7. Save Index
    # ========================================
    print("7. Saving Index and Data")
    print("-" * 60)

    # Save vector store
    vector_store.save()
    print("✓ Saved vector store")

    # Save index
    index_path = Path(tmpdir) / "index.pkl"
    index.save(str(index_path))
    print(f"✓ Saved index to {index_path}")
    print()

    # ========================================
    # 8. Statistics
    # ========================================
    print("8. Final Statistics")
    print("-" * 60)

    vector_stats = vector_store.get_stats()
    print("Vector Store:")
    print(f"  Vectors: {vector_stats['count']}")
    print(f"  Dimension: {vector_stats['dimension']}")
    print(f"  Size: {vector_stats['size_mb']:.2f} MB")
    print(f"  Utilization: {vector_stats['utilization']*100:.1f}%")
    print()

    metadata_stats = metadata_store.get_stats()
    print("Metadata Store:")
    print(f"  Entries: {metadata_stats['count']}")
    print(f"  With metadata: {metadata_stats['with_metadata']}")
    print(f"  Size: {metadata_stats['db_size_mb']:.4f} MB")
    print()

    index_stats = index.get_stats()
    print("Index:")
    print(f"  Type: {index_stats['type']}")
    print(f"  Vectors: {index_stats['num_vectors']}")
    print(f"  Metric: {index_stats['metric']}")
    print(f"  Recall: {index_stats['recall']*100:.0f}%")
    print(f"  Search complexity: {index_stats['search_complexity']}")
    print()

    print("=" * 60)
    print("Example completed successfully!")
    print("=" * 60)

    # Cleanup
    metadata_store.close()


if __name__ == "__main__":
    main()
