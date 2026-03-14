"""Tests for flat index."""

import pytest
import numpy as np
import tempfile
from pathlib import Path

from vectorflow.storage.vector_store import VectorStore
from vectorflow.index.flat import FlatIndex


class TestFlatIndexBasics:
    """Test basic flat index operations."""

    def test_initialization(self):
        """Test flat index initialization."""
        store = VectorStore(dimension=4)
        vectors = np.random.rand(10, 4).astype(np.float32)
        store.add_vectors(vectors)

        index = FlatIndex(store, metric="cosine")

        assert len(index) == 10
        assert index.metric == "cosine"

    def test_invalid_metric(self):
        """Invalid metric should raise ValueError."""
        store = VectorStore(dimension=4)

        with pytest.raises(ValueError):
            FlatIndex(store, metric="invalid")

    def test_insert(self):
        """Test inserting vectors into index."""
        store = VectorStore(dimension=3)
        index = FlatIndex(store, metric="cosine")

        vector = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        vector_id = store.add_vector(vector)
        index.insert(vector_id)

        assert len(index) == 1

    def test_batch_insert(self):
        """Test batch inserting vectors."""
        store = VectorStore(dimension=3)
        index = FlatIndex(store, metric="cosine")

        vectors = np.random.rand(5, 3).astype(np.float32)
        vector_ids = store.add_vectors(vectors)
        index.batch_insert(vector_ids)

        assert len(index) == 5

    def test_delete(self):
        """Test deleting vectors from index."""
        store = VectorStore(dimension=3)
        vectors = np.random.rand(3, 3).astype(np.float32)
        store.add_vectors(vectors)

        index = FlatIndex(store, metric="cosine")

        deleted = index.delete(1)

        assert deleted is True
        assert len(index) == 2
        assert 1 not in index.vector_ids


class TestFlatIndexSearch:
    """Test search operations."""

    def test_search_cosine_similarity(self):
        """Test search with cosine similarity."""
        store = VectorStore(dimension=3)
        vectors = np.array([
            [1.0, 0.0, 0.0],  # ID 0
            [0.0, 1.0, 0.0],  # ID 1
            [0.0, 0.0, 1.0],  # ID 2
            [0.7, 0.7, 0.0],  # ID 3 (similar to query)
        ], dtype=np.float32)
        store.add_vectors(vectors)

        index = FlatIndex(store, metric="cosine")

        # Query similar to [1, 1, 0]
        query = np.array([1.0, 1.0, 0.0], dtype=np.float32)
        results = index.search(query, top_k=2)

        assert len(results) == 2
        # Should return ID 3 first (most similar)
        assert results[0][0] == 3
        assert results[0][1] > results[1][1]  # Higher score is better

    def test_search_euclidean_distance(self):
        """Test search with Euclidean distance."""
        store = VectorStore(dimension=2)
        vectors = np.array([
            [0.0, 0.0],  # ID 0 (closest to origin)
            [10.0, 10.0],  # ID 1 (far from origin)
            [1.0, 1.0],  # ID 2 (close to origin)
        ], dtype=np.float32)
        store.add_vectors(vectors)

        index = FlatIndex(store, metric="euclidean")

        query = np.array([0.0, 0.0], dtype=np.float32)
        results = index.search(query, top_k=2)

        assert len(results) == 2
        # Should return ID 0 first (closest)
        assert results[0][0] == 0
        assert results[0][1] < results[1][1]  # Lower distance is better

    def test_search_with_filter(self):
        """Test search with filtered IDs."""
        store = VectorStore(dimension=3)
        vectors = np.random.rand(10, 3).astype(np.float32)
        store.add_vectors(vectors)

        index = FlatIndex(store, metric="cosine")

        query = np.random.rand(3).astype(np.float32)
        filter_ids = [1, 3, 5, 7]  # Only search these IDs

        results = index.search(query, top_k=2, filter_ids=filter_ids)

        assert len(results) <= 2
        # All results should be from filtered IDs
        for vec_id, _ in results:
            assert vec_id in filter_ids

    def test_search_empty_index(self):
        """Search on empty index should return empty list."""
        store = VectorStore(dimension=3)
        index = FlatIndex(store, metric="cosine")

        query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        results = index.search(query, top_k=5)

        assert results == []

    def test_search_wrong_dimension(self):
        """Search with wrong dimension should raise ValueError."""
        store = VectorStore(dimension=3)
        vectors = np.random.rand(5, 3).astype(np.float32)
        store.add_vectors(vectors)

        index = FlatIndex(store, metric="cosine")

        query = np.array([1.0, 2.0], dtype=np.float32)  # Wrong dimension

        with pytest.raises(ValueError):
            index.search(query, top_k=2)

    def test_search_top_k_larger_than_database(self):
        """Top-k larger than database should return all vectors."""
        store = VectorStore(dimension=2)
        vectors = np.random.rand(3, 2).astype(np.float32)
        store.add_vectors(vectors)

        index = FlatIndex(store, metric="cosine")

        query = np.random.rand(2).astype(np.float32)
        results = index.search(query, top_k=10)

        assert len(results) == 3  # Only 3 vectors available


class TestFlatIndexPersistence:
    """Test saving and loading index."""

    def test_save_and_load(self):
        """Test saving and loading index."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "index.pkl"

            # Create and save index
            store = VectorStore(dimension=3)
            vectors = np.random.rand(5, 3).astype(np.float32)
            store.add_vectors(vectors)

            index1 = FlatIndex(store, metric="cosine")
            index1.save(str(filepath))

            # Load index
            index2 = FlatIndex(store, metric="euclidean")  # Different metric initially
            index2.load(str(filepath))

            assert len(index2) == 5
            assert index2.metric == "cosine"  # Should match loaded metric

    def test_load_nonexistent_file(self):
        """Loading from non-existent file should raise FileNotFoundError."""
        store = VectorStore(dimension=3)
        index = FlatIndex(store, metric="cosine")

        with pytest.raises(FileNotFoundError):
            index.load("/nonexistent/file.pkl")


class TestFlatIndexRebuild:
    """Test index rebuild."""

    def test_rebuild(self):
        """Test rebuilding index from vector store."""
        store = VectorStore(dimension=3)
        vectors = np.random.rand(5, 3).astype(np.float32)
        store.add_vectors(vectors)

        index = FlatIndex(store, metric="cosine")

        # Delete some vectors from index
        index.delete(1)
        index.delete(3)

        assert len(index) == 3

        # Rebuild should restore all vectors
        index.rebuild()

        assert len(index) == 5


class TestFlatIndexStats:
    """Test statistics reporting."""

    def test_get_stats(self):
        """Test getting index statistics."""
        store = VectorStore(dimension=128)
        vectors = np.random.rand(100, 128).astype(np.float32)
        store.add_vectors(vectors)

        index = FlatIndex(store, metric="cosine")

        stats = index.get_stats()

        assert stats['type'] == 'flat'
        assert stats['num_vectors'] == 100
        assert stats['metric'] == 'cosine'
        assert stats['dimension'] == 128
        assert stats['recall'] == 1.0  # Flat index has perfect recall
        assert stats['search_complexity'] == 'O(n)'


class TestFlatIndexPerfectRecall:
    """Test that flat index provides perfect recall."""

    def test_perfect_recall(self):
        """Flat index should find the exact nearest neighbor."""
        store = VectorStore(dimension=5)

        # Create vectors with known relationships
        query = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        exact_match = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        other_vectors = np.random.rand(10, 5).astype(np.float32)

        # Insert other vectors first
        store.add_vectors(other_vectors)
        # Insert exact match
        exact_match_id = store.add_vector(exact_match)

        index = FlatIndex(store, metric="cosine")

        results = index.search(query, top_k=1)

        # Should find the exact match
        assert results[0][0] == exact_match_id
        assert abs(results[0][1] - 1.0) < 1e-5  # Perfect cosine similarity


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
