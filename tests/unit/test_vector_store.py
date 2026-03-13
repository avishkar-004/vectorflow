"""Tests for vector storage."""

import pytest
import numpy as np
import tempfile
from pathlib import Path

from vectorflow.storage.vector_store import VectorStore


class TestVectorStoreBasics:
    """Test basic vector store operations."""

    def test_initialization(self):
        """Test vector store initialization."""
        store = VectorStore(dimension=128)
        assert store.dimension == 128
        assert store.count == 0
        assert store.capacity > 0

    def test_invalid_dimension(self):
        """Invalid dimension should raise ValueError."""
        with pytest.raises(ValueError):
            VectorStore(dimension=0)

        with pytest.raises(ValueError):
            VectorStore(dimension=-1)

    def test_add_single_vector(self):
        """Test adding a single vector."""
        store = VectorStore(dimension=4)
        vector = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

        vector_id = store.add_vector(vector)

        assert vector_id == 0
        assert store.count == 1
        assert np.allclose(store.get_vector(0), vector)

    def test_add_multiple_vectors(self):
        """Test adding multiple vectors at once."""
        store = VectorStore(dimension=3)
        vectors = np.array([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
        ], dtype=np.float32)

        ids = store.add_vectors(vectors)

        assert ids == [0, 1, 2]
        assert store.count == 3
        assert np.allclose(store.get_vector(1), vectors[1])

    def test_add_vector_wrong_dimension(self):
        """Adding vector with wrong dimension should raise ValueError."""
        store = VectorStore(dimension=3)
        vector = np.array([1.0, 2.0], dtype=np.float32)  # Wrong dimension

        with pytest.raises(ValueError):
            store.add_vector(vector)

    def test_get_vector_out_of_range(self):
        """Getting non-existent vector should raise IndexError."""
        store = VectorStore(dimension=3)

        with pytest.raises(IndexError):
            store.get_vector(0)

        with pytest.raises(IndexError):
            store.get_vector(10)

    def test_get_multiple_vectors(self):
        """Test retrieving multiple vectors."""
        store = VectorStore(dimension=2)
        vectors = np.array([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ], dtype=np.float32)
        store.add_vectors(vectors)

        retrieved = store.get_vectors([0, 2])

        assert retrieved.shape == (2, 2)
        assert np.allclose(retrieved[0], vectors[0])
        assert np.allclose(retrieved[1], vectors[2])

    def test_get_all_vectors(self):
        """Test retrieving all vectors."""
        store = VectorStore(dimension=2)
        vectors = np.array([
            [1.0, 2.0],
            [3.0, 4.0],
        ], dtype=np.float32)
        store.add_vectors(vectors)

        all_vectors = store.get_all_vectors()

        assert all_vectors.shape == (2, 2)
        assert np.allclose(all_vectors, vectors)


class TestVectorStoreUpdate:
    """Test vector update operations."""

    def test_update_vector(self):
        """Test updating an existing vector."""
        store = VectorStore(dimension=3)
        original = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        store.add_vector(original)

        new_vector = np.array([4.0, 5.0, 6.0], dtype=np.float32)
        store.update_vector(0, new_vector)

        assert np.allclose(store.get_vector(0), new_vector)

    def test_update_vector_wrong_dimension(self):
        """Updating with wrong dimension should raise ValueError."""
        store = VectorStore(dimension=3)
        store.add_vector(np.array([1.0, 2.0, 3.0], dtype=np.float32))

        wrong_vector = np.array([1.0, 2.0], dtype=np.float32)
        with pytest.raises(ValueError):
            store.update_vector(0, wrong_vector)

    def test_delete_vector(self):
        """Test marking a vector as deleted."""
        store = VectorStore(dimension=2)
        store.add_vector(np.array([1.0, 2.0], dtype=np.float32))

        store.delete_vector(0)

        # Deleted vector should be all zeros
        assert np.allclose(store.get_vector(0), np.zeros(2))


class TestVectorStoreNormalization:
    """Test normalized vector operations."""

    def test_get_normalized_vectors(self):
        """Test getting normalized vectors."""
        store = VectorStore(dimension=2)
        vectors = np.array([
            [3.0, 4.0],  # Length = 5
            [1.0, 0.0],  # Length = 1
        ], dtype=np.float32)
        store.add_vectors(vectors)

        normalized = store.get_normalized_vectors()

        # Check that all vectors have unit length
        norms = np.linalg.norm(normalized, axis=1)
        assert np.allclose(norms, 1.0)

        # Check directions are preserved
        assert np.allclose(normalized[0], [0.6, 0.8])
        assert np.allclose(normalized[1], [1.0, 0.0])

    def test_normalized_vectors_caching(self):
        """Test that normalized vectors are cached."""
        store = VectorStore(dimension=2)
        store.add_vector(np.array([3.0, 4.0], dtype=np.float32))

        norm1 = store.get_normalized_vectors()
        norm2 = store.get_normalized_vectors()

        # Should return the same cached array
        assert norm1 is norm2

    def test_normalized_cache_invalidation(self):
        """Test that normalized cache is invalidated on updates."""
        store = VectorStore(dimension=2)
        store.add_vector(np.array([3.0, 4.0], dtype=np.float32))

        norm1 = store.get_normalized_vectors()

        # Add another vector (should invalidate cache)
        store.add_vector(np.array([1.0, 0.0], dtype=np.float32))

        norm2 = store.get_normalized_vectors()

        # Should be different objects
        assert norm1 is not norm2
        assert len(norm2) == 2


class TestVectorStoreResize:
    """Test storage resizing."""

    def test_automatic_resize(self):
        """Test automatic resizing when capacity is exceeded."""
        store = VectorStore(dimension=2, initial_capacity=2)

        assert store.capacity == 2

        # Add more vectors than initial capacity
        for i in range(5):
            store.add_vector(np.array([float(i), float(i+1)], dtype=np.float32))

        assert store.count == 5
        assert store.capacity >= 5

        # Verify all vectors are accessible
        for i in range(5):
            vec = store.get_vector(i)
            assert np.allclose(vec, [float(i), float(i+1)])


class TestVectorStorePersistence:
    """Test saving and loading vectors."""

    def test_save_and_load(self):
        """Test saving and loading vectors."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = Path(tmpdir) / "vectors.npy"

            # Create and save
            store1 = VectorStore(dimension=3, filepath=str(filepath), enable_mmap=False)
            vectors = np.array([
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
            ], dtype=np.float32)
            store1.add_vectors(vectors)
            store1.save()

            # Load into new store
            store2 = VectorStore(dimension=3, enable_mmap=False)
            store2.load(str(filepath))

            assert store2.count == 2
            assert np.allclose(store2.get_all_vectors(), vectors)

    def test_load_nonexistent_file(self):
        """Loading from non-existent file should raise FileNotFoundError."""
        store = VectorStore(dimension=3)

        with pytest.raises(FileNotFoundError):
            store.load("/nonexistent/file.npy")


class TestVectorStoreCompact:
    """Test compacting storage."""

    def test_compact_removes_deleted(self):
        """Test that compact removes deleted vectors."""
        store = VectorStore(dimension=2)

        vectors = np.array([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ], dtype=np.float32)
        store.add_vectors(vectors)

        # Delete middle vector
        store.delete_vector(1)

        # Compact
        num_removed, id_mapping = store.compact()

        assert num_removed == 1
        assert store.count == 2
        assert 0 in id_mapping
        assert 2 in id_mapping
        assert 1 not in id_mapping


class TestVectorStoreStats:
    """Test statistics reporting."""

    def test_get_stats(self):
        """Test getting statistics."""
        store = VectorStore(dimension=128, initial_capacity=1000)
        vectors = np.random.rand(100, 128).astype(np.float32)
        store.add_vectors(vectors)

        stats = store.get_stats()

        assert stats['count'] == 100
        assert stats['capacity'] == 1000
        assert stats['dimension'] == 128
        assert stats['utilization'] == 0.1
        assert 'size_mb' in stats

    def test_len(self):
        """Test __len__ method."""
        store = VectorStore(dimension=3)
        assert len(store) == 0

        store.add_vector(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        assert len(store) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
