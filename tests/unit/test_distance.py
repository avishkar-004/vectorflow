"""Tests for distance metrics."""

import pytest
import numpy as np

from vectorflow.index.distance import (
    cosine_similarity,
    euclidean_distance,
    dot_product,
    batch_cosine_similarity,
    batch_euclidean_distance,
    batch_dot_product,
    get_distance_function,
    is_similarity_metric,
    DistanceMetric,
)


class TestSingleVectorDistances:
    """Test distance functions for single vector pairs."""

    def test_cosine_similarity_identical(self):
        """Identical vectors should have cosine similarity of 1.0."""
        a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        b = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        assert abs(cosine_similarity(a, b) - 1.0) < 1e-6

    def test_cosine_similarity_orthogonal(self):
        """Orthogonal vectors should have cosine similarity of 0.0."""
        a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        assert abs(cosine_similarity(a, b) - 0.0) < 1e-6

    def test_cosine_similarity_opposite(self):
        """Opposite vectors should have cosine similarity of -1.0."""
        a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        b = np.array([-1.0, -2.0, -3.0], dtype=np.float32)
        assert abs(cosine_similarity(a, b) - (-1.0)) < 1e-6

    def test_cosine_similarity_zero_vector(self):
        """Zero vector should return 0.0."""
        a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        b = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        assert cosine_similarity(a, b) == 0.0

    def test_euclidean_distance_identical(self):
        """Identical vectors should have distance of 0.0."""
        a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        b = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        assert abs(euclidean_distance(a, b) - 0.0) < 1e-6

    def test_euclidean_distance_unit(self):
        """Distance between unit vectors should be sqrt(2)."""
        a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        expected = np.sqrt(2.0)
        assert abs(euclidean_distance(a, b) - expected) < 1e-6

    def test_dot_product_identical(self):
        """Dot product of identical vectors."""
        a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        b = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        expected = 1.0 + 4.0 + 9.0  # 14.0
        assert abs(dot_product(a, b) - expected) < 1e-6

    def test_dot_product_orthogonal(self):
        """Dot product of orthogonal vectors should be 0.0."""
        a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        assert abs(dot_product(a, b) - 0.0) < 1e-6


class TestBatchDistances:
    """Test batch distance functions."""

    def test_batch_cosine_similarity(self):
        """Test batch cosine similarity computation."""
        query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        vectors = np.array([
            [1.0, 0.0, 0.0],  # Identical
            [0.0, 1.0, 0.0],  # Orthogonal
            [-1.0, 0.0, 0.0],  # Opposite
        ], dtype=np.float32)

        similarities = batch_cosine_similarity(query, vectors)

        assert len(similarities) == 3
        assert abs(similarities[0] - 1.0) < 1e-6  # Identical
        assert abs(similarities[1] - 0.0) < 1e-6  # Orthogonal
        assert abs(similarities[2] - (-1.0)) < 1e-6  # Opposite

    def test_batch_euclidean_distance(self):
        """Test batch Euclidean distance computation."""
        query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        vectors = np.array([
            [1.0, 0.0, 0.0],  # Identical
            [0.0, 1.0, 0.0],  # sqrt(2) away
            [2.0, 0.0, 0.0],  # 1.0 away
        ], dtype=np.float32)

        distances = batch_euclidean_distance(query, vectors)

        assert len(distances) == 3
        assert abs(distances[0] - 0.0) < 1e-6
        assert abs(distances[1] - np.sqrt(2.0)) < 1e-6
        assert abs(distances[2] - 1.0) < 1e-6

    def test_batch_dot_product(self):
        """Test batch dot product computation."""
        query = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        vectors = np.array([
            [1.0, 2.0, 3.0],  # Same
            [0.0, 0.0, 0.0],  # Zero
            [1.0, 0.0, 0.0],  # Partial overlap
        ], dtype=np.float32)

        products = batch_dot_product(query, vectors)

        assert len(products) == 3
        assert abs(products[0] - 14.0) < 1e-6  # 1+4+9
        assert abs(products[1] - 0.0) < 1e-6
        assert abs(products[2] - 1.0) < 1e-6

    def test_batch_consistency(self):
        """Batch functions should match single-vector functions."""
        query = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        vectors = np.random.rand(10, 4).astype(np.float32)

        # Test cosine similarity
        batch_sims = batch_cosine_similarity(query, vectors)
        for i in range(len(vectors)):
            single_sim = cosine_similarity(query, vectors[i])
            assert abs(batch_sims[i] - single_sim) < 1e-5

        # Test Euclidean distance
        batch_dists = batch_euclidean_distance(query, vectors)
        for i in range(len(vectors)):
            single_dist = euclidean_distance(query, vectors[i])
            assert abs(batch_dists[i] - single_dist) < 1e-5

        # Test dot product
        batch_dots = batch_dot_product(query, vectors)
        for i in range(len(vectors)):
            single_dot = dot_product(query, vectors[i])
            assert abs(batch_dots[i] - single_dot) < 1e-5


class TestDistanceHelpers:
    """Test helper functions."""

    def test_get_distance_function_cosine(self):
        """Test getting cosine similarity function."""
        fn = get_distance_function("cosine", batch=False)
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([1.0, 0.0], dtype=np.float32)
        assert abs(fn(a, b) - 1.0) < 1e-6

    def test_get_distance_function_euclidean(self):
        """Test getting Euclidean distance function."""
        fn = get_distance_function("euclidean", batch=False)
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([1.0, 0.0], dtype=np.float32)
        assert abs(fn(a, b) - 0.0) < 1e-6

    def test_get_distance_function_batch(self):
        """Test getting batch distance function."""
        fn = get_distance_function("cosine", batch=True)
        query = np.array([1.0, 0.0], dtype=np.float32)
        vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        similarities = fn(query, vectors)
        assert len(similarities) == 2

    def test_get_distance_function_invalid(self):
        """Invalid metric should raise ValueError."""
        with pytest.raises(ValueError):
            get_distance_function("invalid_metric", batch=False)

    def test_is_similarity_metric(self):
        """Test similarity metric detection."""
        assert is_similarity_metric("cosine") is True
        assert is_similarity_metric("dot") is True
        assert is_similarity_metric("euclidean") is False
        assert is_similarity_metric("l2") is False

    def test_distance_metric_enum(self):
        """Test DistanceMetric enum."""
        assert DistanceMetric.COSINE == "cosine"
        assert DistanceMetric.EUCLIDEAN == "euclidean"
        assert DistanceMetric.DOT == "dot"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
