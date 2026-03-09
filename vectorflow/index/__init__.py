"""Indexing algorithms for vector search."""

from vectorflow.index.base import BaseIndex
from vectorflow.index.distance import (
    cosine_similarity,
    euclidean_distance,
    dot_product,
    batch_cosine_similarity,
    batch_euclidean_distance,
    batch_dot_product,
    DistanceMetric,
)

__all__ = [
    "BaseIndex",
    "cosine_similarity",
    "euclidean_distance",
    "dot_product",
    "batch_cosine_similarity",
    "batch_euclidean_distance",
    "batch_dot_product",
    "DistanceMetric",
]
