"""
Flat (brute-force) index for vector similarity search.

This provides a baseline implementation that compares the query vector
against all stored vectors. While not suitable for large datasets,
it provides perfect recall and serves as a reference implementation.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import pickle
from pathlib import Path

from vectorflow.index.base import BaseIndex
from vectorflow.index.distance import (
    get_distance_function,
    is_similarity_metric,
    DistanceMetric,
)
from vectorflow.storage.vector_store import VectorStore
from vectorflow.utils.logger import get_logger
from vectorflow.utils.metrics import timer

logger = get_logger(__name__)


class FlatIndex(BaseIndex):
    """
    Brute-force vector index that compares query against all vectors.

    This index provides 100% recall by exhaustively comparing the query
    vector against all stored vectors. It's simple and accurate but
    has O(n) search complexity.

    Use cases:
    - Baseline for comparing other indexes (recall, precision)
    - Small datasets (< 10,000 vectors)
    - Applications requiring perfect recall

    Attributes:
        vector_store: Storage for vectors
        metric: Distance metric to use
        vector_ids: List of vector IDs in the index
    """

    def __init__(
        self,
        vector_store: VectorStore,
        metric: str = "cosine",
        use_normalized: bool = True,
    ):
        """
        Initialize flat index.

        Args:
            vector_store: Vector storage instance
            metric: Distance metric ('cosine', 'euclidean', 'dot')
            use_normalized: Use pre-normalized vectors for cosine similarity

        Raises:
            ValueError: If metric is not supported
        """
        self.vector_store = vector_store
        self.metric = metric.lower()
        self.use_normalized = use_normalized and self.metric == "cosine"

        # Validate metric
        try:
            self.distance_fn = get_distance_function(self.metric, batch=True)
        except ValueError as e:
            raise ValueError(f"Unsupported metric: {metric}") from e

        # Track which vectors are in the index
        self.vector_ids: List[int] = list(range(vector_store.count))
        self._is_similarity = is_similarity_metric(self.metric)

        logger.info(
            f"Initialized FlatIndex with {len(self.vector_ids)} vectors, "
            f"metric={self.metric}"
        )

    def insert(self, vector_id: int, vector: Optional[np.ndarray] = None) -> None:
        """
        Add a vector to the index.

        Args:
            vector_id: Internal ID of the vector
            vector: Vector data (not used, as vectors are in vector_store)
        """
        if vector_id not in self.vector_ids:
            self.vector_ids.append(vector_id)
            logger.debug(f"Inserted vector {vector_id} into flat index")

    def batch_insert(self, vector_ids: List[int]) -> None:
        """
        Add multiple vectors to the index.

        Args:
            vector_ids: List of vector IDs to insert
        """
        new_ids = [vid for vid in vector_ids if vid not in self.vector_ids]
        self.vector_ids.extend(new_ids)
        logger.debug(f"Batch inserted {len(new_ids)} vectors into flat index")

    def delete(self, vector_id: int) -> bool:
        """
        Remove a vector from the index.

        Args:
            vector_id: Internal ID of the vector

        Returns:
            True if deleted, False if not found
        """
        if vector_id in self.vector_ids:
            self.vector_ids.remove(vector_id)
            logger.debug(f"Deleted vector {vector_id} from flat index")
            return True
        return False

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int,
        filter_ids: Optional[List[int]] = None,
        **kwargs
    ) -> List[Tuple[int, float]]:
        """
        Search for the top-k most similar vectors.

        Args:
            query_vector: Query vector
            top_k: Number of results to return
            filter_ids: Optional list of vector IDs to restrict search to
            **kwargs: Additional parameters (ignored for flat index)

        Returns:
            List of (vector_id, score) tuples, sorted by score

        Raises:
            ValueError: If query_vector dimension doesn't match
        """
        if len(query_vector) != self.vector_store.dimension:
            raise ValueError(
                f"Query dimension mismatch: expected {self.vector_store.dimension}, "
                f"got {len(query_vector)}"
            )

        if not self.vector_ids:
            logger.warning("Search called on empty index")
            return []

        # Determine which vectors to search
        search_ids = filter_ids if filter_ids is not None else self.vector_ids

        if not search_ids:
            return []

        with timer("flat_search"):
            # Get vectors to search
            if self.use_normalized:
                # Use pre-normalized vectors for faster cosine similarity
                all_vectors = self.vector_store.get_normalized_vectors()
                search_vectors = all_vectors[search_ids]
                # Normalize query too
                query_norm = np.linalg.norm(query_vector)
                if query_norm > 0:
                    query_normalized = query_vector / query_norm
                else:
                    query_normalized = query_vector
                query_to_use = query_normalized
            else:
                search_vectors = self.vector_store.get_vectors(search_ids)
                query_to_use = query_vector

            # Compute distances/similarities
            scores = self.distance_fn(query_to_use, search_vectors)

            # Get top-k results
            if self._is_similarity:
                # Higher is better (similarity)
                # Use argpartition for O(n + k log k) instead of O(n log n)
                if top_k >= len(scores):
                    top_indices = np.argsort(scores)[::-1]
                else:
                    top_indices = np.argpartition(scores, -top_k)[-top_k:]
                    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
            else:
                # Lower is better (distance)
                if top_k >= len(scores):
                    top_indices = np.argsort(scores)
                else:
                    top_indices = np.argpartition(scores, top_k)[:top_k]
                    top_indices = top_indices[np.argsort(scores[top_indices])]

            # Map back to original vector IDs
            results = [
                (search_ids[idx], float(scores[idx]))
                for idx in top_indices[:top_k]
            ]

        logger.debug(
            f"Flat search: {len(search_ids)} vectors, top_k={top_k}, "
            f"top score={results[0][1] if results else 'N/A'}"
        )

        return results

    def save(self, filepath: str) -> None:
        """
        Save the index to disk.

        Args:
            filepath: Path to save the index
        """
        save_path = Path(filepath)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        index_data = {
            'vector_ids': self.vector_ids,
            'metric': self.metric,
            'use_normalized': self.use_normalized,
        }

        with open(save_path, 'wb') as f:
            pickle.dump(index_data, f)

        logger.info(f"Saved flat index to {save_path}")

    def load(self, filepath: str) -> None:
        """
        Load the index from disk.

        Args:
            filepath: Path to load the index from
        """
        load_path = Path(filepath)

        if not load_path.exists():
            raise FileNotFoundError(f"Index file not found: {load_path}")

        with open(load_path, 'rb') as f:
            index_data = pickle.load(f)

        self.vector_ids = index_data['vector_ids']
        self.metric = index_data['metric']
        self.use_normalized = index_data.get('use_normalized', False)

        # Reinitialize distance function
        self.distance_fn = get_distance_function(self.metric, batch=True)
        self._is_similarity = is_similarity_metric(self.metric)

        logger.info(f"Loaded flat index from {load_path}")

    def rebuild(self) -> None:
        """
        Rebuild the index from the vector store.

        For flat index, this just means refreshing the vector IDs list.
        """
        self.vector_ids = list(range(self.vector_store.count))
        logger.info(f"Rebuilt flat index with {len(self.vector_ids)} vectors")

    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the index.

        Returns:
            Dictionary containing index statistics
        """
        return {
            'type': 'flat',
            'num_vectors': len(self.vector_ids),
            'metric': self.metric,
            'use_normalized': self.use_normalized,
            'dimension': self.vector_store.dimension,
            'search_complexity': 'O(n)',
            'insert_complexity': 'O(1)',
            'recall': 1.0,  # Flat index has perfect recall
        }

    def __len__(self) -> int:
        """Return the number of vectors in the index."""
        return len(self.vector_ids)

    def __repr__(self) -> str:
        """String representation of the index."""
        return (
            f"FlatIndex(num_vectors={len(self.vector_ids)}, "
            f"metric={self.metric}, dimension={self.vector_store.dimension})"
        )
