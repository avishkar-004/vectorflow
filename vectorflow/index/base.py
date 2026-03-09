"""Base interface for vector indexes."""

from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Dict, Any
import numpy as np


class BaseIndex(ABC):
    """
    Abstract base class for vector indexes.

    All index implementations must inherit from this class and implement
    the required methods.
    """

    @abstractmethod
    def insert(self, vector_id: int, vector: Optional[np.ndarray] = None) -> None:
        """
        Insert a vector into the index.

        Args:
            vector_id: Internal ID of the vector
            vector: Vector data (if None, fetched from vector store)
        """
        pass

    @abstractmethod
    def search(
        self,
        query_vector: np.ndarray,
        top_k: int,
        **kwargs
    ) -> List[Tuple[int, float]]:
        """
        Search for the top-k most similar vectors.

        Args:
            query_vector: Query vector
            top_k: Number of results to return
            **kwargs: Additional search parameters

        Returns:
            List of (vector_id, score) tuples, sorted by score
        """
        pass

    @abstractmethod
    def delete(self, vector_id: int) -> bool:
        """
        Delete a vector from the index.

        Args:
            vector_id: Internal ID of the vector

        Returns:
            True if deleted, False if not found
        """
        pass

    @abstractmethod
    def save(self, filepath: str) -> None:
        """
        Save the index to disk.

        Args:
            filepath: Path to save the index
        """
        pass

    @abstractmethod
    def load(self, filepath: str) -> None:
        """
        Load the index from disk.

        Args:
            filepath: Path to load the index from
        """
        pass

    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the index.

        Returns:
            Dictionary containing index statistics
        """
        pass

    def batch_insert(self, vector_ids: List[int]) -> None:
        """
        Insert multiple vectors at once.

        Default implementation calls insert() for each vector.
        Subclasses can override for better performance.

        Args:
            vector_ids: List of vector IDs to insert
        """
        for vector_id in vector_ids:
            self.insert(vector_id)

    def rebuild(self) -> None:
        """
        Rebuild the entire index from scratch.

        Useful after many deletions or for optimization.
        Default implementation does nothing.
        """
        pass
