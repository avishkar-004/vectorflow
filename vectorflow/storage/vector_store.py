"""
Vector storage with memory-mapped files for efficient I/O.

This module provides the core storage layer for high-dimensional vectors,
supporting both in-memory and disk-backed operations.
"""

import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple
import os
from vectorflow.utils.logger import get_logger

logger = get_logger(__name__)


class VectorStore:
    """
    Efficient storage for high-dimensional vectors using NumPy.

    Features:
    - Memory-mapped files for large datasets
    - Dynamic resizing with pre-allocation
    - Support for normalized vectors (cosine similarity optimization)
    - Efficient batch operations

    Attributes:
        dimension: Dimensionality of vectors
        filepath: Path to the vector storage file
        count: Number of vectors stored
        capacity: Current storage capacity
        vectors: NumPy array of vectors
    """

    def __init__(
        self,
        dimension: int,
        filepath: Optional[str] = None,
        enable_mmap: bool = True,
        initial_capacity: int = 1000,
        growth_factor: float = 1.5,
        dtype: np.dtype = np.float32,
    ):
        """
        Initialize vector store.

        Args:
            dimension: Dimensionality of vectors (must be > 0)
            filepath: Path to store vectors on disk (None for in-memory only)
            enable_mmap: Use memory mapping for disk-backed storage
            initial_capacity: Initial number of vectors to allocate space for
            growth_factor: Factor to grow capacity when full (e.g., 1.5 = 50% growth)
            dtype: Data type for vectors (default: float32 for memory efficiency)

        Raises:
            ValueError: If dimension <= 0
        """
        if dimension <= 0:
            raise ValueError(f"Dimension must be positive, got {dimension}")

        self.dimension = dimension
        self.filepath = Path(filepath) if filepath else None
        self.enable_mmap = enable_mmap and self.filepath is not None
        self.growth_factor = growth_factor
        self.dtype = dtype

        self.count = 0
        self.capacity = initial_capacity
        self.vectors: Optional[np.ndarray] = None
        self.vectors_normalized: Optional[np.ndarray] = None
        self._mmap = None

        # Initialize storage
        if self.filepath and self.filepath.exists():
            logger.info(f"Loading existing vectors from {self.filepath}")
            self.load()
        else:
            logger.info(f"Initializing new vector store (dim={dimension})")
            self._allocate_storage(initial_capacity)

    def _allocate_storage(self, capacity: int) -> None:
        """
        Allocate storage for vectors.

        Args:
            capacity: Number of vectors to allocate space for
        """
        self.capacity = capacity
        shape = (capacity, self.dimension)

        if self.enable_mmap and self.filepath:
            # Create memory-mapped array
            self.filepath.parent.mkdir(parents=True, exist_ok=True)
            self.vectors = np.memmap(
                self.filepath,
                dtype=self.dtype,
                mode='w+',
                shape=shape
            )
            logger.debug(f"Allocated memory-mapped storage: {shape}")
        else:
            # In-memory array
            self.vectors = np.zeros(shape, dtype=self.dtype)
            logger.debug(f"Allocated in-memory storage: {shape}")

    def _resize(self, new_capacity: int) -> None:
        """
        Resize storage to accommodate more vectors.

        Args:
            new_capacity: New capacity (must be >= current count)
        """
        if new_capacity < self.count:
            raise ValueError(
                f"New capacity ({new_capacity}) must be >= current count ({self.count})"
            )

        logger.info(f"Resizing storage from {self.capacity} to {new_capacity}")

        old_vectors = self.vectors[:self.count].copy()
        old_filepath = self.filepath

        # Create new storage
        if self.enable_mmap and self.filepath:
            # Rename old file
            temp_filepath = self.filepath.with_suffix('.tmp')
            if self.filepath.exists():
                os.rename(self.filepath, temp_filepath)

            # Create new file
            self._allocate_storage(new_capacity)

            # Copy old data
            self.vectors[:self.count] = old_vectors

            # Remove temp file
            if temp_filepath.exists():
                os.remove(temp_filepath)
        else:
            self._allocate_storage(new_capacity)
            self.vectors[:self.count] = old_vectors

        # Invalidate normalized vectors cache
        self.vectors_normalized = None

    def add_vectors(self, vectors: np.ndarray) -> List[int]:
        """
        Add multiple vectors to the store.

        Args:
            vectors: 2D array of vectors (shape: [n_vectors, dimension])

        Returns:
            List of assigned vector IDs

        Raises:
            ValueError: If vector dimensions don't match
        """
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Vector dimension mismatch: expected {self.dimension}, got {vectors.shape[1]}"
            )

        n_vectors = len(vectors)

        # Resize if needed
        if self.count + n_vectors > self.capacity:
            new_capacity = max(
                int(self.capacity * self.growth_factor),
                self.count + n_vectors
            )
            self._resize(new_capacity)

        # Add vectors
        start_id = self.count
        end_id = self.count + n_vectors
        self.vectors[start_id:end_id] = vectors.astype(self.dtype)
        self.count = end_id

        # Invalidate normalized vectors cache
        self.vectors_normalized = None

        logger.debug(f"Added {n_vectors} vectors (IDs {start_id} to {end_id-1})")

        return list(range(start_id, end_id))

    def add_vector(self, vector: np.ndarray) -> int:
        """
        Add a single vector to the store.

        Args:
            vector: 1D array representing the vector

        Returns:
            Assigned vector ID
        """
        return self.add_vectors(vector.reshape(1, -1))[0]

    def get_vector(self, vector_id: int) -> np.ndarray:
        """
        Retrieve a vector by its ID.

        Args:
            vector_id: ID of the vector

        Returns:
            Vector as numpy array

        Raises:
            IndexError: If vector_id is out of range
        """
        if vector_id < 0 or vector_id >= self.count:
            raise IndexError(f"Vector ID {vector_id} out of range [0, {self.count})")

        return self.vectors[vector_id].copy()

    def get_vectors(self, vector_ids: List[int]) -> np.ndarray:
        """
        Retrieve multiple vectors by their IDs.

        Args:
            vector_ids: List of vector IDs

        Returns:
            2D array of vectors
        """
        return self.vectors[vector_ids].copy()

    def get_all_vectors(self) -> np.ndarray:
        """
        Get all stored vectors.

        Returns:
            2D array of all vectors
        """
        return self.vectors[:self.count].copy()

    def get_normalized_vectors(self, force_recompute: bool = False) -> np.ndarray:
        """
        Get normalized (unit length) versions of all vectors.

        Normalized vectors are cached for performance. This is useful for
        cosine similarity, which equals dot product for normalized vectors.

        Args:
            force_recompute: Force recomputation even if cached

        Returns:
            2D array of normalized vectors
        """
        if self.vectors_normalized is None or force_recompute:
            logger.debug("Computing normalized vectors")
            vectors = self.vectors[:self.count]
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            # Avoid division by zero
            norms = np.where(norms == 0, 1, norms)
            self.vectors_normalized = vectors / norms

        return self.vectors_normalized

    def update_vector(self, vector_id: int, vector: np.ndarray) -> None:
        """
        Update an existing vector.

        Args:
            vector_id: ID of the vector to update
            vector: New vector data

        Raises:
            IndexError: If vector_id is out of range
            ValueError: If vector dimension doesn't match
        """
        if vector_id < 0 or vector_id >= self.count:
            raise IndexError(f"Vector ID {vector_id} out of range [0, {self.count})")

        if len(vector) != self.dimension:
            raise ValueError(
                f"Vector dimension mismatch: expected {self.dimension}, got {len(vector)}"
            )

        self.vectors[vector_id] = vector.astype(self.dtype)

        # Invalidate normalized vectors cache
        self.vectors_normalized = None

        logger.debug(f"Updated vector {vector_id}")

    def delete_vector(self, vector_id: int) -> None:
        """
        Mark a vector as deleted (sets to zero).

        Note: This doesn't actually remove the vector to maintain ID consistency.
        Use compact() to reclaim space.

        Args:
            vector_id: ID of the vector to delete

        Raises:
            IndexError: If vector_id is out of range
        """
        if vector_id < 0 or vector_id >= self.count:
            raise IndexError(f"Vector ID {vector_id} out of range [0, {self.count})")

        self.vectors[vector_id] = 0
        logger.debug(f"Deleted vector {vector_id}")

    def save(self, filepath: Optional[str] = None) -> None:
        """
        Save vectors to disk.

        Args:
            filepath: Path to save to (uses self.filepath if None)
        """
        save_path = Path(filepath) if filepath else self.filepath

        if save_path is None:
            raise ValueError("No filepath specified for saving")

        save_path.parent.mkdir(parents=True, exist_ok=True)

        if self.enable_mmap and save_path == self.filepath:
            # Already persisted via mmap
            if hasattr(self.vectors, 'flush'):
                self.vectors.flush()
            logger.info(f"Flushed memory-mapped vectors to {save_path}")
        else:
            # Save to new file
            np.save(save_path, self.vectors[:self.count])
            logger.info(f"Saved {self.count} vectors to {save_path}")

    def load(self, filepath: Optional[str] = None) -> None:
        """
        Load vectors from disk.

        Args:
            filepath: Path to load from (uses self.filepath if None)
        """
        load_path = Path(filepath) if filepath else self.filepath

        if load_path is None:
            raise ValueError("No filepath specified for loading")

        if not load_path.exists():
            raise FileNotFoundError(f"Vector file not found: {load_path}")

        if self.enable_mmap:
            # Memory-mapped loading
            loaded = np.load(load_path, mmap_mode='r+')
        else:
            # Load into memory
            loaded = np.load(load_path)

        if loaded.ndim != 2:
            raise ValueError(f"Expected 2D array, got {loaded.ndim}D")

        if loaded.shape[1] != self.dimension:
            raise ValueError(
                f"Dimension mismatch: expected {self.dimension}, got {loaded.shape[1]}"
            )

        self.vectors = loaded
        self.count = len(loaded)
        self.capacity = len(loaded)
        self.filepath = load_path

        logger.info(f"Loaded {self.count} vectors from {load_path}")

    def compact(self) -> Tuple[int, List[int]]:
        """
        Remove deleted vectors and compact storage.

        Returns:
            Tuple of (num_removed, new_id_mapping)
        """
        # Find non-zero vectors
        norms = np.linalg.norm(self.vectors[:self.count], axis=1)
        valid_mask = norms > 0
        valid_vectors = self.vectors[:self.count][valid_mask]

        num_removed = self.count - len(valid_vectors)

        if num_removed > 0:
            # Create new storage
            old_count = self.count
            self.count = len(valid_vectors)
            self.capacity = self.count
            self.vectors = valid_vectors

            # Create ID mapping
            old_to_new = {}
            new_id = 0
            for old_id in range(old_count):
                if valid_mask[old_id]:
                    old_to_new[old_id] = new_id
                    new_id += 1

            logger.info(f"Compacted storage: removed {num_removed} vectors")
            return num_removed, old_to_new
        else:
            logger.info("No vectors to compact")
            return 0, {}

    def get_stats(self) -> dict:
        """
        Get statistics about the vector store.

        Returns:
            Dictionary with statistics
        """
        return {
            "count": self.count,
            "capacity": self.capacity,
            "dimension": self.dimension,
            "dtype": str(self.dtype),
            "size_mb": (self.count * self.dimension * np.dtype(self.dtype).itemsize) / (1024 ** 2),
            "utilization": self.count / self.capacity if self.capacity > 0 else 0,
            "mmap_enabled": self.enable_mmap,
            "filepath": str(self.filepath) if self.filepath else None,
        }

    def __len__(self) -> int:
        """Return the number of vectors stored."""
        return self.count

    def __repr__(self) -> str:
        """String representation of the vector store."""
        return (
            f"VectorStore(dimension={self.dimension}, "
            f"count={self.count}, capacity={self.capacity}, "
            f"mmap={self.enable_mmap})"
        )
