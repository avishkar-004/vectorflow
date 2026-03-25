"""
================================================================================
FILE: collection_manager.py
PURPOSE: Collection Management - Business Logic Layer
================================================================================

This module manages vector collections - the core abstraction of the vector
database. A collection is like a "table" in SQL, containing vectors with the
same dimension and settings.

DESIGN PATTERN: FACADE
-----------------------
The CollectionManager acts as a facade that coordinates multiple components:
- VectorStore: Stores the actual vector data
- MetadataStore: Stores vector metadata
- Index: Provides fast search (FlatIndex or HNSWIndex)

WHY SEPARATE MANAGER?
----------------------
Separation of concerns:
- API routes handle HTTP (requests/responses)
- Manager handles business logic (creating indexes, coordinating storage)
- Storage handles data persistence

This makes testing easier and keeps code organized.

COLLECTION LIFECYCLE:
---------------------
1. Create: Initialize storage + index + metadata
2. Insert: Add vectors to all three components
3. Search: Query index, enrich with metadata
4. Delete: Remove from all components
5. Drop: Clean up all resources

================================================================================
"""

from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import time

from vectorflow.storage.vector_store import VectorStore
from vectorflow.storage.metadata_store import MetadataStore
from vectorflow.index.flat import FlatIndex
from vectorflow.index.hnsw import HNSWIndex
from vectorflow.utils.logger import get_logger
from vectorflow.utils.config import get_config

logger = get_logger(__name__)
config = get_config()


class VectorCollection:
    """
    A vector collection with coordinated storage, metadata, and indexing.

    ARCHITECTURE:
    -------------
    ┌─────────────────────────┐
    │   VectorCollection      │
    ├─────────────────────────┤
    │ - name                  │
    │ - dimension             │
    │ - metric                │
    ├─────────────────────────┤
    │ ┌─────────────────────┐ │
    │ │   VectorStore       │ │  ← Actual vector data
    │ └─────────────────────┘ │
    │ ┌─────────────────────┐ │
    │ │  MetadataStore      │ │  ← Metadata & user IDs
    │ └─────────────────────┘ │
    │ ┌─────────────────────┐ │
    │ │  Index (HNSW/Flat)  │ │  ← Fast search
    │ └─────────────────────┘ │
    └─────────────────────────┘

    THREAD SAFETY:
    --------------
    This class is NOT thread-safe. In production, add proper locking
    or use async-safe alternatives.

    Attributes:
        name: Collection name
        dimension: Vector dimension
        metric: Distance metric
        index_type: Type of index (flat or hnsw)
        vector_store: Vector storage backend
        metadata_store: Metadata storage backend
        index: Search index
        created_at: Creation timestamp
    """

    def __init__(
        self,
        name: str,
        dimension: int,
        metric: str = "cosine",
        index_type: str = "hnsw",
        index_params: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize a new vector collection.

        INITIALIZATION STEPS:
        ---------------------
        1. Create data directory structure
        2. Initialize vector storage (memory-mapped)
        3. Initialize metadata storage (SQLite)
        4. Create search index (HNSW or Flat)

        DIRECTORY STRUCTURE:
        --------------------
        data/collections/{name}/
        ├── vectors.npy          # Vector data
        ├── metadata.db          # SQLite metadata
        └── index.pkl            # Serialized index

        Args:
            name: Collection name (alphanumeric + underscore)
            dimension: Vector dimension (all vectors must match)
            metric: Distance metric ('cosine', 'euclidean', 'dot')
            index_type: Index algorithm ('flat' or 'hnsw')
            index_params: Index-specific parameters
        """
        self.name = name
        self.dimension = dimension
        self.metric = metric
        self.index_type = index_type
        self.created_at = time.time()

        # Create collection directory
        self.collection_dir = config.data_dir / "collections" / name
        self.collection_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Creating collection '{name}' (dim={dimension}, metric={metric})")

        # Initialize vector storage
        vector_path = self.collection_dir / "vectors.npy"
        self.vector_store = VectorStore(
            dimension=dimension,
            filepath=str(vector_path),
            enable_mmap=config.enable_mmap
        )

        # Initialize metadata storage
        metadata_path = self.collection_dir / "metadata.db"
        self.metadata_store = MetadataStore(str(metadata_path))

        # Initialize index
        index_params = index_params or {}

        if index_type == "flat":
            # Flat index - brute force, 100% recall
            self.index = FlatIndex(self.vector_store, metric=metric)
            logger.info(f"Created Flat index for collection '{name}'")

        elif index_type == "hnsw":
            # HNSW index - fast approximate search
            M = index_params.get("M", config.hnsw_m)
            ef_construction = index_params.get("ef_construction", config.hnsw_ef_construction)

            self.index = HNSWIndex(
                self.vector_store,
                M=M,
                ef_construction=ef_construction,
                metric=metric
            )
            logger.info(
                f"Created HNSW index for collection '{name}' "
                f"(M={M}, ef_construction={ef_construction})"
            )
        else:
            raise ValueError(f"Unknown index type: {index_type}")

    def insert_vectors(
        self,
        vectors: List[Tuple[str, List[float], Optional[Dict[str, Any]]]]
    ) -> Dict[str, Any]:
        """
        Insert multiple vectors into the collection.

        OPERATION FLOW:
        ---------------
        1. Validate all vectors have correct dimension
        2. Add vectors to VectorStore (get internal IDs)
        3. Add metadata to MetadataStore (link user ID to internal ID)
        4. Add vectors to Index (for fast search)
        5. Return insertion summary

        ATOMICITY:
        ----------
        This is NOT atomic. If it fails halfway, collection may be inconsistent.
        In production, use transactions or write-ahead logging (Phase 4).

        Args:
            vectors: List of (user_id, vector, metadata) tuples

        Returns:
            Dict with insertion statistics

        Raises:
            ValueError: If vector dimensions don't match collection
        """
        if not vectors:
            return {"inserted": 0, "ids": []}

        # Validate dimension early to provide clear error message
        for user_id, vector, metadata in vectors:
            if not vector:
                raise ValueError(
                    f"Empty vector provided for '{user_id}'. "
                    f"Expected dimension {self.dimension}."
                )

        logger.info(f"Inserting {len(vectors)} vectors into collection '{self.name}'")

        # Step 1: Validate dimensions
        for user_id, vector, metadata in vectors:
            if len(vector) != self.dimension:
                raise ValueError(
                    f"Vector dimension mismatch: expected {self.dimension}, "
                    f"got {len(vector)} for vector '{user_id}'"
                )

        # Step 2: Insert into vector store
        import numpy as np
        vector_data = np.array([vec for _, vec, _ in vectors], dtype=np.float32)
        internal_ids = self.vector_store.add_vectors(vector_data)

        # Step 3: Insert metadata
        metadata_entries = [
            (internal_id, user_id, metadata or {})
            for internal_id, (user_id, _, metadata) in zip(internal_ids, vectors)
        ]
        self.metadata_store.batch_insert_metadata(metadata_entries)

        # Step 4: Add to index
        self.index.batch_insert(internal_ids)

        logger.info(f"Successfully inserted {len(vectors)} vectors")

        return {
            "inserted": len(vectors),
            "ids": [user_id for user_id, _, _ in vectors],
            "internal_ids": internal_ids
        }

    def search(
        self,
        query_vector: List[float],
        top_k: int = 10,
        filter_dict: Optional[Dict[str, Any]] = None,
        ef: Optional[int] = None,
        include_vectors: bool = False,
        include_metadata: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Search for similar vectors.

        SEARCH FLOW:
        ------------
        1. Validate query dimension
        2. Apply metadata filter (if provided)
        3. Search index for top-k candidates
        4. Enrich results with metadata and/or vectors
        5. Return ranked results

        FILTERING:
        ----------
        Two-stage filtering:
        1. Pre-filter: Find vectors matching metadata criteria
        2. Search: Only search within filtered vectors

        This is more efficient than post-filtering.

        Args:
            query_vector: Query vector
            top_k: Number of results
            filter_dict: Metadata filter conditions
            ef: HNSW search parameter (overrides default)
            include_vectors: Include vector data in results
            include_metadata: Include metadata in results

        Returns:
            List of search results with scores

        Raises:
            ValueError: If query dimension doesn't match
        """
        import numpy as np

        # Step 1: Validate dimension
        if len(query_vector) != self.dimension:
            raise ValueError(
                f"Query dimension mismatch: expected {self.dimension}, "
                f"got {len(query_vector)}"
            )

        # Step 2: Apply metadata filter
        filter_ids = None
        if filter_dict:
            filter_ids = self.metadata_store.filter_by_metadata(filter_dict)
            logger.debug(f"Metadata filter matched {len(filter_ids)} vectors")

        # Step 3: Search index
        query_array = np.array(query_vector, dtype=np.float32)

        search_kwargs = {}
        if ef is not None and self.index_type == "hnsw":
            search_kwargs["ef"] = ef
        if filter_ids is not None:
            search_kwargs["filter_ids"] = filter_ids

        results = self.index.search(query_array, top_k=top_k, **search_kwargs)

        # Step 4: Enrich results
        enriched_results = []
        for rank, (internal_id, score) in enumerate(results):
            result = {
                "rank": rank,
                "score": float(score),
                "internal_id": internal_id
            }

            # Add metadata
            if include_metadata:
                metadata = self.metadata_store.get_metadata(internal_id)
                if metadata:
                    result["id"] = metadata["user_id"]
                    result["metadata"] = metadata["metadata"]

            # Add vector data
            if include_vectors:
                vector = self.vector_store.get_vector(internal_id)
                result["vector"] = vector.tolist()

            enriched_results.append(result)

        return enriched_results

    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        vector_stats = self.vector_store.get_stats()
        index_stats = self.index.get_stats()
        metadata_stats = self.metadata_store.get_stats()

        return {
            "name": self.name,
            "dimension": self.dimension,
            "metric": self.metric,
            "index_type": self.index_type,
            "vector_count": vector_stats["count"],
            "index_size_mb": vector_stats["size_mb"],
            "metadata_count": metadata_stats["count"],
            "index_details": index_stats,
            "created_at": self.created_at
        }

    def save(self) -> None:
        """Save collection to disk."""
        logger.info(f"Saving collection '{self.name}'")

        # Save vector store
        self.vector_store.save()

        # Save index
        index_path = self.collection_dir / "index.pkl"
        self.index.save(str(index_path))

        # Metadata store saves automatically (SQLite)

        logger.info(f"Collection '{self.name}' saved successfully")


class CollectionManager:
    """
    Manages all vector collections.

    SINGLETON PATTERN:
    ------------------
    There should be only one CollectionManager instance per application.
    It maintains the global registry of all collections.

    Attributes:
        collections: Dict mapping collection_name -> VectorCollection
    """

    def __init__(self):
        """Initialize collection manager."""
        self.collections: Dict[str, VectorCollection] = {}
        logger.info("CollectionManager initialized")

    def create_collection(
        self,
        name: str,
        dimension: int,
        metric: str = "cosine",
        index_type: str = "hnsw",
        index_params: Optional[Dict[str, Any]] = None
    ) -> VectorCollection:
        """Create a new collection."""
        if name in self.collections:
            raise ValueError(f"Collection '{name}' already exists")

        collection = VectorCollection(
            name=name,
            dimension=dimension,
            metric=metric,
            index_type=index_type,
            index_params=index_params
        )

        self.collections[name] = collection
        logger.info(f"Created collection '{name}'")

        return collection

    def get_collection(self, name: str) -> VectorCollection:
        """Get a collection by name."""
        if name not in self.collections:
            raise ValueError(f"Collection '{name}' not found")
        return self.collections[name]

    def list_collections(self) -> List[Dict[str, Any]]:
        """List all collections with stats."""
        return [
            collection.get_stats()
            for collection in self.collections.values()
        ]

    def delete_collection(self, name: str) -> None:
        """Delete a collection."""
        if name not in self.collections:
            raise ValueError(f"Collection '{name}' not found")

        del self.collections[name]
        logger.info(f"Deleted collection '{name}'")

        # TODO: Delete files from disk
