"""
================================================================================
FILE: search.py
PURPOSE: Similarity Search API Endpoint
================================================================================

This module provides the core search functionality - finding vectors similar
to a query vector. This is THE primary operation of a vector database.

WHAT IS SIMILARITY SEARCH?
---------------------------
Given a query vector, find the K most similar vectors in the collection.

Real-world examples:
1. Text Search:
   Query: "machine learning tutorials"
   → Convert to embedding: [0.1, 0.3, ...]
   → Find similar: ["intro to ML", "deep learning guide", ...]

2. Image Search:
   Query: photo of a cat
   → Convert to embedding: [0.2, -0.1, ...]
   → Find similar: [cat photos, kitten images, ...]

3. Recommendation:
   Query: User's favorite song
   → Convert to embedding: [0.5, 0.2, ...]
   → Find similar: [songs user might like]

HOW IT WORKS:
-------------
1. Convert query to vector (using same model as data)
2. Compute similarity between query and all vectors
3. Return top-K most similar vectors
4. Enrich results with metadata

SIMILARITY METRICS:
-------------------
1. COSINE SIMILARITY (most common)
   - Measures angle between vectors
   - Range: [-1, 1] where 1 = identical direction
   - Best for: Text embeddings, normalized vectors
   - Formula: dot(a, b) / (||a|| * ||b||)

2. EUCLIDEAN DISTANCE
   - Measures straight-line distance
   - Range: [0, ∞] where 0 = identical
   - Best for: Image embeddings, absolute positions
   - Formula: sqrt(sum((a - b)²))

3. DOT PRODUCT
   - Measures alignment and magnitude
   - Range: [-∞, ∞]
   - Best for: Normalized vectors, when magnitude matters
   - Formula: sum(a * b)

SEARCH ALGORITHMS:
------------------
1. FLAT INDEX (Brute Force)
   - Compares query to ALL vectors
   - Complexity: O(n)
   - Recall: 100% (exact search)
   - Speed: ~1ms for 1K vectors, ~1s for 1M vectors
   - Use when: Small datasets (<10K vectors)

2. HNSW INDEX (Graph-based)
   - Navigates graph to find approximate neighbors
   - Complexity: O(log n)
   - Recall: 95-99% (approximate search)
   - Speed: ~1ms for 1K vectors, ~10ms for 1M vectors
   - Use when: Large datasets (>10K vectors)

METADATA FILTERING:
-------------------
Combine vector similarity with structured filters:

Example:
"Find articles similar to this one, but only from 2023 and tagged 'AI'"

Process:
1. Filter by metadata: year=2023 AND tags contains 'AI'
2. Search only within filtered vectors
3. Return top-K results

This is called "hybrid search" - combining semantic and structured search.

SEARCH PARAMETERS:
------------------
1. top_k: Number of results to return
   - Typical: 10-100
   - Trade-off: More results = slower search

2. ef (HNSW only): Search quality parameter
   - Higher = better recall, slower search
   - Lower = faster search, lower recall
   - Typical: 50-200
   - Recommendation: ef >= top_k

3. filter: Metadata conditions
   - Pre-filters vectors before search
   - Significantly faster than post-filtering
   - Example: {"category": "tech", "year": 2023}

4. include_vectors: Include raw vectors in response
   - Usually false (save bandwidth)
   - Set true when you need raw vector data

5. include_metadata: Include metadata in response
   - Usually true (needed for display)
   - Set false if you only need IDs

RESPONSE FORMAT:
----------------
```json
{
  "results": [
    {
      "rank": 0,
      "score": 0.95,
      "id": "doc_123",
      "metadata": {"title": "ML Tutorial", "year": 2023},
      "vector": [0.1, 0.2, ...]  // Optional
    },
    ...
  ],
  "count": 10,
  "search_time_ms": 12.5
}
```

USAGE EXAMPLE:
--------------
```python
import requests
import numpy as np

# 1. Simple search
response = requests.post(
    "http://localhost:8000/api/collections/documents/search",
    json={
        "query_vector": [0.1, 0.2, ..., 0.5],  # 1536 dimensions
        "top_k": 10
    }
)

# 2. Search with metadata filter
response = requests.post(
    "http://localhost:8000/api/collections/documents/search",
    json={
        "query_vector": [0.1, 0.2, ..., 0.5],
        "top_k": 10,
        "filter": {
            "category": "tech",
            "year": 2023
        }
    }
)

# 3. High-precision search (HNSW)
response = requests.post(
    "http://localhost:8000/api/collections/documents/search",
    json={
        "query_vector": [0.1, 0.2, ..., 0.5],
        "top_k": 100,
        "ef": 200,  # Higher ef = better recall
        "include_metadata": True
    }
)

results = response.json()
for result in results["results"]:
    print(f"{result['rank']}: {result['id']} (score: {result['score']:.3f})")
```

PERFORMANCE OPTIMIZATION:
-------------------------
1. Use HNSW for large collections (>10K vectors)
2. Set ef = 1.5 * top_k for good recall
3. Use metadata filtering to reduce search space
4. Don't include vectors unless needed (saves bandwidth)
5. Cache common queries (Phase 4)

SCORING INTERPRETATION:
-----------------------
Cosine Similarity:
- 1.0: Identical vectors
- 0.9-1.0: Very similar (near duplicates)
- 0.7-0.9: Similar (related content)
- 0.5-0.7: Somewhat similar (same topic)
- <0.5: Not very similar

Euclidean Distance:
- 0: Identical vectors
- <1.0: Very similar
- 1.0-5.0: Similar
- >5.0: Not very similar
(Exact ranges depend on vector normalization)

COMMON ISSUES:
--------------
1. Low recall:
   - Increase ef parameter
   - Use flat index for exact search
   - Check if vectors are normalized

2. Slow search:
   - Reduce top_k
   - Reduce ef
   - Use metadata pre-filtering
   - Switch to HNSW index

3. Irrelevant results:
   - Check query vector is from same model
   - Verify metric matches data (cosine for normalized)
   - Add metadata filtering
   - Check if data is high quality

================================================================================
"""

from fastapi import APIRouter, HTTPException, status, Depends
from typing import Optional
import time

from vectorflow.api.models import SearchRequest, SearchResponse, SearchResult
from vectorflow.api.collection_manager import CollectionManager
from vectorflow.api.routers.collections import get_collection_manager
from vectorflow.utils.logger import get_logger

logger = get_logger(__name__)

# Create router
router = APIRouter()


@router.post(
    "/collections/{collection_name}/search",
    response_model=SearchResponse,
    summary="Search for similar vectors",
    description="Find vectors similar to the query vector using similarity search"
)
async def search_vectors(
    collection_name: str,
    request: SearchRequest,
    manager: CollectionManager = Depends(get_collection_manager)
):
    """
    Search for vectors similar to the query vector.

    SEARCH FLOW:
    ------------
    1. Validate collection exists
    2. Validate query vector dimension
    3. Apply metadata filter (if provided)
    4. Execute similarity search
    5. Enrich results with metadata/vectors
    6. Return ranked results

    ALGORITHM SELECTION:
    --------------------
    The search algorithm is determined by the collection's index type:
    - Flat index: Brute-force comparison (O(n), 100% recall)
    - HNSW index: Graph navigation (O(log n), ~95% recall)

    You specified the index type when creating the collection, so the
    appropriate algorithm is used automatically.

    RANKING:
    --------
    Results are ranked by similarity score:
    - Cosine/Dot: Higher score = more similar (descending order)
    - Euclidean: Lower score = more similar (ascending order)

    We always return results in "most similar first" order.

    METADATA FILTERING:
    -------------------
    Two-stage filtering approach:
    1. Pre-filter: Find vectors matching metadata conditions
    2. Search: Only search within filtered set

    This is MUCH faster than:
    1. Search all vectors
    2. Post-filter results

    Example performance:
    - Collection: 1M vectors
    - Filter matches: 10K vectors
    - Pre-filter search: ~10ms (search 10K)
    - Post-filter search: ~100ms (search 1M, filter after)

    That's 10x speedup!

    HNSW PARAMETER: ef
    ------------------
    The 'ef' parameter controls HNSW search quality:
    - Higher ef: Better recall, slower search
    - Lower ef: Faster search, lower recall

    Guidelines:
    - Minimum: ef >= top_k (otherwise you won't get K results)
    - Good: ef = 1.5 * top_k (balanced)
    - Best: ef = 2-3 * top_k (high recall)
    - Maximum: ef = collection_size (exact search, slow)

    Example:
    - top_k=10, ef=50: Fast, good recall (~95%)
    - top_k=10, ef=200: Slower, excellent recall (~99%)

    RESULT ENRICHMENT:
    ------------------
    Basic search returns: (internal_id, score)
    We enrich with:
    - rank: Position in results (0 = best match)
    - id: User-provided vector ID
    - metadata: Associated metadata (title, tags, etc.)
    - vector: Raw vector data (optional, high bandwidth)

    EXAMPLE REQUEST:
    ----------------
    ```json
    {
        "query_vector": [0.1, 0.2, 0.3, ...],  // Must match collection dimension
        "top_k": 10,
        "filter": {"category": "tech", "year": 2023},
        "ef": 50,  // HNSW only
        "include_vectors": false,
        "include_metadata": true
    }
    ```

    Args:
        collection_name: Name of collection to search
        request: SearchRequest with query and parameters
        manager: Collection manager (injected)

    Returns:
        SearchResponse with ranked results and timing

    Raises:
        HTTPException 404: Collection not found
        HTTPException 400: Invalid query (wrong dimension, etc.)
    """
    # Record start time for performance monitoring
    start_time = time.time()

    try:
        logger.info(
            f"Searching collection '{collection_name}' "
            f"(top_k={request.top_k}, filter={request.filter is not None})"
        )

        # Step 1: Get collection
        collection = manager.get_collection(collection_name)

        # Step 2: Validate query dimension
        if len(request.query_vector) != collection.dimension:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Query vector dimension mismatch: expected {collection.dimension}, "
                    f"got {len(request.query_vector)}"
                )
            )

        # Step 3: Execute search
        # The collection handles all the complexity:
        # - Metadata filtering
        # - Index selection (flat vs HNSW)
        # - Result enrichment
        search_results = collection.search(
            query_vector=request.query_vector,
            top_k=request.top_k,
            filter_dict=request.filter,
            ef=request.ef,
            include_vectors=request.include_vectors,
            include_metadata=request.include_metadata
        )

        # Step 4: Convert to API response format
        results = [
            SearchResult(
                rank=result["rank"],
                score=result["score"],
                id=result.get("id"),
                internal_id=result["internal_id"],
                metadata=result.get("metadata"),
                vector=result.get("vector")
            )
            for result in search_results
        ]

        # Step 5: Calculate search time
        search_time_ms = (time.time() - start_time) * 1000

        logger.info(
            f"Search completed: {len(results)} results in {search_time_ms:.2f}ms"
        )

        # Step 6: Return response
        return SearchResponse(
            results=results,
            count=len(results),
            search_time_ms=search_time_ms
        )

    except ValueError as e:
        # Collection not found or other validation error
        logger.error(f"Search failed: {e}")

        if "not found" in str(e).lower():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Collection '{collection_name}' not found"
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )

    except Exception as e:
        # Unexpected error
        logger.error(f"Unexpected error during search: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred during search. Please try again."
        )


@router.get(
    "/collections/{collection_name}/search/stats",
    summary="Get search statistics",
    description="Get statistics about the search index"
)
async def get_search_stats(
    collection_name: str,
    manager: CollectionManager = Depends(get_collection_manager)
):
    """
    Get search index statistics.

    WHAT STATISTICS?
    ----------------
    Depending on index type:

    FLAT INDEX:
    - vector_count: Number of vectors
    - dimension: Vector dimension
    - metric: Distance metric
    - avg_search_time_ms: Average search time

    HNSW INDEX:
    - vector_count: Number of vectors
    - dimension: Vector dimension
    - metric: Distance metric
    - num_layers: Number of hierarchy layers
    - avg_connections_per_node: Average edges per vertex
    - max_connections (M): Maximum edges per vertex
    - ef_construction: Build-time quality parameter
    - entry_point: Top-layer entry node
    - avg_search_time_ms: Average search time

    WHY USEFUL?
    -----------
    - Monitor index health
    - Debug performance issues
    - Optimize parameters
    - Plan capacity

    For example:
    - Low num_layers → Consider increasing M
    - High avg_search_time_ms → Reduce ef or top_k
    - Low avg_connections → Index might be sparse

    Args:
        collection_name: Name of collection
        manager: Collection manager (injected)

    Returns:
        Dictionary with index statistics

    Raises:
        HTTPException 404: Collection not found
    """
    try:
        logger.debug(f"Getting search stats for '{collection_name}'")

        # Get collection
        collection = manager.get_collection(collection_name)

        # Get index statistics
        stats = collection.index.get_stats()

        # Add collection-level info
        stats["collection_name"] = collection_name
        stats["index_type"] = collection.index_type
        stats["metric"] = collection.metric

        return stats

    except ValueError as e:
        # Collection not found
        logger.error(f"Failed to get search stats: {e}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Collection '{collection_name}' not found"
        )
