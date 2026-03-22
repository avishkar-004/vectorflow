"""
================================================================================
FILE: vectors.py
PURPOSE: Vector Operations API Endpoints
================================================================================

This module provides REST API endpoints for vector CRUD operations (Create,
Read, Update, Delete). Vectors are the fundamental data stored in collections.

WHAT IS A VECTOR?
-----------------
A vector is an array of numbers representing data in mathematical space:
- Text: "Hello world" → [0.1, 0.3, -0.5, ...] (via embeddings)
- Image: photo.jpg → [0.2, -0.1, 0.4, ...] (via CNN)
- Audio: song.mp3 → [0.3, 0.1, -0.2, ...] (via audio models)

ENDPOINTS:
----------
POST   /api/collections/{name}/vectors       - Insert vectors (batch)
GET    /api/collections/{name}/vectors/{id}  - Get vector by ID
DELETE /api/collections/{name}/vectors/{id}  - Delete vector
GET    /api/collections/{name}/vectors       - List all vectors (paginated)

VECTOR OPERATIONS:
------------------
1. INSERT: Add vectors to collection
   - Validates dimension matches collection
   - Generates internal IDs
   - Stores metadata
   - Updates search index
   - Returns confirmation with IDs

2. RETRIEVE: Get vector by user ID
   - Looks up internal ID from metadata
   - Fetches vector data from storage
   - Optionally includes metadata
   - Returns vector + metadata

3. DELETE: Remove vector from collection
   - Removes from vector store
   - Removes from metadata store
   - Removes from search index
   - Returns confirmation

4. LIST: Get all vectors (with pagination)
   - Fetches vectors in batches
   - Supports offset/limit pagination
   - Includes metadata
   - Returns array of vectors

BATCH INSERTION:
----------------
Why batch instead of single vector?
- Network efficiency: One request vs N requests
- Transaction safety: All-or-nothing insertion
- Index optimization: Build index once for N vectors
- Performance: 10-100x faster for large datasets

Example:
Single insert: 1000 vectors = 1000 HTTP requests = ~10 seconds
Batch insert:  1000 vectors = 1 HTTP request   = ~0.1 seconds

ERROR HANDLING:
---------------
- 400: Invalid vector (wrong dimension, malformed data)
- 404: Collection or vector not found
- 422: Validation error (missing fields, wrong types)
- 500: Internal error (storage failure, index corruption)

USAGE EXAMPLE:
--------------
```python
import requests

# 1. Insert vectors
response = requests.post(
    "http://localhost:8000/api/collections/documents/vectors",
    json={
        "vectors": [
            {
                "id": "doc1",
                "vector": [0.1, 0.2, ..., 0.5],  # 1536 dimensions
                "metadata": {"title": "Introduction", "page": 1}
            },
            {
                "id": "doc2",
                "vector": [0.3, 0.1, ..., 0.7],
                "metadata": {"title": "Methods", "page": 2}
            }
        ]
    }
)
print(response.json())  # {"inserted": 2, "ids": ["doc1", "doc2"]}

# 2. Get vector
response = requests.get(
    "http://localhost:8000/api/collections/documents/vectors/doc1"
)
print(response.json())  # {"id": "doc1", "vector": [...], "metadata": {...}}

# 3. Delete vector
response = requests.delete(
    "http://localhost:8000/api/collections/documents/vectors/doc1"
)
print(response.status_code)  # 204 No Content
```

PERFORMANCE CONSIDERATIONS:
---------------------------
- Batch Size: Recommended 100-1000 vectors per batch
- Too small: Network overhead dominates
- Too large: Memory issues, timeout risk
- Sweet spot: 500 vectors per batch

VECTOR DIMENSION:
-----------------
All vectors in a collection must have the same dimension:
- OpenAI text-embedding-3-small: 1536
- OpenAI text-embedding-3-large: 3072
- Sentence-BERT: 768
- ResNet-50 images: 2048

================================================================================
"""

from fastapi import APIRouter, HTTPException, status, Depends, Query
from typing import List, Optional

from vectorflow.api.models import (
    InsertVectorRequest,
    VectorResponse,
    InsertVectorResponse,
    ErrorResponse
)
from vectorflow.api.collection_manager import CollectionManager
from vectorflow.api.routers.collections import get_collection_manager
from vectorflow.utils.logger import get_logger

logger = get_logger(__name__)

# Create router
router = APIRouter()


@router.post(
    "/collections/{collection_name}/vectors",
    response_model=InsertVectorResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Insert vectors into collection",
    description="Insert one or more vectors into the specified collection"
)
async def insert_vectors(
    collection_name: str,
    request: InsertVectorRequest,
    manager: CollectionManager = Depends(get_collection_manager)
):
    """
    Insert vectors into a collection.

    OPERATION FLOW:
    ---------------
    1. Validate collection exists
    2. Validate all vectors have correct dimension
    3. Check for duplicate IDs
    4. Insert into storage (vector store + metadata store)
    5. Update search index
    6. Return insertion summary

    ATOMICITY:
    ----------
    This operation is NOT fully atomic. If it fails halfway:
    - Some vectors may be inserted
    - Index may be partially updated
    - In Phase 4, we'll add WAL for atomicity

    For now, on error:
    - Rollback is manual
    - Consider collection potentially inconsistent
    - Recommendation: Delete and recreate collection

    VALIDATION:
    -----------
    - Collection must exist
    - Vector dimension must match collection
    - Vector IDs must be unique within request
    - Vector IDs should be unique in collection (warning if duplicate)

    EXAMPLE REQUEST:
    ----------------
    ```json
    {
        "vectors": [
            {
                "id": "vec1",
                "vector": [0.1, 0.2, 0.3],
                "metadata": {"category": "tech", "tags": ["ai", "ml"]}
            },
            {
                "id": "vec2",
                "vector": [0.4, 0.5, 0.6],
                "metadata": {"category": "science"}
            }
        ]
    }
    ```

    Args:
        collection_name: Name of target collection
        request: InsertVectorRequest with vectors to insert
        manager: Collection manager (injected)

    Returns:
        InsertVectorResponse with insertion summary

    Raises:
        HTTPException 404: Collection not found
        HTTPException 400: Invalid vectors (wrong dimension, duplicates)
    """
    try:
        logger.info(f"Inserting {len(request.vectors)} vectors into '{collection_name}'")

        # Step 1: Get collection
        collection = manager.get_collection(collection_name)

        # Step 2: Validate no duplicate IDs in request
        ids_in_request = [v.id for v in request.vectors]
        if len(ids_in_request) != len(set(ids_in_request)):
            # Find duplicates for error message
            seen = set()
            duplicates = []
            for vid in ids_in_request:
                if vid in seen:
                    duplicates.append(vid)
                seen.add(vid)

            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Duplicate vector IDs in request: {duplicates}"
            )

        # Step 3: Prepare vectors for insertion
        # Format: [(user_id, vector, metadata), ...]
        vectors_to_insert = [
            (v.id, v.vector, v.metadata)
            for v in request.vectors
        ]

        # Step 4: Insert vectors
        result = collection.insert_vectors(vectors_to_insert)

        logger.info(
            f"Successfully inserted {result['inserted']} vectors into '{collection_name}'"
        )

        # Step 5: Return response
        return InsertVectorResponse(
            inserted=result["inserted"],
            ids=result["ids"]
        )

    except ValueError as e:
        # Collection not found or dimension mismatch
        logger.error(f"Failed to insert vectors: {e}")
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


@router.get(
    "/collections/{collection_name}/vectors/{vector_id}",
    response_model=VectorResponse,
    summary="Get vector by ID",
    description="Retrieve a specific vector from the collection by its ID"
)
async def get_vector(
    collection_name: str,
    vector_id: str,
    include_vector: bool = Query(True, description="Include vector data in response"),
    include_metadata: bool = Query(True, description="Include metadata in response"),
    manager: CollectionManager = Depends(get_collection_manager)
):
    """
    Get a vector by its user-provided ID.

    LOOKUP PROCESS:
    ---------------
    1. Get collection
    2. Look up internal ID from user ID (via metadata store)
    3. Fetch vector data (if requested)
    4. Fetch metadata (if requested)
    5. Combine and return

    WHY TWO IDs?
    ------------
    - User ID: Your identifier ("doc_123", "image_456")
    - Internal ID: Our storage index (0, 1, 2, ...)

    We maintain a mapping: user_id → internal_id
    This allows:
    - Meaningful IDs for users
    - Efficient array indexing internally
    - Easy deletion and updates

    QUERY PARAMETERS:
    -----------------
    - include_vector: Set to false to save bandwidth if you only need metadata
    - include_metadata: Set to false if you only need the vector

    Use cases:
    - include_vector=false: Check if vector exists, get metadata only
    - include_metadata=false: Get raw vector for computation

    Args:
        collection_name: Name of collection
        vector_id: User-provided vector ID
        include_vector: Whether to include vector data
        include_metadata: Whether to include metadata
        manager: Collection manager (injected)

    Returns:
        VectorResponse with vector data and/or metadata

    Raises:
        HTTPException 404: Collection or vector not found
    """
    try:
        logger.debug(f"Retrieving vector '{vector_id}' from '{collection_name}'")

        # Step 1: Get collection
        collection = manager.get_collection(collection_name)

        # Step 2: Look up internal ID from user ID
        metadata_record = collection.metadata_store.get_metadata_by_user_id(vector_id)

        if not metadata_record:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Vector '{vector_id}' not found in collection '{collection_name}'"
            )

        internal_id = metadata_record["internal_id"]

        # Step 3: Prepare response
        response_data = {
            "id": vector_id,
            "internal_id": internal_id
        }

        # Step 4: Fetch vector data if requested
        if include_vector:
            vector_data = collection.vector_store.get_vector(internal_id)
            response_data["vector"] = vector_data.tolist()

        # Step 5: Fetch metadata if requested
        if include_metadata:
            response_data["metadata"] = metadata_record.get("metadata", {})

        return VectorResponse(**response_data)

    except ValueError as e:
        # Collection not found
        logger.error(f"Failed to get vector: {e}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Collection '{collection_name}' not found"
        )


@router.delete(
    "/collections/{collection_name}/vectors/{vector_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete vector",
    description="Delete a specific vector from the collection"
)
async def delete_vector(
    collection_name: str,
    vector_id: str,
    manager: CollectionManager = Depends(get_collection_manager)
):
    """
    Delete a vector from the collection.

    DELETION PROCESS:
    -----------------
    1. Get collection
    2. Look up internal ID
    3. Remove from metadata store
    4. Mark as deleted in vector store (soft delete)
    5. Remove from search index
    6. Return 204 No Content

    SOFT DELETE:
    ------------
    We use "soft delete" - mark as deleted but don't free space:
    - Faster deletion
    - Maintains internal ID stability
    - Space reclaimed during compaction (Phase 4)

    Hard delete (immediate space reclaim) would require:
    - Shifting all subsequent vectors
    - Updating all internal IDs
    - Rebuilding entire index
    - Very expensive for large collections

    COMPACTION:
    -----------
    Over time, deleted vectors accumulate as "holes" in storage.
    Compaction (Phase 4) will:
    - Rebuild storage without deleted vectors
    - Reclaim disk space
    - Optimize for read performance
    - Typically run offline or during low traffic

    Args:
        collection_name: Name of collection
        vector_id: User-provided vector ID to delete
        manager: Collection manager (injected)

    Returns:
        None (204 No Content)

    Raises:
        HTTPException 404: Collection or vector not found
    """
    try:
        logger.info(f"Deleting vector '{vector_id}' from '{collection_name}'")

        # Step 1: Get collection
        collection = manager.get_collection(collection_name)

        # Step 2: Look up internal ID
        metadata_record = collection.metadata_store.get_metadata_by_user_id(vector_id)

        if not metadata_record:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Vector '{vector_id}' not found in collection '{collection_name}'"
            )

        internal_id = metadata_record["internal_id"]

        # Step 3: Delete from metadata store
        collection.metadata_store.delete_metadata(internal_id)

        # Step 4: Delete from index
        # Note: VectorStore keeps the data (soft delete)
        # Index removes the vector from search results
        collection.index.delete(internal_id)

        logger.info(f"Successfully deleted vector '{vector_id}'")

        # Step 5: Return 204 No Content
        return None

    except ValueError as e:
        # Collection not found
        logger.error(f"Failed to delete vector: {e}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Collection '{collection_name}' not found"
        )


@router.get(
    "/collections/{collection_name}/vectors",
    response_model=List[VectorResponse],
    summary="List all vectors",
    description="Get all vectors in the collection (paginated)"
)
async def list_vectors(
    collection_name: str,
    offset: int = Query(0, ge=0, description="Number of vectors to skip"),
    limit: int = Query(100, ge=1, le=1000, description="Maximum vectors to return"),
    include_vectors: bool = Query(False, description="Include vector data (increases response size)"),
    manager: CollectionManager = Depends(get_collection_manager)
):
    """
    List all vectors in a collection with pagination.

    PAGINATION:
    -----------
    Why paginate?
    - Collections can have millions of vectors
    - Returning all at once:
      * Huge response size (GBs of data)
      * High memory usage
      * Network timeout
      * Poor user experience

    Pagination pattern:
    1. First request: offset=0, limit=100 → vectors 0-99
    2. Next request: offset=100, limit=100 → vectors 100-199
    3. Continue until fewer than limit returned

    RESPONSE SIZE:
    --------------
    Without vectors (include_vectors=false):
    - 100 vectors ≈ 10KB (just metadata)

    With vectors (include_vectors=true):
    - 100 vectors @ 1536 dims ≈ 600KB
    - 1000 vectors @ 1536 dims ≈ 6MB

    Recommendation: Use include_vectors=false for listing,
    then fetch specific vectors individually.

    USE CASES:
    ----------
    1. Browse all vector IDs: include_vectors=false, limit=1000
    2. Export collection: Loop with include_vectors=true, limit=100
    3. Count vectors: Get length of response with limit=1
    4. Find vector: Search metadata, then get specific vector

    Args:
        collection_name: Name of collection
        offset: Number of vectors to skip (for pagination)
        limit: Maximum number of vectors to return (1-1000)
        include_vectors: Whether to include vector data
        manager: Collection manager (injected)

    Returns:
        List of VectorResponse objects

    Raises:
        HTTPException 404: Collection not found
    """
    try:
        logger.debug(
            f"Listing vectors from '{collection_name}' "
            f"(offset={offset}, limit={limit})"
        )

        # Step 1: Get collection
        collection = manager.get_collection(collection_name)

        # Step 2: Get all metadata entries (paginated)
        all_metadata = collection.metadata_store.get_all_metadata(
            offset=offset,
            limit=limit
        )

        # Step 3: Build response
        results = []
        for meta in all_metadata:
            response_data = {
                "id": meta["user_id"],
                "internal_id": meta["internal_id"],
                "metadata": meta.get("metadata", {})
            }

            # Step 4: Optionally include vector data
            if include_vectors:
                vector_data = collection.vector_store.get_vector(meta["internal_id"])
                response_data["vector"] = vector_data.tolist()

            results.append(VectorResponse(**response_data))

        logger.debug(f"Returning {len(results)} vectors")
        return results

    except ValueError as e:
        # Collection not found
        logger.error(f"Failed to list vectors: {e}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Collection '{collection_name}' not found"
        )
