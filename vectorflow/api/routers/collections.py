"""
================================================================================
FILE: collections.py
PURPOSE: Collection Management API Endpoints
================================================================================

This module provides REST API endpoints for managing vector collections.
Collections are the top-level containers for vectors, similar to tables in SQL.

ENDPOINTS:
----------
POST   /api/collections              - Create new collection
GET    /api/collections              - List all collections
GET    /api/collections/{name}       - Get collection details
DELETE /api/collections/{name}       - Delete collection

CRUD PATTERN:
-------------
These endpoints follow standard REST conventions:
- POST = Create
- GET = Read
- PUT/PATCH = Update (not implemented - collections are immutable)
- DELETE = Delete

================================================================================
"""

from fastapi import APIRouter, HTTPException, status, Depends
from typing import List

from vectorflow.api.models import (
    CreateCollectionRequest,
    CollectionResponse,
    ErrorResponse
)
from vectorflow.api.collection_manager import CollectionManager
from vectorflow.utils.logger import get_logger

logger = get_logger(__name__)

# Create router
router = APIRouter()


# Dependency injection - provides collection manager to all endpoints
def get_collection_manager() -> CollectionManager:
    """
    Get the global collection manager instance.

    DEPENDENCY INJECTION:
    ---------------------
    FastAPI calls this function for each request that needs it.
    This pattern allows:
    - Easy testing (inject mock manager)
    - Centralized state management
    - Clear dependencies
    """
    # In real implementation, this would be stored in app state
    # For now, create a simple singleton
    if not hasattr(get_collection_manager, "instance"):
        get_collection_manager.instance = CollectionManager()
    return get_collection_manager.instance


@router.post(
    "/collections",
    response_model=CollectionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new collection",
    description="Create a new vector collection with specified dimension and settings"
)
async def create_collection(
    request: CreateCollectionRequest,
    manager: CollectionManager = Depends(get_collection_manager)
):
    """
    Create a new vector collection.

    EXAMPLE REQUEST:
    ----------------
    ```json
    {
        "name": "documents",
        "dimension": 1536,
        "metric": "cosine",
        "index_type": "hnsw",
        "index_params": {"M": 16, "ef_construction": 200}
    }
    ```

    RESPONSE:
    ---------
    Returns CollectionResponse with collection details

    ERRORS:
    -------
    - 400: Collection already exists
    - 422: Validation error (invalid dimension, etc.)
    """
    try:
        logger.info(f"Creating collection: {request.name}")

        # Create collection using manager
        collection = manager.create_collection(
            name=request.name,
            dimension=request.dimension,
            metric=request.metric.value,
            index_type=request.index_type.value,
            index_params=request.index_params
        )

        # Get stats for response
        stats = collection.get_stats()

        return CollectionResponse(
            name=stats["name"],
            dimension=stats["dimension"],
            metric=stats["metric"],
            index_type=stats["index_type"],
            vector_count=stats["vector_count"],
            index_size_mb=stats["index_size_mb"],
            created_at=None  # TODO: Add timestamp
        )

    except ValueError as e:
        logger.error(f"Failed to create collection: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )


@router.get(
    "/collections",
    response_model=List[CollectionResponse],
    summary="List all collections",
    description="Get a list of all vector collections with their statistics"
)
async def list_collections(
    manager: CollectionManager = Depends(get_collection_manager)
):
    """
    List all collections.

    RESPONSE:
    ---------
    Returns array of CollectionResponse objects
    """
    logger.info("Listing all collections")

    collections_stats = manager.list_collections()

    return [
        CollectionResponse(
            name=stats["name"],
            dimension=stats["dimension"],
            metric=stats["metric"],
            index_type=stats["index_type"],
            vector_count=stats["vector_count"],
            index_size_mb=stats["index_size_mb"]
        )
        for stats in collections_stats
    ]


@router.get(
    "/collections/{name}",
    response_model=CollectionResponse,
    summary="Get collection details",
    description="Get detailed information about a specific collection"
)
async def get_collection(
    name: str,
    manager: CollectionManager = Depends(get_collection_manager)
):
    """Get collection by name."""
    try:
        collection = manager.get_collection(name)
        stats = collection.get_stats()

        return CollectionResponse(
            name=stats["name"],
            dimension=stats["dimension"],
            metric=stats["metric"],
            index_type=stats["index_type"],
            vector_count=stats["vector_count"],
            index_size_mb=stats["index_size_mb"]
        )

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Collection '{name}' not found"
        )


@router.delete(
    "/collections/{name}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete collection",
    description="Delete a vector collection and all its data"
)
async def delete_collection(
    name: str,
    manager: CollectionManager = Depends(get_collection_manager)
):
    """Delete a collection."""
    try:
        logger.info(f"Deleting collection: {name}")
        manager.delete_collection(name)
        return None  # 204 No Content

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Collection '{name}' not found"
        )
