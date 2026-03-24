"""
================================================================================
FILE: models.py
PURPOSE: Pydantic Models for API Request/Response Validation
================================================================================

This module defines the data models used by the REST API. These models:
1. Validate incoming requests automatically
2. Generate API documentation (OpenAPI/Swagger)
3. Provide type safety
4. Serialize responses to JSON

WHAT IS PYDANTIC?
-----------------
Pydantic is a data validation library that uses Python type hints.
It automatically:
- Validates data types
- Converts types when possible
- Generates JSON schemas
- Provides clear error messages

BENEFITS:
---------
1. Type Safety: Catch errors before they reach your code
2. Auto Documentation: FastAPI uses these models to generate docs
3. Clear Contracts: Models define exactly what API expects/returns
4. Data Conversion: Automatic type coercion and validation

EXAMPLE:
--------
Without Pydantic:
    data = request.json()
    if 'name' not in data:
        return error
    if not isinstance(data['dimension'], int):
        return error
    ...

With Pydantic:
    request: CreateCollectionRequest  # Automatic validation!

MODEL HIERARCHY:
----------------
Requests (what clients send):
- CreateCollectionRequest
- InsertVectorRequest
- SearchRequest
- UpdateMetadataRequest

Responses (what server returns):
- CollectionResponse
- VectorResponse
- SearchResult
- ErrorResponse

================================================================================
"""

from pydantic import BaseModel, Field, validator
from typing import List, Dict, Any, Optional
from enum import Enum


# ============================================================================
# ENUMERATIONS
# ============================================================================

class DistanceMetric(str, Enum):
    """
    Supported distance metrics.

    String enum allows direct JSON serialization and validation.
    """
    COSINE = "cosine"
    EUCLIDEAN = "euclidean"
    L2 = "l2"  # Alias for euclidean
    DOT = "dot"
    DOT_PRODUCT = "dot_product"


class IndexType(str, Enum):
    """
    Supported index types.

    FLAT: Brute-force exact search (O(n))
    - Best for: <10K vectors
    - Recall: 100%
    - Speed: Slow for large datasets

    HNSW: Fast approximate search (O(log n))
    - Best for: >10K vectors
    - Recall: 95-99%
    - Speed: Fast even for millions of vectors
    """
    FLAT = "flat"
    HNSW = "hnsw"


# ============================================================================
# COLLECTION MODELS
# ============================================================================

class CreateCollectionRequest(BaseModel):
    """
    Request model for creating a new collection.

    WHAT IS A COLLECTION?
    ---------------------
    A collection is like a "table" in traditional databases.
    It contains vectors of the same dimension with the same settings.

    Example use cases:
    - "documents": Text embeddings (dimension=1536 from OpenAI)
    - "images": Image embeddings (dimension=512 from ResNet)
    - "users": User preference vectors (dimension=100)

    DESIGN PATTERN:
    ---------------
    Each collection has:
    - Unique name (identifier)
    - Fixed dimension (all vectors must match)
    - Distance metric (how to compare vectors)
    - Index type (search algorithm)

    Attributes:
        name: Collection name (must be unique, alphanumeric + underscore)
        dimension: Vector dimension (must be > 0)
        metric: Distance metric for similarity
        index_type: Which index algorithm to use
        index_params: Optional parameters for index (e.g., HNSW M, ef)
    """
    name: str = Field(
        ...,  # Required field
        min_length=1,
        max_length=100,
        description="Collection name (alphanumeric and underscores only)",
        example="my_documents"
    )

    dimension: int = Field(
        ...,
        gt=0,  # Greater than 0
        le=10000,  # Less than or equal to 10000 (reasonable limit)
        description="Vector dimension",
        example=128
    )

    metric: DistanceMetric = Field(
        default=DistanceMetric.COSINE,
        description="Distance metric for similarity computation",
        example="cosine"
    )

    index_type: IndexType = Field(
        default=IndexType.HNSW,
        description="Index type (flat for exact search, hnsw for fast approximate)",
        example="hnsw"
    )

    index_params: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Index-specific parameters (e.g., {'M': 16, 'ef_construction': 200} for HNSW)",
        example={"M": 16, "ef_construction": 200}
    )

    @validator('name')
    def name_must_be_valid(cls, v):
        """
        Validate collection name format.

        RULES:
        ------
        - Alphanumeric and underscores only
        - No spaces or special characters
        - This ensures filesystem safety and URL safety

        Args:
            v: Name value to validate

        Returns:
            str: Validated name

        Raises:
            ValueError: If name contains invalid characters
        """
        if not v.replace('_', '').isalnum():
            raise ValueError('Name must contain only alphanumeric characters and underscores')
        return v

    class Config:
        """Pydantic configuration."""
        schema_extra = {
            "example": {
                "name": "my_collection",
                "dimension": 128,
                "metric": "cosine",
                "index_type": "hnsw",
                "index_params": {"M": 16, "ef_construction": 200}
            }
        }


class CollectionResponse(BaseModel):
    """
    Response model for collection information.

    WHEN RETURNED:
    --------------
    - After creating a collection
    - When listing collections
    - When getting collection details

    Attributes:
        name: Collection name
        dimension: Vector dimension
        metric: Distance metric
        index_type: Index algorithm
        vector_count: Number of vectors in collection
        index_size_mb: Approximate index size in megabytes
        created_at: When collection was created (optional)
    """
    name: str
    dimension: int
    metric: str
    index_type: str
    vector_count: int = Field(description="Number of vectors in collection")
    index_size_mb: float = Field(description="Approximate memory usage in MB")
    created_at: Optional[str] = None

    class Config:
        schema_extra = {
            "example": {
                "name": "my_collection",
                "dimension": 128,
                "metric": "cosine",
                "index_type": "hnsw",
                "vector_count": 10000,
                "index_size_mb": 45.2,
                "created_at": "2024-03-15T10:30:00Z"
            }
        }


# ============================================================================
# VECTOR MODELS
# ============================================================================

class InsertVectorRequest(BaseModel):
    """
    Request model for inserting a single vector.

    USAGE:
    ------
    Used when adding vectors to a collection. Each vector has:
    - id: User-provided identifier (string)
    - vector: The actual embedding (list of floats)
    - metadata: Optional key-value data for filtering

    BATCH INSERTION:
    ----------------
    For bulk inserts, send list of these objects.

    Attributes:
        id: User-defined vector ID (must be unique within collection)
        vector: Vector data (must match collection dimension)
        metadata: Optional metadata for hybrid search/filtering
    """
    id: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="User-defined vector ID (must be unique)",
        example="doc_12345"
    )

    vector: List[float] = Field(
        ...,
        description="Vector embeddings (must match collection dimension)",
        example=[0.1, 0.2, 0.3, 0.4]
    )

    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional metadata for filtering and retrieval",
        example={"title": "My Document", "category": "tech", "date": "2024-03-15"}
    )

    @validator('vector')
    def vector_must_not_be_empty(cls, v):
        """Ensure vector is not empty."""
        if len(v) == 0:
            raise ValueError('Vector cannot be empty')
        return v

    class Config:
        schema_extra = {
            "example": {
                "id": "doc_123",
                "vector": [0.1, 0.2, 0.3, 0.4, 0.5],
                "metadata": {"title": "Example Document", "category": "tech"}
            }
        }




class InsertVectorResponse(BaseModel):
    """Response model for vector insertion."""
    inserted: int = Field(description='Number of vectors inserted')
    ids: List[str] = Field(description='List of inserted vector IDs')

    class Config:
        schema_extra = {
            'example': {
                'inserted': 2,
                'ids': ['doc_1', 'doc_2']
            }
        }

class VectorResponse(BaseModel):
    """
    Response model for vector operations.

    WHEN RETURNED:
    --------------
    - After inserting vectors (confirmation)
    - When retrieving vectors by ID
    - As part of search results

    Attributes:
        id: User-defined vector ID
        vector: Vector data (optional, can be excluded for efficiency)
        metadata: Associated metadata
        internal_id: System's internal ID (optional)
    """
    id: str
    vector: Optional[List[float]] = None  # Can be omitted to save bandwidth
    metadata: Optional[Dict[str, Any]] = None
    internal_id: Optional[int] = None

    class Config:
        schema_extra = {
            "example": {
                "id": "doc_123",
                "vector": [0.1, 0.2, 0.3],
                "metadata": {"title": "Example"},
                "internal_id": 42
            }
        }


# ============================================================================
# SEARCH MODELS
# ============================================================================

class SearchRequest(BaseModel):
    """
    Request model for similarity search.

    SEARCH WORKFLOW:
    ----------------
    1. Client sends query vector + parameters
    2. Server finds top-k most similar vectors
    3. Returns results sorted by similarity

    PARAMETERS EXPLAINED:
    ---------------------
    vector: What to search for
    top_k: How many results to return
    filter: Metadata conditions to apply
    ef: HNSW-specific parameter (quality/speed tradeoff)
    include_vector: Whether to return vector data (usually false to save bandwidth)
    include_metadata: Whether to return metadata (usually true)

    Attributes:
        vector: Query vector for similarity search
        top_k: Number of results to return
        filter: Optional metadata filter conditions
        ef: HNSW search parameter (higher = better recall, slower)
        include_vector: Return vector data in results
        include_metadata: Return metadata in results
    """
    query_vector: List[float] = Field(
        ...,
        description="Query vector for similarity search",
        example=[0.1, 0.2, 0.3, 0.4]
    )

    vector: Optional[List[float]] = Field(
        default=None,
        description="Alias for query_vector (deprecated)",
    )

    top_k: int = Field(
        default=10,
        ge=1,  # At least 1
        le=1000,  # At most 1000 (prevent abuse)
        description="Number of results to return",
        example=10
    )

    filter: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Metadata filter conditions (e.g., {'category': 'tech'})",
        example={"category": "tech", "date_gte": "2024-01-01"}
    )

    ef: Optional[int] = Field(
        default=None,
        ge=1,
        le=1000,
        description="HNSW search parameter (higher = better recall, slower search)",
        example=50
    )

    include_vector: bool = Field(
        default=False,
        description="Include vector data in results (saves bandwidth if false)",
        example=False
    )

    include_metadata: bool = Field(
        default=True,
        description="Include metadata in results",
        example=True
    )

    class Config:
        schema_extra = {
            "example": {
                "vector": [0.1, 0.2, 0.3],
                "top_k": 10,
                "filter": {"category": "tech"},
                "ef": 50,
                "include_vector": False,
                "include_metadata": True
            }
        }


class SearchResult(BaseModel):
    """
    Single search result item.

    INTERPRETATION:
    ---------------
    - id: Which vector matched
    - score: How similar it is (interpretation depends on metric)
    - vector: The matched vector (if requested)
    - metadata: Associated metadata

    SCORE RANGES:
    -------------
    Cosine similarity: [-1, 1] (1 = identical, 0 = orthogonal, -1 = opposite)
    Euclidean distance: [0, ∞) (0 = identical, larger = more different)
    Dot product: (-∞, ∞) (higher = more similar for normalized vectors)

    Attributes:
        id: Vector ID
        score: Similarity score
        vector: Vector data (optional)
        metadata: Metadata (optional)
        rank: Position in results (0 = best match)
    """
    id: str
    score: float = Field(description="Similarity score (interpretation depends on metric)")
    vector: Optional[List[float]] = None
    metadata: Optional[Dict[str, Any]] = None
    rank: Optional[int] = None
    internal_id: Optional[int] = None

    class Config:
        schema_extra = {
            "example": {
                "id": "doc_123",
                "score": 0.95,
                "metadata": {"title": "Relevant Document"},
                "rank": 0
            }
        }


class SearchResponse(BaseModel):
    """
    Complete search response.

    USAGE:
    ------
    Wraps search results with metadata about the search operation.

    Attributes:
        results: List of search results
        total: Total number of results
        query_time_ms: How long the search took
        metric: Which metric was used
    """
    results: List[SearchResult] = Field(description="Search results sorted by relevance")
    total: int = Field(description="Number of results returned")
    count: Optional[int] = Field(default=None, description="Alias for total")
    query_time_ms: float = Field(description="Search execution time in milliseconds")
    search_time_ms: Optional[float] = Field(default=None, description="Alias for query_time_ms")
    metric: str = Field(description="Distance metric used")

    class Config:
        schema_extra = {
            "example": {
                "results": [
                    {"id": "doc_1", "score": 0.95, "rank": 0},
                    {"id": "doc_2", "score": 0.87, "rank": 1}
                ],
                "total": 2,
                "query_time_ms": 1.23,
                "metric": "cosine"
            }
        }


# ============================================================================
# UTILITY MODELS
# ============================================================================

class ErrorResponse(BaseModel):
    """
    Standard error response format.

    CONSISTENT ERROR HANDLING:
    --------------------------
    All API errors return this format for client consistency.

    Attributes:
        error: Error type/code
        message: Human-readable error description
        details: Optional additional information
    """
    error: str = Field(description="Error type")
    message: str = Field(description="Error description")
    details: Optional[Dict[str, Any]] = None

    class Config:
        schema_extra = {
            "example": {
                "error": "DimensionMismatch",
                "message": "Vector dimension 256 doesn't match collection dimension 128",
                "details": {"expected": 128, "got": 256}
            }
        }


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(example="healthy")
    version: str = Field(example="1.0.0")
    uptime_seconds: float = Field(example=3600.0, description="Server uptime in seconds")
    collections: int = Field(example=5, description="Number of collections")
    total_vectors: int = Field(example=10000, description="Total vectors across all collections")
    request_count: int = Field(example=100, description="Total requests processed")
