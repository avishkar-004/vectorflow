"""
================================================================================
FILE: main.py
PURPOSE: FastAPI Application - Main Entry Point for REST API
================================================================================

This module creates and configures the FastAPI application, which provides
a REST API interface to the vector database. It handles:
- HTTP request routing
- Response formatting
- Error handling
- CORS configuration
- API documentation (auto-generated)

WHAT IS FASTAPI?
----------------
FastAPI is a modern, high-performance web framework for building APIs with Python.
Key features:
- Automatic API documentation (Swagger UI)
- Request/response validation using Pydantic
- Async support for high concurrency
- Type hints throughout
- Fast performance (comparable to Node.js and Go)

WHY FASTAPI?
------------
1. AUTO DOCUMENTATION: Generates interactive API docs automatically
2. TYPE SAFETY: Catches errors at development time, not runtime
3. VALIDATION: Automatic request validation using Pydantic models
4. PERFORMANCE: One of the fastest Python frameworks
5. ASYNC: Native async/await support for scalability

API ARCHITECTURE:
-----------------
Request Flow:
  Client → FastAPI → Router → Business Logic → Storage → Response

Example:
  POST /api/collections
  ↓
  FastAPI validates request against CreateCollectionRequest model
  ↓
  Router calls CollectionManager.create()
  ↓
  VectorStore and Index are created
  ↓
  Response formatted as CollectionResponse
  ↓
  JSON sent back to client

MIDDLEWARE LAYERS:
------------------
1. CORS: Allow cross-origin requests (for web apps)
2. Error Handler: Convert exceptions to proper HTTP responses
3. Logging: Track all requests and responses
4. Rate Limiting: Prevent abuse (optional)
5. Authentication: API key validation (optional)

ENDPOINTS STRUCTURE:
--------------------
/api/collections/*     - Collection management (CRUD)
/api/collections/{name}/vectors/*  - Vector operations
/api/collections/{name}/search     - Similarity search
/health                            - Health check

AUTO-GENERATED DOCS:
--------------------
FastAPI automatically generates:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- OpenAPI JSON: http://localhost:8000/openapi.json

These docs are interactive - you can test the API directly from the browser!

================================================================================
"""

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from contextlib import asynccontextmanager
import time
from typing import Dict

from vectorflow.api.routers import collections, vectors, search
from vectorflow.api.models import ErrorResponse, HealthResponse
from vectorflow.utils.logger import get_logger
from vectorflow.utils.config import get_config

# Initialize logger
logger = get_logger(__name__)

# Get configuration
config = get_config()


# ============================================================================
# GLOBAL STATE MANAGEMENT
# ============================================================================

class AppState:
    """
    Application state container.

    PATTERN: SINGLETON STATE
    ------------------------
    This class holds global application state that persists across requests:
    - collections: Dictionary of all vector collections
    - start_time: When the server started (for uptime tracking)
    - request_count: Total requests processed (for monitoring)

    WHY GLOBAL STATE?
    -----------------
    - Collections need to persist between requests
    - Creating new index for each request would be too slow
    - Shared state allows caching and connection pooling

    THREAD SAFETY:
    --------------
    In production, use proper locks or async-safe data structures.
    For learning purposes, we keep it simple.
    """

    def __init__(self):
        """Initialize application state."""
        # Dictionary mapping collection_name -> VectorCollection
        # This is our in-memory "database" of collections
        self.collections: Dict = {}

        # Server start time (for uptime calculation)
        self.start_time = time.time()

        # Request counter (for monitoring)
        self.request_count = 0

        logger.info("Application state initialized")


# Global state instance
# This persists for the lifetime of the application
app_state = AppState()


# ============================================================================
# LIFECYCLE MANAGEMENT
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifecycle manager.

    ASYNC CONTEXT MANAGER:
    ----------------------
    This function runs when the application starts and stops.
    It's used for:
    - Startup tasks (load data, connect to databases)
    - Cleanup tasks (close connections, save state)

    FLOW:
    -----
    1. Code before yield: Runs at startup
    2. yield: Application runs (handles requests)
    3. Code after yield: Runs at shutdown

    EXAMPLE USE CASES:
    ------------------
    Startup:
    - Load saved collections from disk
    - Connect to external services
    - Initialize caches

    Shutdown:
    - Save collections to disk
    - Close database connections
    - Flush logs

    Args:
        app: FastAPI application instance

    Yields:
        Control to the application
    """
    # ========================================================================
    # STARTUP: Code here runs when server starts
    # ========================================================================
    logger.info("=" * 60)
    logger.info("VectorFlow API Server Starting")
    logger.info("=" * 60)

    # TODO: Load saved collections from disk
    # For now, we start with empty collections
    logger.info("Collections loaded: 0")

    # Log configuration
    logger.info(f"Host: {config.host}")
    logger.info(f"Port: {config.port}")
    logger.info(f"Data directory: {config.data_dir}")

    logger.info("Server startup complete")
    logger.info("=" * 60)

    # Yield control - application runs here
    yield

    # ========================================================================
    # SHUTDOWN: Code here runs when server stops
    # ========================================================================
    logger.info("=" * 60)
    logger.info("VectorFlow API Server Shutting Down")
    logger.info("=" * 60)

    # TODO: Save collections to disk
    logger.info(f"Saving {len(app_state.collections)} collections...")

    # Calculate uptime
    uptime_seconds = time.time() - app_state.start_time
    uptime_hours = uptime_seconds / 3600

    logger.info(f"Total requests processed: {app_state.request_count}")
    logger.info(f"Uptime: {uptime_hours:.2f} hours")
    logger.info("Shutdown complete")
    logger.info("=" * 60)


# ============================================================================
# FASTAPI APPLICATION CREATION
# ============================================================================

def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.

    FACTORY PATTERN:
    ----------------
    Using a factory function instead of creating app directly allows:
    - Testing with different configurations
    - Creating multiple app instances
    - Dependency injection

    CONFIGURATION:
    --------------
    We configure FastAPI with:
    - Title and description (appears in docs)
    - Version (for API versioning)
    - Lifecycle hooks (startup/shutdown)
    - OpenAPI tags (for organizing docs)

    Returns:
        Configured FastAPI application
    """
    # Create FastAPI instance
    app = FastAPI(
        # API metadata (appears in auto-generated docs)
        title="VectorFlow API",
        description="""
        🚀 **VectorFlow** - High-Performance Vector Database API

        ## Features
        - **Fast Similarity Search**: HNSW algorithm with O(log n) complexity
        - **Multiple Metrics**: Cosine similarity, Euclidean distance, dot product
        - **Metadata Filtering**: Hybrid search combining vectors and structured data
        - **Scalable**: Handle millions of vectors with <100ms latency

        ## Quick Start
        1. Create a collection: `POST /api/collections`
        2. Insert vectors: `POST /api/collections/{name}/vectors`
        3. Search: `POST /api/collections/{name}/search`

        ## Documentation
        - Interactive API: [Swagger UI](/docs)
        - Alternative: [ReDoc](/redoc)
        """,
        version="1.0.0",

        # Lifecycle management
        lifespan=lifespan,

        # OpenAPI tags for organizing endpoints in docs
        openapi_tags=[
            {
                "name": "collections",
                "description": "Manage vector collections (create, list, delete)",
            },
            {
                "name": "vectors",
                "description": "Vector operations (insert, retrieve, update, delete)",
            },
            {
                "name": "search",
                "description": "Similarity search and retrieval",
            },
            {
                "name": "health",
                "description": "Health check and system status",
            },
        ],
    )

    return app


# Create the application
app = create_app()


# ============================================================================
# MIDDLEWARE CONFIGURATION
# ============================================================================

# CORS Middleware
# ----------------
# Allows browser-based applications to access the API
#
# WHAT IS CORS?
# Cross-Origin Resource Sharing - a security feature that restricts
# web pages from making requests to a different domain than the one
# that served the page.
#
# WHY ENABLE IT?
# If you want to build a web frontend (React, Vue, etc.) that calls
# this API, you need to enable CORS.
#
# SECURITY NOTE:
# In production, replace allow_origins=["*"] with specific domains:
# allow_origins=["https://your-frontend.com"]

app.add_middleware(
    CORSMiddleware,
    # Which origins can access the API
    # "*" means all origins (use specific domains in production)
    allow_origins=["*"],

    # Allow credentials (cookies, authorization headers)
    allow_credentials=True,

    # Which HTTP methods are allowed
    allow_methods=["*"],  # GET, POST, PUT, DELETE, etc.

    # Which headers can be sent
    allow_headers=["*"],
)


# Request Logging Middleware
# ---------------------------
# Logs every request for monitoring and debugging

@app.middleware("http")
async def log_requests(request: Request, call_next):
    """
    Log all incoming requests and responses.

    MIDDLEWARE PATTERN:
    -------------------
    Middleware wraps around request processing:

    Request → Middleware (before) → Route Handler → Middleware (after) → Response

    This allows us to:
    - Log requests/responses
    - Measure request duration
    - Add custom headers
    - Handle errors globally

    FLOW:
    -----
    1. Request arrives
    2. Log request details
    3. Call next middleware/route handler
    4. Get response
    5. Log response details
    6. Return response to client

    Args:
        request: Incoming HTTP request
        call_next: Function to call next middleware/handler

    Returns:
        HTTP response
    """
    # Step 1: Record start time
    start_time = time.time()

    # Step 2: Log incoming request
    logger.info(f"→ {request.method} {request.url.path}")

    # Step 3: Increment request counter
    app_state.request_count += 1

    # Step 4: Process request (call route handler)
    response = await call_next(request)

    # Step 5: Calculate processing time
    process_time = (time.time() - start_time) * 1000  # Convert to milliseconds

    # Step 6: Add custom header with processing time
    response.headers["X-Process-Time"] = f"{process_time:.2f}ms"

    # Step 7: Log response
    logger.info(
        f"← {request.method} {request.url.path} "
        f"[{response.status_code}] {process_time:.2f}ms"
    )

    return response


# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """
    Handle Pydantic validation errors.

    WHEN THIS RUNS:
    ---------------
    When a request doesn't match the expected Pydantic model:
    - Missing required fields
    - Wrong data types
    - Failed validation constraints

    EXAMPLE:
    --------
    Request: POST /api/collections with {"name": "test"}  # Missing dimension
    Response: 422 with error details showing dimension is required

    WHY CUSTOM HANDLER?
    -------------------
    FastAPI's default error response is technical. This handler
    formats errors in a user-friendly way matching our ErrorResponse model.

    Args:
        request: The invalid request
        exc: Validation exception with error details

    Returns:
        JSON response with error details
    """
    # Extract error details from exception
    errors = exc.errors()

    # Format errors in user-friendly way
    error_messages = []
    for error in errors:
        # Get field path (e.g., "dimension" or "metadata.category")
        field = " → ".join(str(loc) for loc in error["loc"])
        message = error["msg"]
        error_messages.append(f"{field}: {message}")

    # Create error response
    error_response = ErrorResponse(
        error="ValidationError",
        message="Request validation failed",
        details={
            "errors": error_messages,
            "request_body": await request.body() if request.method in ["POST", "PUT"] else None
        }
    )

    # Log the error
    logger.warning(f"Validation error on {request.url.path}: {error_messages}")

    # Return 422 Unprocessable Entity
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=error_response.dict()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """
    Handle unexpected errors.

    SAFETY NET:
    -----------
    This catches any exception that wasn't handled by route handlers.
    Prevents server from crashing and returning ugly error pages.

    WHAT IT DOES:
    -------------
    1. Log the full error with stack trace
    2. Return generic error message to client (hide internal details)
    3. Return 500 Internal Server Error

    SECURITY NOTE:
    --------------
    Never send internal error details to clients in production!
    Log them server-side for debugging.

    Args:
        request: Request that caused the error
        exc: The exception that was raised

    Returns:
        JSON error response
    """
    # Log full error with stack trace
    logger.error(
        f"Unhandled exception on {request.method} {request.url.path}",
        exc_info=exc
    )

    # Return generic error (don't expose internal details)
    error_response = ErrorResponse(
        error="InternalServerError",
        message="An internal error occurred. Please try again later.",
        details={"request_id": app_state.request_count}  # For support tickets
    )

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=error_response.dict()
    )


# ============================================================================
# ROUTE REGISTRATION
# ============================================================================

# Include routers from different modules
# Each router handles a specific domain (collections, vectors, search)

# Collections router - handles collection management
app.include_router(
    collections.router,
    prefix="/api",  # All routes will start with /api
    tags=["collections"]  # Tag for documentation grouping
)

# Vectors router - handles vector CRUD operations
app.include_router(
    vectors.router,
    prefix="/api",
    tags=["vectors"]
)

# Search router - handles similarity search
app.include_router(
    search.router,
    prefix="/api",
    tags=["search"]
)


# ============================================================================
# HEALTH CHECK ENDPOINT
# ============================================================================

@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health_check():
    """
    Health check endpoint.

    PURPOSE:
    --------
    Used by:
    - Load balancers to check if server is alive
    - Monitoring systems (Prometheus, DataDog, etc.)
    - Deployment systems (Kubernetes readiness probes)
    - Developers for quick status check

    WHAT IT RETURNS:
    ----------------
    - status: "healthy" or "unhealthy"
    - version: API version
    - uptime: How long server has been running
    - collections: Number of collections
    - total_vectors: Total vectors across all collections

    WHEN TO RETURN UNHEALTHY:
    -------------------------
    - Database connection lost
    - Out of memory
    - Critical service unavailable

    For now, we always return healthy. In production, add real checks.

    Returns:
        HealthResponse with server status
    """
    # Calculate uptime
    uptime_seconds = time.time() - app_state.start_time

    # Count total vectors across all collections
    total_vectors = sum(
        len(collection.index)
        for collection in app_state.collections.values()
    ) if app_state.collections else 0

    return HealthResponse(
        status="healthy",
        version="1.0.0",
        uptime_seconds=uptime_seconds,
        collections=len(app_state.collections),
        total_vectors=total_vectors,
        request_count=app_state.request_count
    )


# ============================================================================
# ROOT ENDPOINT
# ============================================================================

@app.get("/", tags=["health"])
async def root():
    """
    Root endpoint - API welcome message.

    Returns basic info and links to documentation.
    """
    return {
        "message": "Welcome to VectorFlow API",
        "version": "1.0.0",
        "documentation": "/docs",
        "alternative_docs": "/redoc",
        "health": "/health",
        "github": "https://github.com/YOUR_USERNAME/vectorflow"
    }


# ============================================================================
# APPLICATION ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    """
    Run the server directly (for development).

    DEVELOPMENT VS PRODUCTION:
    --------------------------
    Development (this):
        python -m vectorflow.api.main
        - Single worker
        - Auto-reload on code changes
        - Detailed error messages

    Production:
        uvicorn vectorflow.api.main:app --workers 4 --host 0.0.0.0
        - Multiple workers for concurrency
        - No auto-reload
        - Error details hidden from clients

    UVICORN:
    --------
    Uvicorn is an ASGI server (like Gunicorn for async Python).
    It handles:
    - HTTP parsing
    - Connection management
    - Process management (workers)
    - Load distribution
    """
    import uvicorn

    logger.info("Starting development server...")
    logger.info("API documentation: http://localhost:8000/docs")

    uvicorn.run(
        "vectorflow.api.main:app",
        host=config.host,
        port=config.port,
        reload=True,  # Auto-reload on code changes (dev only!)
        log_level=config.log_level.lower()
    )
