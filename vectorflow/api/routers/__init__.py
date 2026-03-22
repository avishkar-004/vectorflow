"""
API routers for VectorFlow.

This package contains all API route handlers organized by domain:
- collections: Collection management (create, list, get, delete)
- vectors: Vector operations (insert, get, delete, list)
- search: Similarity search

Each router is included in the main FastAPI application with
appropriate prefixes and tags.
"""

from vectorflow.api.routers import collections, vectors, search

__all__ = ["collections", "vectors", "search"]
