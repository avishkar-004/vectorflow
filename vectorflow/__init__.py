"""
VectorFlow - High-Performance Vector Database

A vector database for storing and querying high-dimensional embeddings
with support for HNSW indexing, distributed sharding, and crash recovery.
"""

__version__ = "1.0.0"
__author__ = "Avishkar Pawar"
__license__ = "MIT"

from vectorflow.storage.vector_store import VectorStore
from vectorflow.index.flat import FlatIndex
from vectorflow.index.hnsw import HNSWIndex
from vectorflow.storage.metadata_store import MetadataStore

__all__ = [
    "VectorStore",
    "FlatIndex",
    "HNSWIndex",
    "MetadataStore",
    "__version__",
]
