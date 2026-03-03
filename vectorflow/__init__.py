"""
VectorFlow - AI-Powered Vector Database

A high-performance vector database for storing and querying high-dimensional embeddings.
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__license__ = "MIT"

from vectorflow.storage.vector_store import VectorStore
from vectorflow.index.flat import FlatIndex
from vectorflow.storage.metadata_store import MetadataStore

__all__ = [
    "VectorStore",
    "FlatIndex",
    "MetadataStore",
    "__version__",
]
