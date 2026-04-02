"""
Distributed system components for VectorFlow.

This package provides distributed vector database capabilities:
- ConsistentHash: Consistent hashing for load distribution
- ShardManager: Shard lifecycle management
- QueryRouter: Distributed query routing and aggregation
"""

from vectorflow.distributed.consistent_hash import ConsistentHash
from vectorflow.distributed.shard_manager import ShardManager
from vectorflow.distributed.query_router import QueryRouter

__all__ = ["ConsistentHash", "ShardManager", "QueryRouter"]
