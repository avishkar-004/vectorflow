"""
================================================================================
FILE: shard_manager.py
PURPOSE: Shard Management for Distributed Vector Storage
================================================================================

This module manages shards (partitions) of vector data across multiple servers
in a distributed vector database.

WHAT IS SHARDING?
-----------------
Sharding = splitting data across multiple servers (shards)

Why shard?
- Single server limits: RAM, CPU, disk
- Shard across N servers: N× capacity, N× throughput

Example:
- 100M vectors × 1536 dims × 4 bytes = 600GB
- One server: 600GB RAM needed
- 10 shards: 60GB RAM per shard ✓

HOW SHARDING WORKS:
-------------------
1. Divide data into chunks (shards)
2. Assign each shard to a server
3. Route queries to appropriate shard(s)
4. Aggregate results

SHARDING STRATEGIES:
--------------------
1. **Hash-based** (we use this):
   - shard = hash(vector_id) % num_shards
   - Pros: Even distribution
   - Cons: Range queries split across shards

2. **Range-based**:
   - shard 1: IDs 0-999, shard 2: IDs 1000-1999
   - Pros: Range queries efficient
   - Cons: Uneven load if data skewed

3. **Geographic**:
   - shard by region (US, EU, Asia)
   - Pros: Low latency for local queries
   - Cons: Uneven global load

SHARD LIFECYCLE:
----------------
1. CREATE: Initialize new shard on server
2. INSERT: Add vectors to appropriate shard
3. SEARCH: Query one or all shards
4. REBALANCE: Move data when adding/removing shards
5. DELETE: Remove shard

================================================================================
"""

from typing import Dict, List, Any, Optional, Tuple
from vectorflow.distributed.consistent_hash import ConsistentHash
from vectorflow.utils.logger import get_logger

logger = get_logger(__name__)


class ShardManager:
    """
    Manages vector data shards across distributed servers.

    Attributes:
        consistent_hash: ConsistentHash for shard assignment
        shards: Dict mapping shard_id → shard_metadata
        replication_factor: Number of replicas per shard
    """

    def __init__(self, replication_factor: int = 3):
        """
        Initialize shard manager.

        Args:
            replication_factor: Number of replicas per shard
        """
        self.consistent_hash = ConsistentHash(num_virtual_nodes=150)
        self.shards: Dict[str, Dict[str, Any]] = {}
        self.replication_factor = replication_factor

        logger.info(f"Initialized ShardManager (replication={replication_factor})")

    def add_shard(self, shard_id: str, server_address: str) -> None:
        """
        Add a new shard.

        Args:
            shard_id: Unique shard identifier
            server_address: Server address (e.g., "192.168.1.10:8000")
        """
        self.consistent_hash.add_server(shard_id)
        self.shards[shard_id] = {
            "shard_id": shard_id,
            "server_address": server_address,
            "vector_count": 0,
            "status": "active"
        }
        logger.info(f"Added shard '{shard_id}' at {server_address}")

    def remove_shard(self, shard_id: str) -> None:
        """
        Remove a shard (requires rebalancing).

        Args:
            shard_id: Shard to remove

        Raises:
            ValueError: If shard not found
        """
        if shard_id not in self.shards:
            raise ValueError(f"Shard '{shard_id}' not found")

        # Mark shard as draining before removal to prevent
        # new queries from being routed to it
        self.shards[shard_id]["status"] = "draining"
        logger.info(f"Marking shard '{shard_id}' as draining")

        self.consistent_hash.remove_server(shard_id)
        del self.shards[shard_id]
        logger.info(f"Removed shard '{shard_id}'")

    def get_shard_for_vector(self, vector_id: str) -> Optional[str]:
        """
        Get the shard responsible for a vector.

        Args:
            vector_id: Vector identifier

        Returns:
            Shard ID
        """
        return self.consistent_hash.get_server(vector_id)

    def get_all_shards(self) -> List[str]:
        """Get list of all shard IDs."""
        return list(self.shards.keys())

    def get_active_shards(self) -> List[str]:
        """Get list of active (non-draining) shard IDs."""
        return [
            shard_id for shard_id, meta in self.shards.items()
            if meta.get("status") == "active"
        ]

    def get_stats(self) -> Dict[str, Any]:
        """Get shard statistics."""
        return {
            "num_shards": len(self.shards),
            "replication_factor": self.replication_factor,
            "shards": self.shards,
            "hash_ring_stats": self.consistent_hash.get_stats()
        }
