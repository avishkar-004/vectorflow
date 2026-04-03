"""
================================================================================
FILE: consistent_hash.py
PURPOSE: Consistent Hashing for Distributed Load Balancing
================================================================================

This module implements consistent hashing, a technique for distributing data
across multiple servers in a way that minimizes redistribution when servers
are added or removed.

WHAT IS CONSISTENT HASHING?
----------------------------
A method to distribute data (vectors) across multiple servers (shards) such that:
1. Each item maps to a specific server
2. Adding/removing servers only affects neighboring items
3. Load is evenly distributed

PROBLEM IT SOLVES:
-------------------
Traditional hashing: server = hash(key) % num_servers

Issues:
- Add server: Almost ALL data must move (e.g., from 3 to 4 servers = 75% data moves!)
- Remove server: Same problem
- Uneven load distribution
- Expensive rebalancing

Consistent hashing: Only ~1/N data moves when adding/removing servers!

REAL-WORLD ANALOGY:
-------------------
Imagine a clock face (0-360 degrees):

1. Place servers randomly around the clock:
   - Server A at 45°
   - Server B at 180°
   - Server C at 270°

2. Place data items randomly around the clock:
   - Item X at 100°

3. Each item belongs to the next server clockwise:
   - Item X (100°) → Server B (180°)

4. Add Server D at 200°:
   - Only items between 180° and 200° move from B to D
   - All other items stay put!

HOW IT WORKS:
-------------
1. Create a hash ring (circle) with range [0, 2^32-1]
2. Hash each server name to multiple points on ring (virtual nodes)
3. Hash each data key to a point on ring
4. Data belongs to the next server clockwise

VIRTUAL NODES:
--------------
Why multiple points per server?

Single point per server:
- Server A at position 1000
- Server B at position 5000
- Server C at position 9000
- Uneven distribution! (Server A gets range 9000-1000 = ~60%)

Multiple virtual nodes:
- Server A: 100, 4000, 8000
- Server B: 2000, 6000, 9500
- Server C: 500, 5500, 7000
- More even distribution (~33% each)

Typically use 100-500 virtual nodes per physical server.

ALGORITHM:
----------
```python
class ConsistentHash:
    ring = {}  # position -> server_name
    sorted_positions = []  # sorted list of positions

    def add_server(server_name):
        for i in range(num_virtual_nodes):
            position = hash(f"{server_name}:{i}")
            ring[position] = server_name
            sorted_positions.append(position)
        sorted_positions.sort()

    def get_server(key):
        position = hash(key)
        # Binary search for next server clockwise
        idx = binary_search_ge(sorted_positions, position)
        return ring[sorted_positions[idx % len(sorted_positions)]]
```

EXAMPLE:
--------
```python
ch = ConsistentHash(num_virtual_nodes=100)

# Add servers
ch.add_server("server1")
ch.add_server("server2")
ch.add_server("server3")

# Distribute data
server = ch.get_server("vector_123")  # Returns: "server2"
server = ch.get_server("vector_456")  # Returns: "server1"

# Add new server (only ~25% data moves)
ch.add_server("server4")

# Remove server (only its data moves)
ch.remove_server("server2")
```

KEY PROPERTIES:
---------------
1. **Minimal redistribution**: Only K/N keys move when adding Nth server
2. **Even distribution**: Virtual nodes ensure balance
3. **Fast lookups**: O(log N) via binary search
4. **Deterministic**: Same key always maps to same server

PERFORMANCE:
------------
- Add server: O(V log N) where V = virtual nodes, N = positions
- Remove server: O(V log N)
- Get server: O(log N) binary search
- Space: O(S * V) where S = num servers

PRODUCTION CONSIDERATIONS:
---------------------------
1. Use 100-500 virtual nodes for good distribution
2. Use consistent hash function (MD5, SHA1)
3. Handle server failures gracefully
4. Consider data replication (replicate to R servers)
5. Monitor load distribution

LIMITATIONS:
------------
- Doesn't handle heterogeneous servers (different capacities)
  → Solution: Weighted consistent hashing
- Hash collisions possible (rare with good hash function)
- Need to track server metadata separately

USE CASES:
----------
- Distributed caches (Memcached, Redis Cluster)
- Content delivery networks (CDN)
- Distributed databases (Cassandra, DynamoDB)
- Load balancers
- Our vector database sharding!

ALTERNATIVES:
-------------
- Jump Hash: Simpler but doesn't support weights
- Rendezvous Hash: Better for small # of servers
- Range Partitioning: Better for ordered data

================================================================================
"""

import hashlib
import bisect
from typing import Optional, List, Dict, Set, Any

from vectorflow.utils.logger import get_logger

logger = get_logger(__name__)


class ConsistentHash:
    """
    Consistent hashing ring for distributing data across servers.

    IMPLEMENTATION:
    ---------------
    - Ring represented as sorted list of positions
    - Each position maps to a server
    - Binary search for fast server lookup

    THREAD SAFETY:
    --------------
    This class is NOT thread-safe. For concurrent use, add locks.

    Attributes:
        num_virtual_nodes: Number of virtual nodes per server
        ring: Mapping from hash position to server name
        sorted_positions: Sorted list of all positions (for binary search)
        servers: Set of all server names
    """

    def __init__(self, num_virtual_nodes: int = 150):
        """
        Initialize consistent hash ring.

        VIRTUAL NODES:
        --------------
        More virtual nodes = better distribution but more memory.
        Recommended: 100-500

        Args:
            num_virtual_nodes: Number of virtual nodes per physical server
        """
        self.num_virtual_nodes = num_virtual_nodes
        self.ring: Dict[int, str] = {}  # position -> server_name
        self.sorted_positions: List[int] = []  # sorted positions for binary search
        self.servers: Set[str] = set()  # all server names

        logger.info(f"Initialized ConsistentHash with {num_virtual_nodes} virtual nodes")

    def _hash(self, key: str) -> int:
        """
        Hash a key to a position on the ring.

        HASH FUNCTION:
        --------------
        Uses MD5 for:
        - Good distribution (pseudo-random)
        - Fast computation
        - Deterministic (same input → same output)

        Note: MD5 is NOT secure, but that's OK here.
        We only need good distribution, not cryptographic security.

        RING SIZE:
        ----------
        2^32 = 4,294,967,296 positions
        Large enough to avoid collisions

        Args:
            key: String to hash

        Returns:
            Integer position in [0, 2^32-1]
        """
        # Compute MD5 hash
        # MD5 produces 128-bit hash, we take first 32 bits
        hash_digest = hashlib.md5(key.encode('utf-8')).digest()

        # Convert first 4 bytes to integer
        # big-endian byte order
        position = int.from_bytes(hash_digest[:4], 'big')

        return position

    def add_server(self, server_name: str) -> None:
        """
        Add a server to the hash ring.

        PROCESS:
        --------
        1. For each virtual node:
           a. Hash "{server_name}:{node_number}"
           b. Add position to ring
        2. Resort positions for binary search
        3. Track server in set

        EXAMPLE:
        --------
        add_server("server1") creates virtual nodes:
        - "server1:0" → position 12345
        - "server1:1" → position 67890
        - ...
        - "server1:149" → position 54321

        COMPLEXITY:
        -----------
        - Time: O(V log N) where V = virtual nodes, N = total positions
        - Space: O(V)

        Args:
            server_name: Name/ID of server to add

        Raises:
            ValueError: If server already exists
        """
        if server_name in self.servers:
            raise ValueError(f"Server '{server_name}' already exists in ring")

        logger.info(f"Adding server '{server_name}' to consistent hash ring")

        # Step 1: Add virtual nodes
        added_positions = []
        for i in range(self.num_virtual_nodes):
            # Create unique key for this virtual node
            virtual_node_key = f"{server_name}:{i}"

            # Hash to position
            position = self._hash(virtual_node_key)

            # Add to ring
            self.ring[position] = server_name
            added_positions.append(position)

        # Step 2: Add to sorted position list
        self.sorted_positions.extend(added_positions)
        self.sorted_positions.sort()  # Re-sort

        # Step 3: Track server
        self.servers.add(server_name)

        logger.debug(
            f"Added {len(added_positions)} virtual nodes for '{server_name}'. "
            f"Total positions: {len(self.sorted_positions)}"
        )

    def remove_server(self, server_name: str) -> None:
        """
        Remove a server from the hash ring.

        PROCESS:
        --------
        1. Find all virtual nodes for this server
        2. Remove from ring
        3. Remove from sorted positions
        4. Remove from server set

        DATA MIGRATION:
        ---------------
        After removing a server, its data must be migrated to next servers.
        This is NOT handled here - caller must:
        1. Identify affected keys (belonged to removed server)
        2. Find new servers for those keys
        3. Migrate data

        COMPLEXITY:
        -----------
        - Time: O(V log N)
        - Space: O(1)

        Args:
            server_name: Name/ID of server to remove

        Raises:
            ValueError: If server doesn't exist
        """
        if server_name not in self.servers:
            raise ValueError(f"Server '{server_name}' not found in ring")

        logger.info(f"Removing server '{server_name}' from consistent hash ring")

        # Step 1: Find and remove all virtual nodes
        positions_to_remove = []
        for position, server in list(self.ring.items()):
            if server == server_name:
                positions_to_remove.append(position)
                del self.ring[position]

        # Step 2: Remove from sorted positions
        for position in positions_to_remove:
            self.sorted_positions.remove(position)

        # Step 3: Remove from server set
        self.servers.remove(server_name)

        logger.debug(
            f"Removed {len(positions_to_remove)} virtual nodes for '{server_name}'. "
            f"Remaining positions: {len(self.sorted_positions)}"
        )

    def get_server(self, key: str) -> Optional[str]:
        """
        Get the server responsible for a given key.

        ALGORITHM:
        ----------
        1. Hash key to position on ring
        2. Find next server position clockwise (>=)
        3. If no position >= key position, wrap around to position 0

        BINARY SEARCH:
        --------------
        Uses bisect.bisect_right() for O(log N) lookup:
        - bisect_right(positions, key_pos) returns index where key_pos would be inserted
        - This is the "next clockwise" position
        - Modulo handles wrap-around

        EXAMPLE:
        --------
        Sorted positions: [100, 500, 1000, 5000]
        Servers: {100: "A", 500: "B", 1000: "C", 5000: "D"}

        get_server("my_key"):
        1. hash("my_key") = 750
        2. bisect_right([100, 500, 1000, 5000], 750) = 2
        3. sorted_positions[2] = 1000
        4. ring[1000] = "C"
        5. Return "C"

        get_server("other_key"):
        1. hash("other_key") = 6000
        2. bisect_right([...], 6000) = 4 (past end)
        3. 4 % 4 = 0 (wrap around)
        4. sorted_positions[0] = 100
        5. ring[100] = "A"
        6. Return "A"

        COMPLEXITY:
        -----------
        - Time: O(log N) where N = total positions
        - Space: O(1)

        Args:
            key: Key to look up (e.g., vector ID)

        Returns:
            Server name, or None if no servers in ring
        """
        if not self.sorted_positions:
            logger.warning("No servers in hash ring")
            return None

        # Step 1: Hash key to position
        key_position = self._hash(key)

        # Step 2: Binary search for next position clockwise
        # bisect_right returns insertion point (next larger value)
        index = bisect.bisect_right(self.sorted_positions, key_position)

        # Step 3: Handle wrap-around
        # If index is past end, wrap to beginning
        index = index % len(self.sorted_positions)

        # Step 4: Get position and lookup server
        position = self.sorted_positions[index]
        server = self.ring[position]

        logger.debug(f"Key '{key}' (position {key_position}) → Server '{server}'")
        return server

    def get_servers_for_replication(
        self,
        key: str,
        replication_factor: int = 3
    ) -> List[str]:
        """
        Get multiple servers for data replication.

        REPLICATION:
        ------------
        For fault tolerance, store each key on R servers:
        - Primary: First server clockwise
        - Replicas: Next R-1 servers clockwise

        EXAMPLE:
        --------
        Ring: [A, B, C, D, E]
        Key hashes to position between B and C
        Replication factor = 3
        Returns: [C, D, E]  # C = primary, D & E = replicas

        WHY REPLICATION?
        ----------------
        - Fault tolerance: Data survives server failure
        - Read scaling: Can read from any replica
        - Geographic distribution: Place replicas in different data centers

        CONSISTENCY:
        ------------
        With replication, need to handle:
        - Write: All replicas or quorum?
        - Read: Any replica or quorum?
        - Conflict resolution: Last-write-wins? Vector clocks?

        COMPLEXITY:
        -----------
        - Time: O(R) where R = replication factor
        - Space: O(R)

        Args:
            key: Key to replicate
            replication_factor: Number of servers to return

        Returns:
            List of server names (ordered by preference)
        """
        if not self.sorted_positions:
            return []

        if replication_factor < 1:
            raise ValueError("Replication factor must be >= 1")

        # Step 1: Get starting position
        key_position = self._hash(key)
        index = bisect.bisect_right(self.sorted_positions, key_position)
        index = index % len(self.sorted_positions)

        # Step 2: Collect unique servers (avoid duplicates from virtual nodes)
        servers = []
        seen = set()

        # Step 3: Walk clockwise around ring
        while len(servers) < replication_factor and len(seen) < len(self.servers):
            position = self.sorted_positions[index]
            server = self.ring[position]

            if server not in seen:
                servers.append(server)
                seen.add(server)

            # Move to next position (wrap around)
            index = (index + 1) % len(self.sorted_positions)

        logger.debug(
            f"Key '{key}' → Servers {servers} "
            f"(replication_factor={replication_factor})"
        )

        return servers

    def get_distribution(self) -> Dict[str, int]:
        """
        Get distribution of positions across servers.

        USE:
        ----
        Monitor load balance. Ideally each server has ~equal positions.

        Returns:
            Dictionary mapping server_name → num_positions
        """
        distribution: Dict[str, int] = {}

        for server in self.servers:
            distribution[server] = 0

        for position, server in self.ring.items():
            distribution[server] += 1

        return distribution

    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the hash ring.

        Returns:
            Dictionary with statistics
        """
        distribution = self.get_distribution()

        if distribution:
            avg_positions = sum(distribution.values()) / len(distribution)
            max_positions = max(distribution.values())
            min_positions = min(distribution.values())
            imbalance = (max_positions - min_positions) / avg_positions if avg_positions > 0 else 0
        else:
            avg_positions = 0
            max_positions = 0
            min_positions = 0
            imbalance = 0

        return {
            "num_servers": len(self.servers),
            "num_virtual_nodes_per_server": self.num_virtual_nodes,
            "total_positions": len(self.sorted_positions),
            "avg_positions_per_server": avg_positions,
            "max_positions": max_positions,
            "min_positions": min_positions,
            "imbalance_ratio": imbalance,  # 0 = perfect balance
            "distribution": distribution
        }

    def get_load_factor(self, server_name: str) -> float:
        """
        Calculate the load factor for a specific server.

        Returns the ratio of keys that would map to this server
        relative to a perfectly balanced distribution.

        Args:
            server_name: Server to check

        Returns:
            Load factor (1.0 = perfectly balanced)
        """
        if server_name not in self.servers or not self.servers:
            return 0.0

        distribution = self.get_distribution()
        avg = sum(distribution.values()) / len(distribution) if distribution else 0
        if avg == 0:
            return 0.0
        return distribution.get(server_name, 0) / avg

    def clear(self) -> None:
        """Clear all servers from the ring."""
        self.ring.clear()
        self.sorted_positions.clear()
        self.servers.clear()
        logger.info("Cleared hash ring")

    def __len__(self) -> int:
        """Return number of servers in ring."""
        return len(self.servers)

    def __contains__(self, server_name: str) -> bool:
        """Check if server exists in ring."""
        return server_name in self.servers

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"ConsistentHash(servers={len(self.servers)}, "
            f"positions={len(self.sorted_positions)}, "
            f"virtual_nodes={self.num_virtual_nodes})"
        )
