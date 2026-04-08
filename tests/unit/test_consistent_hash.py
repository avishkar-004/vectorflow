"""
Tests for Consistent Hashing implementation.
"""

import pytest
from vectorflow.distributed.consistent_hash import ConsistentHash


class TestConsistentHash:
    """Test ConsistentHash functionality."""

    @pytest.fixture
    def hash_ring(self):
        """Create a consistent hash ring."""
        return ConsistentHash(num_virtual_nodes=150)

    def test_initialization(self, hash_ring):
        """Test hash ring initialization."""
        assert hash_ring.num_virtual_nodes == 150
        assert len(hash_ring.ring) == 0
        assert len(hash_ring.sorted_positions) == 0
        assert len(hash_ring.servers) == 0

    def test_add_server(self, hash_ring):
        """Test adding a server to the ring."""
        hash_ring.add_server("server1")

        assert "server1" in hash_ring.servers
        assert len(hash_ring.ring) == 150  # num_virtual_nodes
        assert len(hash_ring.sorted_positions) == 150

        # Verify positions are sorted
        assert hash_ring.sorted_positions == sorted(hash_ring.sorted_positions)

    def test_add_multiple_servers(self, hash_ring):
        """Test adding multiple servers."""
        servers = ["server1", "server2", "server3"]

        for server in servers:
            hash_ring.add_server(server)

        assert len(hash_ring.servers) == 3
        assert len(hash_ring.ring) == 450  # 3 * 150
        assert all(s in hash_ring for s in servers)

    def test_add_duplicate_server_raises_error(self, hash_ring):
        """Test that adding duplicate server raises error."""
        hash_ring.add_server("server1")

        with pytest.raises(ValueError, match="already exists"):
            hash_ring.add_server("server1")

    def test_remove_server(self, hash_ring):
        """Test removing a server."""
        hash_ring.add_server("server1")
        hash_ring.add_server("server2")

        hash_ring.remove_server("server1")

        assert "server1" not in hash_ring.servers
        assert "server2" in hash_ring.servers
        assert len(hash_ring.ring) == 150  # Only server2 remains

    def test_remove_nonexistent_server_raises_error(self, hash_ring):
        """Test that removing non-existent server raises error."""
        with pytest.raises(ValueError, match="not found"):
            hash_ring.remove_server("nonexistent")

    def test_get_server(self, hash_ring):
        """Test getting server for a key."""
        # Add servers
        hash_ring.add_server("server1")
        hash_ring.add_server("server2")
        hash_ring.add_server("server3")

        # Get server for a key
        server = hash_ring.get_server("my_key")

        assert server in ["server1", "server2", "server3"]

        # Same key should always map to same server (deterministic)
        for _ in range(10):
            assert hash_ring.get_server("my_key") == server

    def test_get_server_empty_ring(self, hash_ring):
        """Test getting server from empty ring returns None."""
        assert hash_ring.get_server("my_key") is None

    def test_key_distribution(self, hash_ring):
        """Test that keys are distributed across servers."""
        # Add servers
        servers = ["server1", "server2", "server3"]
        for server in servers:
            hash_ring.add_server(server)

        # Distribute many keys
        distribution = {"server1": 0, "server2": 0, "server3": 0}

        num_keys = 1000
        for i in range(num_keys):
            server = hash_ring.get_server(f"key_{i}")
            distribution[server] += 1

        # Each server should get roughly 1/3 of keys (±20%)
        expected = num_keys / 3
        for server, count in distribution.items():
            assert abs(count - expected) < expected * 0.2, \
                f"Server {server} got {count} keys, expected ~{expected}"

    def test_minimal_redistribution_on_add(self, hash_ring):
        """Test that adding server causes minimal key redistribution."""
        # Add initial servers
        hash_ring.add_server("server1")
        hash_ring.add_server("server2")

        # Map keys to servers
        num_keys = 1000
        original_mapping = {}
        for i in range(num_keys):
            key = f"key_{i}"
            original_mapping[key] = hash_ring.get_server(key)

        # Add new server
        hash_ring.add_server("server3")

        # Check how many keys moved
        moved = 0
        for key, original_server in original_mapping.items():
            new_server = hash_ring.get_server(key)
            if new_server != original_server:
                moved += 1

        # Should move roughly 1/3 of keys (going from 2 to 3 servers)
        # Allow some variance due to hashing randomness
        expected_moved = num_keys / 3
        assert abs(moved - expected_moved) < expected_moved * 0.3, \
            f"Moved {moved} keys, expected ~{expected_moved}"

    def test_get_servers_for_replication(self, hash_ring):
        """Test getting multiple servers for replication."""
        # Add servers
        for i in range(5):
            hash_ring.add_server(f"server{i}")

        # Get 3 replicas
        servers = hash_ring.get_servers_for_replication("my_key", replication_factor=3)

        assert len(servers) == 3
        assert len(set(servers)) == 3  # All unique
        assert all(s in hash_ring.servers for s in servers)

    def test_replication_factor_exceeds_servers(self, hash_ring):
        """Test replication when factor > number of servers."""
        # Add only 2 servers
        hash_ring.add_server("server1")
        hash_ring.add_server("server2")

        # Request 5 replicas
        servers = hash_ring.get_servers_for_replication("my_key", replication_factor=5)

        # Should only get 2 (all available servers)
        assert len(servers) == 2

    def test_replication_invalid_factor(self, hash_ring):
        """Test replication with invalid factor."""
        hash_ring.add_server("server1")

        with pytest.raises(ValueError, match="must be >= 1"):
            hash_ring.get_servers_for_replication("my_key", replication_factor=0)

    def test_get_distribution(self, hash_ring):
        """Test getting position distribution."""
        hash_ring.add_server("server1")
        hash_ring.add_server("server2")

        distribution = hash_ring.get_distribution()

        assert "server1" in distribution
        assert "server2" in distribution
        assert distribution["server1"] == 150
        assert distribution["server2"] == 150

    def test_get_stats(self, hash_ring):
        """Test getting hash ring statistics."""
        hash_ring.add_server("server1")
        hash_ring.add_server("server2")

        stats = hash_ring.get_stats()

        assert stats["num_servers"] == 2
        assert stats["num_virtual_nodes_per_server"] == 150
        assert stats["total_positions"] == 300
        assert stats["avg_positions_per_server"] == 150
        assert "distribution" in stats

    def test_clear(self, hash_ring):
        """Test clearing the hash ring."""
        hash_ring.add_server("server1")
        hash_ring.add_server("server2")

        hash_ring.clear()

        assert len(hash_ring.servers) == 0
        assert len(hash_ring.ring) == 0
        assert len(hash_ring.sorted_positions) == 0

    def test_len(self, hash_ring):
        """Test __len__ returns number of servers."""
        assert len(hash_ring) == 0

        hash_ring.add_server("server1")
        assert len(hash_ring) == 1

        hash_ring.add_server("server2")
        assert len(hash_ring) == 2

    def test_contains(self, hash_ring):
        """Test __contains__ checks server existence."""
        assert "server1" not in hash_ring

        hash_ring.add_server("server1")
        assert "server1" in hash_ring

    def test_repr(self, hash_ring):
        """Test string representation."""
        repr_str = repr(hash_ring)
        assert "ConsistentHash" in repr_str
        assert "servers=0" in repr_str


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
