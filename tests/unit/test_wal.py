"""
Tests for Write-Ahead Log (WAL) functionality.
"""

import pytest
import tempfile
import os
import time
from pathlib import Path

from vectorflow.storage.wal import (
    WriteAheadLog,
    WALEntry,
    OperationType,
    OperationStatus
)


class TestWALEntry:
    """Test WALEntry serialization/deserialization."""

    def test_entry_creation(self):
        """Test creating a WAL entry."""
        entry = WALEntry(
            op_id="test_123",
            op_type=OperationType.INSERT,
            collection_name="test_collection",
            data={"vectors": [[0.1, 0.2, 0.3]]},
            status=OperationStatus.PENDING,
            timestamp=time.time(),
            txn_id="txn_456"
        )

        assert entry.op_id == "test_123"
        assert entry.op_type == OperationType.INSERT
        assert entry.status == OperationStatus.PENDING

    def test_entry_serialization(self):
        """Test WAL entry to/from JSON."""
        entry = WALEntry(
            op_id="test_123",
            op_type=OperationType.INSERT,
            collection_name="test_collection",
            data={"key": "value"},
            status=OperationStatus.PENDING,
            timestamp=time.time()
        )

        # Serialize
        json_str = entry.to_json()
        assert isinstance(json_str, str)
        assert "test_123" in json_str

        # Deserialize
        restored = WALEntry.from_json(json_str)
        assert restored.op_id == entry.op_id
        assert restored.op_type == entry.op_type
        assert restored.collection_name == entry.collection_name


class TestWriteAheadLog:
    """Test WriteAheadLog functionality."""

    @pytest.fixture
    def temp_wal_path(self):
        """Create a temporary WAL file path."""
        temp_dir = tempfile.mkdtemp()
        wal_path = os.path.join(temp_dir, "test_wal.log")
        yield wal_path
        # Cleanup
        if os.path.exists(wal_path):
            os.remove(wal_path)
        os.rmdir(temp_dir)

    def test_wal_initialization(self, temp_wal_path):
        """Test WAL initialization."""
        wal = WriteAheadLog(temp_wal_path, fsync=False)

        assert wal.wal_path == Path(temp_wal_path)
        assert os.path.exists(temp_wal_path)
        assert wal.get_size_mb() == 0.0

        wal.close()

    def test_transaction_lifecycle(self, temp_wal_path):
        """Test begin/commit/abort transaction."""
        wal = WriteAheadLog(temp_wal_path, fsync=False)

        # Begin transaction
        txn_id = wal.begin_transaction()
        assert txn_id is not None
        assert wal.current_txn_id == txn_id

        # Commit
        wal.commit_transaction()
        assert wal.current_txn_id is None

        # Begin another
        txn_id2 = wal.begin_transaction()

        # Abort
        wal.abort_transaction()
        assert wal.current_txn_id is None

        wal.close()

    def test_log_insert(self, temp_wal_path):
        """Test logging insert operations."""
        wal = WriteAheadLog(temp_wal_path, fsync=False)

        vectors = [
            ("vec1", [0.1, 0.2, 0.3], {"category": "test"}),
            ("vec2", [0.4, 0.5, 0.6], {"category": "test"})
        ]

        op_id = wal.log_insert("test_collection", vectors)
        assert op_id is not None

        # Read back
        entries = wal.read_entries()
        assert len(entries) == 1
        assert entries[0].op_type == OperationType.INSERT
        assert entries[0].collection_name == "test_collection"

        wal.close()

    def test_log_delete(self, temp_wal_path):
        """Test logging delete operations."""
        wal = WriteAheadLog(temp_wal_path, fsync=False)

        vector_ids = ["vec1", "vec2", "vec3"]
        op_id = wal.log_delete("test_collection", vector_ids)

        assert op_id is not None

        entries = wal.read_entries()
        assert len(entries) == 1
        assert entries[0].op_type == OperationType.DELETE
        assert entries[0].data["vector_ids"] == vector_ids

        wal.close()

    def test_log_checkpoint(self, temp_wal_path):
        """Test logging checkpoint markers."""
        wal = WriteAheadLog(temp_wal_path, fsync=False)

        # Add some operations
        wal.log_insert("coll1", [("v1", [0.1], {})])
        wal.log_insert("coll2", [("v2", [0.2], {})])

        # Checkpoint
        checkpoint_id = wal.log_checkpoint()
        assert checkpoint_id is not None

        entries = wal.read_entries()
        checkpoint_entries = [e for e in entries if e.op_type == OperationType.CHECKPOINT]
        assert len(checkpoint_entries) == 1

        wal.close()

    def test_truncate(self, temp_wal_path):
        """Test WAL truncation."""
        wal = WriteAheadLog(temp_wal_path, fsync=False)

        # Add entries
        for i in range(10):
            wal.log_insert(f"coll{i}", [(f"v{i}", [0.1], {})])

        # Check size is non-zero
        assert wal.get_size_mb() > 0

        # Truncate
        wal.truncate()
        assert wal.get_size_mb() == 0.0

        # Verify empty
        entries = wal.read_entries()
        assert len(entries) == 0

        wal.close()

    def test_needs_checkpoint(self, temp_wal_path):
        """Test checkpoint trigger logic."""
        # Create WAL with small max size
        wal = WriteAheadLog(temp_wal_path, fsync=False, max_size_mb=0.001)  # 1KB

        # Initially doesn't need checkpoint
        assert not wal.needs_checkpoint()

        # Add many operations to grow WAL
        for i in range(100):
            wal.log_insert(
                f"collection{i}",
                [(f"vec{i}", [float(j) for j in range(100)], {"data": "x" * 100})]
            )

        # Should now need checkpoint
        assert wal.needs_checkpoint()

        wal.close()

    def test_transaction_with_operations(self, temp_wal_path):
        """Test transaction containing multiple operations."""
        wal = WriteAheadLog(temp_wal_path, fsync=False)

        # Begin transaction
        txn_id = wal.begin_transaction()

        # Add operations in transaction
        wal.log_insert("coll1", [("v1", [0.1], {})], txn_id=txn_id)
        wal.log_insert("coll1", [("v2", [0.2], {})], txn_id=txn_id)
        wal.log_delete("coll1", ["v3"], txn_id=txn_id)

        # Commit
        wal.commit_transaction(txn_id)

        # Read entries
        entries = wal.read_entries()

        # Should have: BEGIN, INSERT, INSERT, DELETE, COMMIT
        assert len(entries) == 5

        # Check all have same txn_id
        txn_entries = [e for e in entries if e.txn_id == txn_id]
        assert len(txn_entries) == 5

        # Check types
        types = [e.op_type for e in entries]
        assert OperationType.BEGIN_TXN in types
        assert OperationType.COMMIT_TXN in types

        wal.close()

    def test_context_manager(self, temp_wal_path):
        """Test WAL context manager."""
        with WriteAheadLog(temp_wal_path, fsync=False) as wal:
            wal.log_insert("test", [("v1", [0.1], {})])
            assert os.path.exists(temp_wal_path)

        # File should still exist after context exit
        assert os.path.exists(temp_wal_path)

    def test_corrupted_entry_handling(self, temp_wal_path):
        """Test handling of corrupted WAL entries."""
        wal = WriteAheadLog(temp_wal_path, fsync=False)

        # Add valid entry
        wal.log_insert("coll1", [("v1", [0.1], {})])

        # Manually add corrupted entry
        with open(temp_wal_path, 'a') as f:
            f.write("THIS IS CORRUPTED JSON\n")

        # Add another valid entry
        wal.log_insert("coll2", [("v2", [0.2], {})])

        # Read should skip corrupted entry
        entries = wal.read_entries()

        # Should have 2 valid entries (corrupted one skipped)
        assert len(entries) == 2
        assert all(e.op_type == OperationType.INSERT for e in entries)

        wal.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
