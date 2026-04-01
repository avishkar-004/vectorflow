"""
Tests for Checkpoint functionality.
"""

import pytest
import tempfile
import os
import time
from pathlib import Path
from unittest.mock import Mock, MagicMock

from vectorflow.storage.checkpoint import Checkpoint
from vectorflow.storage.wal import WriteAheadLog


class TestCheckpoint:
    """Test Checkpoint functionality."""

    @pytest.fixture
    def temp_data_dir(self):
        """Create temporary data directory."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        # Cleanup
        import shutil
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

    @pytest.fixture
    def mock_wal(self, temp_data_dir):
        """Create mock WAL."""
        wal_path = os.path.join(temp_data_dir, "test_wal.log")
        wal = WriteAheadLog(wal_path, fsync=False, max_size_mb=100)
        yield wal
        wal.close()

    @pytest.fixture
    def checkpoint_manager(self, temp_data_dir, mock_wal):
        """Create checkpoint manager."""
        return Checkpoint(
            data_dir=temp_data_dir,
            wal=mock_wal,
            interval_seconds=60,
            max_wal_size_mb=10,
            keep_checkpoints=2
        )

    def test_initialization(self, checkpoint_manager, temp_data_dir):
        """Test checkpoint manager initialization."""
        assert checkpoint_manager.data_dir == Path(temp_data_dir)
        assert checkpoint_manager.interval_seconds == 60
        assert checkpoint_manager.max_wal_size_mb == 10
        assert len(checkpoint_manager.collections) == 0

    def test_register_collection(self, checkpoint_manager):
        """Test registering collections."""
        # Create mock collection
        mock_collection = Mock()
        mock_collection.save = Mock()
        mock_collection.get_stats = Mock(return_value={
            "vector_count": 100,
            "index_type": "hnsw",
            "dimension": 128
        })

        # Register
        checkpoint_manager.register_collection("test_coll", mock_collection)

        assert "test_coll" in checkpoint_manager.collections
        assert checkpoint_manager.collections["test_coll"] == mock_collection

    def test_unregister_collection(self, checkpoint_manager):
        """Test unregistering collections."""
        mock_collection = Mock()
        checkpoint_manager.register_collection("test_coll", mock_collection)

        checkpoint_manager.unregister_collection("test_coll")

        assert "test_coll" not in checkpoint_manager.collections

    def test_should_checkpoint_time_trigger(self, checkpoint_manager):
        """Test time-based checkpoint trigger."""
        # Initially shouldn't checkpoint (just initialized)
        assert not checkpoint_manager.should_checkpoint()

        # Set last checkpoint time to past
        checkpoint_manager.last_checkpoint_time = time.time() - 100

        # Now should checkpoint (>60 seconds elapsed)
        assert checkpoint_manager.should_checkpoint()

    def test_should_checkpoint_size_trigger(self, checkpoint_manager, mock_wal):
        """Test size-based checkpoint trigger."""
        # Add data to WAL to grow it
        for i in range(100):
            mock_wal.log_insert(
                f"coll{i}",
                [(f"v{i}", [float(j) for j in range(100)], {"x": "y" * 100})]
            )

        # Manually set max size small to trigger
        checkpoint_manager.max_wal_size_mb = 0.001  # 1KB

        # Should trigger due to size
        assert checkpoint_manager.should_checkpoint()

    def test_create_checkpoint(self, checkpoint_manager):
        """Test creating a checkpoint."""
        # Register mock collection
        mock_collection = Mock()
        mock_collection.save = Mock()
        mock_collection.get_stats = Mock(return_value={
            "vector_count": 100,
            "index_type": "hnsw",
            "dimension": 128
        })

        checkpoint_manager.register_collection("test_coll", mock_collection)

        # Force checkpoint
        checkpoint_id = checkpoint_manager.create_checkpoint(force=True)

        assert checkpoint_id is not None
        assert checkpoint_id.startswith("checkpoint_")

        # Verify collection was saved
        mock_collection.save.assert_called_once()

        # Verify manifest exists
        manifest = checkpoint_manager.get_latest_checkpoint()
        assert manifest is not None
        assert manifest["checkpoint_id"] == checkpoint_id
        assert "test_coll" in manifest["collections"]

    def test_get_latest_checkpoint(self, checkpoint_manager):
        """Test getting latest checkpoint."""
        # Initially no checkpoints
        assert checkpoint_manager.get_latest_checkpoint() is None

        # Create checkpoint
        mock_collection = Mock()
        mock_collection.save = Mock()
        mock_collection.get_stats = Mock(return_value={
            "vector_count": 50,
            "index_type": "flat",
            "dimension": 64
        })

        checkpoint_manager.register_collection("coll1", mock_collection)
        checkpoint_id = checkpoint_manager.create_checkpoint(force=True)

        # Get latest
        latest = checkpoint_manager.get_latest_checkpoint()
        assert latest is not None
        assert latest["checkpoint_id"] == checkpoint_id

    def test_list_checkpoints(self, checkpoint_manager):
        """Test listing all checkpoints."""
        # Initially empty
        assert len(checkpoint_manager.list_checkpoints()) == 0

        # Create multiple checkpoints
        mock_collection = Mock()
        mock_collection.save = Mock()
        mock_collection.get_stats = Mock(return_value={
            "vector_count": 10,
            "index_type": "flat",
            "dimension": 32
        })

        checkpoint_manager.register_collection("coll1", mock_collection)

        cp1 = checkpoint_manager.create_checkpoint(force=True)
        time.sleep(0.01)  # Small delay to ensure different timestamps
        cp2 = checkpoint_manager.create_checkpoint(force=True)

        checkpoints = checkpoint_manager.list_checkpoints()
        assert len(checkpoints) == 2
        assert checkpoints[0]["checkpoint_id"] == cp1
        assert checkpoints[1]["checkpoint_id"] == cp2

    def test_cleanup_old_checkpoints(self, checkpoint_manager):
        """Test cleanup of old checkpoints."""
        mock_collection = Mock()
        mock_collection.save = Mock()
        mock_collection.get_stats = Mock(return_value={
            "vector_count": 10,
            "index_type": "flat",
            "dimension": 32
        })

        checkpoint_manager.register_collection("coll1", mock_collection)

        # Create 3 checkpoints (keep_checkpoints=2)
        cp1 = checkpoint_manager.create_checkpoint(force=True)
        time.sleep(0.01)
        cp2 = checkpoint_manager.create_checkpoint(force=True)
        time.sleep(0.01)
        cp3 = checkpoint_manager.create_checkpoint(force=True)

        # Should only keep last 2
        checkpoints = checkpoint_manager.list_checkpoints()
        assert len(checkpoints) == 2
        assert checkpoints[0]["checkpoint_id"] == cp2
        assert checkpoints[1]["checkpoint_id"] == cp3

    def test_get_stats(self, checkpoint_manager):
        """Test getting checkpoint statistics."""
        stats = checkpoint_manager.get_stats()

        assert "num_checkpoints" in stats
        assert "wal_size_mb" in stats
        assert "should_checkpoint" in stats
        assert "background_running" in stats
        assert "registered_collections" in stats

        assert stats["num_checkpoints"] == 0
        assert stats["background_running"] is False

    def test_background_checkpointing(self, checkpoint_manager):
        """Test background checkpoint thread."""
        # Start background thread
        checkpoint_manager.start_background_checkpointing()
        assert checkpoint_manager.running is True

        # Stop
        checkpoint_manager.stop_background_checkpointing()
        assert checkpoint_manager.running is False

    def test_checkpoint_skipped_when_not_needed(self, checkpoint_manager):
        """Test that checkpoint is skipped when not needed."""
        result = checkpoint_manager.create_checkpoint(force=False)

        # Should be None (skipped)
        assert result is None

    def test_checkpoint_truncates_wal(self, checkpoint_manager, mock_wal):
        """Test that checkpoint truncates WAL."""
        # Add entries to WAL
        for i in range(10):
            mock_wal.log_insert(f"coll{i}", [(f"v{i}", [0.1], {})])

        initial_size = mock_wal.get_size_mb()
        assert initial_size > 0

        # Create checkpoint
        mock_collection = Mock()
        mock_collection.save = Mock()
        mock_collection.get_stats = Mock(return_value={
            "vector_count": 10,
            "index_type": "flat",
            "dimension": 32
        })

        checkpoint_manager.register_collection("coll1", mock_collection)
        checkpoint_manager.create_checkpoint(force=True)

        # WAL should be truncated
        assert mock_wal.get_size_mb() == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
