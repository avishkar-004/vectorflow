"""Tests for metadata storage."""

import pytest
import tempfile
from pathlib import Path

from vectorflow.storage.metadata_store import MetadataStore


class TestMetadataStoreBasics:
    """Test basic metadata store operations."""

    def test_initialization(self):
        """Test metadata store initialization."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "metadata.db"
            store = MetadataStore(str(db_path))

            assert store.db_path == db_path
            assert store.count() == 0

    def test_insert_metadata(self):
        """Test inserting metadata."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "metadata.db"
            store = MetadataStore(str(db_path))

            store.insert_metadata(
                internal_id=0,
                user_id="vec_0",
                metadata={"category": "test", "value": 42}
            )

            assert store.count() == 1

    def test_insert_duplicate_user_id(self):
        """Inserting duplicate user_id should raise error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "metadata.db"
            store = MetadataStore(str(db_path))

            store.insert_metadata(0, "vec_0", {})

            with pytest.raises(Exception):  # sqlite3.IntegrityError
                store.insert_metadata(1, "vec_0", {})

    def test_get_metadata_by_internal_id(self):
        """Test retrieving metadata by internal ID."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "metadata.db"
            store = MetadataStore(str(db_path))

            metadata = {"key": "value", "number": 123}
            store.insert_metadata(0, "vec_0", metadata)

            result = store.get_metadata(0)

            assert result is not None
            assert result['user_id'] == "vec_0"
            assert result['metadata'] == metadata

    def test_get_metadata_not_found(self):
        """Getting non-existent metadata should return None."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "metadata.db"
            store = MetadataStore(str(db_path))

            result = store.get_metadata(999)

            assert result is None

    def test_get_metadata_by_user_id(self):
        """Test retrieving metadata by user ID."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "metadata.db"
            store = MetadataStore(str(db_path))

            metadata = {"type": "document"}
            store.insert_metadata(42, "doc_1", metadata)

            result = store.get_metadata_by_user_id("doc_1")

            assert result is not None
            assert result['internal_id'] == 42
            assert result['metadata'] == metadata

    def test_get_internal_id(self):
        """Test getting internal ID from user ID."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "metadata.db"
            store = MetadataStore(str(db_path))

            store.insert_metadata(10, "my_vec", {})

            internal_id = store.get_internal_id("my_vec")

            assert internal_id == 10

    def test_get_user_id(self):
        """Test getting user ID from internal ID."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "metadata.db"
            store = MetadataStore(str(db_path))

            store.insert_metadata(5, "user_vec_5", {})

            user_id = store.get_user_id(5)

            assert user_id == "user_vec_5"


class TestMetadataStoreUpdate:
    """Test metadata update operations."""

    def test_update_metadata_merge(self):
        """Test updating metadata with merge."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "metadata.db"
            store = MetadataStore(str(db_path))

            store.insert_metadata(0, "vec_0", {"a": 1, "b": 2})

            updated = store.update_metadata(0, {"b": 3, "c": 4}, merge=True)

            assert updated is True
            result = store.get_metadata(0)
            assert result['metadata'] == {"a": 1, "b": 3, "c": 4}

    def test_update_metadata_replace(self):
        """Test updating metadata with replace."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "metadata.db"
            store = MetadataStore(str(db_path))

            store.insert_metadata(0, "vec_0", {"a": 1, "b": 2})

            updated = store.update_metadata(0, {"c": 3}, merge=False)

            assert updated is True
            result = store.get_metadata(0)
            assert result['metadata'] == {"c": 3}

    def test_update_nonexistent(self):
        """Updating non-existent metadata should return False."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "metadata.db"
            store = MetadataStore(str(db_path))

            updated = store.update_metadata(999, {"key": "value"})

            assert updated is False

    def test_delete_metadata(self):
        """Test deleting metadata."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "metadata.db"
            store = MetadataStore(str(db_path))

            store.insert_metadata(0, "vec_0", {})

            deleted = store.delete_metadata(0)

            assert deleted is True
            assert store.count() == 0
            assert store.get_metadata(0) is None

    def test_delete_nonexistent(self):
        """Deleting non-existent metadata should return False."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "metadata.db"
            store = MetadataStore(str(db_path))

            deleted = store.delete_metadata(999)

            assert deleted is False


class TestMetadataStoreBatch:
    """Test batch operations."""

    def test_batch_insert(self):
        """Test batch inserting metadata."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "metadata.db"
            store = MetadataStore(str(db_path))

            entries = [
                (0, "vec_0", {"type": "A"}),
                (1, "vec_1", {"type": "B"}),
                (2, "vec_2", {"type": "C"}),
            ]

            store.batch_insert_metadata(entries)

            assert store.count() == 3
            assert store.get_user_id(1) == "vec_1"


class TestMetadataStoreFilter:
    """Test filtering operations."""

    def test_filter_by_metadata(self):
        """Test filtering vectors by metadata."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "metadata.db"
            store = MetadataStore(str(db_path))

            store.insert_metadata(0, "vec_0", {"category": "A", "value": 10})
            store.insert_metadata(1, "vec_1", {"category": "B", "value": 20})
            store.insert_metadata(2, "vec_2", {"category": "A", "value": 30})

            # Filter by category
            results = store.filter_by_metadata({"category": "A"})

            assert len(results) == 2
            assert 0 in results
            assert 2 in results

    def test_filter_with_limit(self):
        """Test filtering with limit."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "metadata.db"
            store = MetadataStore(str(db_path))

            for i in range(10):
                store.insert_metadata(i, f"vec_{i}", {"type": "test"})

            results = store.filter_by_metadata({"type": "test"}, limit=5)

            assert len(results) == 5


class TestMetadataStoreStats:
    """Test statistics operations."""

    def test_get_all_metadata(self):
        """Test getting all metadata."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "metadata.db"
            store = MetadataStore(str(db_path))

            store.insert_metadata(0, "vec_0", {"a": 1})
            store.insert_metadata(1, "vec_1", {"b": 2})

            all_metadata = store.get_all_metadata()

            assert len(all_metadata) == 2

    def test_get_stats(self):
        """Test getting statistics."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "metadata.db"
            store = MetadataStore(str(db_path))

            store.insert_metadata(0, "vec_0", {"key": "value"})
            store.insert_metadata(1, "vec_1", None)

            stats = store.get_stats()

            assert stats['count'] == 2
            assert stats['with_metadata'] == 1
            assert 'db_size_mb' in stats


class TestMetadataStoreContextManager:
    """Test context manager functionality."""

    def test_context_manager(self):
        """Test using metadata store as context manager."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "metadata.db"

            with MetadataStore(str(db_path)) as store:
                store.insert_metadata(0, "vec_0", {})
                assert store.count() == 1

            # Connection should be closed after context


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
