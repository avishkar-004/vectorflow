"""
Metadata storage using SQLite for structured data and filtering.

This module provides storage for vector metadata, enabling hybrid search
that combines vector similarity with structured filtering.
"""

import sqlite3
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from contextlib import contextmanager
from vectorflow.utils.logger import get_logger

logger = get_logger(__name__)


class MetadataStore:
    """
    SQLite-based storage for vector metadata.

    Features:
    - Fast metadata lookups by internal ID or user ID
    - JSON storage for flexible metadata schemas
    - Support for filtered queries
    - ACID transactions for data consistency
    - Indexing for common query patterns

    Schema:
        vectors table:
            - internal_id (INTEGER PRIMARY KEY): Internal vector ID
            - user_id (TEXT UNIQUE NOT NULL): User-provided ID
            - metadata (TEXT): JSON-encoded metadata
            - created_at (TIMESTAMP): Creation timestamp
            - updated_at (TIMESTAMP): Last update timestamp
    """

    def __init__(self, db_path: str, create_if_missing: bool = True):
        """
        Initialize metadata store.

        Args:
            db_path: Path to SQLite database file
            create_if_missing: Create database if it doesn't exist

        Raises:
            FileNotFoundError: If db_path doesn't exist and create_if_missing is False
        """
        self.db_path = Path(db_path)

        if not create_if_missing and not self.db_path.exists():
            raise FileNotFoundError(f"Database not found: {db_path}")

        # Create parent directory if needed
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Initialize connection
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row  # Enable column access by name

        # Create tables and indexes
        self._create_schema()

        logger.info(f"Initialized metadata store at {self.db_path}")

    def _create_schema(self) -> None:
        """Create database schema if it doesn't exist."""
        with self.transaction():
            # Main vectors table
            self.conn.execute('''
                CREATE TABLE IF NOT EXISTS vectors (
                    internal_id INTEGER PRIMARY KEY,
                    user_id TEXT UNIQUE NOT NULL,
                    metadata TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            # Index on user_id for fast lookups
            self.conn.execute('''
                CREATE INDEX IF NOT EXISTS idx_user_id ON vectors(user_id)
            ''')

            # Trigger to update updated_at timestamp
            self.conn.execute('''
                CREATE TRIGGER IF NOT EXISTS update_timestamp
                AFTER UPDATE ON vectors
                FOR EACH ROW
                BEGIN
                    UPDATE vectors SET updated_at = CURRENT_TIMESTAMP
                    WHERE internal_id = NEW.internal_id;
                END
            ''')

            logger.debug("Created database schema")

    @contextmanager
    def transaction(self):
        """
        Context manager for database transactions.

        Usage:
            with store.transaction():
                store.insert_metadata(...)
                store.update_metadata(...)
        """
        try:
            yield self.conn
            self.conn.commit()
        except Exception as e:
            self.conn.rollback()
            logger.error(f"Transaction failed: {e}")
            raise

    def insert_metadata(
        self,
        internal_id: int,
        user_id: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Insert metadata for a vector.

        Args:
            internal_id: Internal vector ID
            user_id: User-provided ID (must be unique)
            metadata: Optional metadata dictionary

        Raises:
            sqlite3.IntegrityError: If user_id already exists or internal_id conflicts
        """
        metadata_json = json.dumps(metadata) if metadata else None

        with self.transaction():
            self.conn.execute(
                '''
                INSERT INTO vectors (internal_id, user_id, metadata)
                VALUES (?, ?, ?)
                ''',
                (internal_id, user_id, metadata_json)
            )

        logger.debug(f"Inserted metadata for vector {internal_id} (user_id={user_id})")

    def batch_insert_metadata(
        self,
        entries: List[Tuple[int, str, Optional[Dict[str, Any]]]]
    ) -> None:
        """
        Insert multiple metadata entries at once.

        Args:
            entries: List of (internal_id, user_id, metadata) tuples

        Raises:
            sqlite3.IntegrityError: If any user_id already exists
        """
        data = [
            (internal_id, user_id, json.dumps(metadata) if metadata else None)
            for internal_id, user_id, metadata in entries
        ]

        with self.transaction():
            self.conn.executemany(
                '''
                INSERT INTO vectors (internal_id, user_id, metadata)
                VALUES (?, ?, ?)
                ''',
                data
            )

        logger.debug(f"Batch inserted {len(entries)} metadata entries")

    def get_metadata(self, internal_id: int) -> Optional[Dict[str, Any]]:
        """
        Get metadata by internal vector ID.

        Args:
            internal_id: Internal vector ID

        Returns:
            Dictionary with user_id, metadata, created_at, updated_at or None if not found
        """
        cursor = self.conn.execute(
            '''
            SELECT user_id, metadata, created_at, updated_at
            FROM vectors
            WHERE internal_id = ?
            ''',
            (internal_id,)
        )
        row = cursor.fetchone()

        if row:
            return {
                'user_id': row['user_id'],
                'metadata': json.loads(row['metadata']) if row['metadata'] else {},
                'created_at': row['created_at'],
                'updated_at': row['updated_at'],
            }

        return None

    def get_metadata_by_user_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        """
        Get metadata by user-provided ID.

        Args:
            user_id: User-provided ID

        Returns:
            Dictionary with internal_id, metadata, created_at, updated_at or None if not found
        """
        cursor = self.conn.execute(
            '''
            SELECT internal_id, metadata, created_at, updated_at
            FROM vectors
            WHERE user_id = ?
            ''',
            (user_id,)
        )
        row = cursor.fetchone()

        if row:
            return {
                'internal_id': row['internal_id'],
                'metadata': json.loads(row['metadata']) if row['metadata'] else {},
                'created_at': row['created_at'],
                'updated_at': row['updated_at'],
            }

        return None

    def get_internal_id(self, user_id: str) -> Optional[int]:
        """
        Get internal ID from user ID.

        Args:
            user_id: User-provided ID

        Returns:
            Internal vector ID or None if not found
        """
        cursor = self.conn.execute(
            'SELECT internal_id FROM vectors WHERE user_id = ?',
            (user_id,)
        )
        row = cursor.fetchone()
        return row['internal_id'] if row else None

    def get_user_id(self, internal_id: int) -> Optional[str]:
        """
        Get user ID from internal ID.

        Args:
            internal_id: Internal vector ID

        Returns:
            User-provided ID or None if not found
        """
        cursor = self.conn.execute(
            'SELECT user_id FROM vectors WHERE internal_id = ?',
            (internal_id,)
        )
        row = cursor.fetchone()
        return row['user_id'] if row else None

    def update_metadata(
        self,
        internal_id: int,
        metadata: Dict[str, Any],
        merge: bool = True
    ) -> bool:
        """
        Update metadata for a vector.

        Args:
            internal_id: Internal vector ID
            metadata: New metadata
            merge: If True, merge with existing metadata; if False, replace

        Returns:
            True if updated, False if not found
        """
        if merge:
            # Get existing metadata
            existing = self.get_metadata(internal_id)
            if existing:
                merged_metadata = existing['metadata'].copy()
                merged_metadata.update(metadata)
                metadata = merged_metadata
            else:
                return False

        metadata_json = json.dumps(metadata)

        with self.transaction():
            cursor = self.conn.execute(
                'UPDATE vectors SET metadata = ? WHERE internal_id = ?',
                (metadata_json, internal_id)
            )

        updated = cursor.rowcount > 0
        if updated:
            logger.debug(f"Updated metadata for vector {internal_id}")
        return updated

    def delete_metadata(self, internal_id: int) -> bool:
        """
        Delete metadata for a vector.

        Args:
            internal_id: Internal vector ID

        Returns:
            True if deleted, False if not found
        """
        with self.transaction():
            cursor = self.conn.execute(
                'DELETE FROM vectors WHERE internal_id = ?',
                (internal_id,)
            )

        deleted = cursor.rowcount > 0
        if deleted:
            logger.debug(f"Deleted metadata for vector {internal_id}")
        return deleted

    def filter_by_metadata(
        self,
        filters: Dict[str, Any],
        limit: Optional[int] = None
    ) -> List[int]:
        """
        Filter vectors by metadata fields.

        Note: This performs JSON extraction for each filter, which can be slow
        for large datasets. Consider creating custom indexes for frequently
        queried fields.

        Args:
            filters: Dictionary of metadata field filters (e.g., {"category": "tech"})
            limit: Maximum number of results

        Returns:
            List of internal vector IDs matching the filters
        """
        # Build WHERE clause for JSON field matching
        conditions = []
        params = []

        for key, value in filters.items():
            # Use json_extract for filtering
            conditions.append(f"json_extract(metadata, '$.{key}') = ?")
            params.append(json.dumps(value) if not isinstance(value, (str, int, float, bool, type(None))) else value)

        where_clause = " AND ".join(conditions) if conditions else "1=1"
        query = f"SELECT internal_id FROM vectors WHERE {where_clause}"

        if limit:
            query += f" LIMIT {limit}"

        cursor = self.conn.execute(query, params)
        return [row['internal_id'] for row in cursor.fetchall()]

    def get_all_metadata(
        self,
        offset: int = 0,
        limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Get all metadata entries with pagination support.

        Args:
            offset: Number of entries to skip (for pagination)
            limit: Maximum number of entries to return

        Returns:
            List of metadata dictionaries
        """
        query = "SELECT internal_id, user_id, metadata, created_at, updated_at FROM vectors"

        # Add pagination
        if limit:
            query += f" LIMIT {limit}"
        if offset > 0:
            query += f" OFFSET {offset}"

        cursor = self.conn.execute(query)

        results = []
        for row in cursor.fetchall():
            results.append({
                'internal_id': row['internal_id'],
                'user_id': row['user_id'],
                'metadata': json.loads(row['metadata']) if row['metadata'] else {},
                'created_at': row['created_at'],
                'updated_at': row['updated_at'],
            })

        return results

    def count(self) -> int:
        """
        Get total count of vectors with metadata.

        Returns:
            Number of vectors
        """
        cursor = self.conn.execute('SELECT COUNT(*) as count FROM vectors')
        return cursor.fetchone()['count']

    def vacuum(self) -> None:
        """Optimize database by reclaiming unused space."""
        self.conn.execute('VACUUM')
        logger.info("Vacuumed database")

    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the metadata store.

        Returns:
            Dictionary with statistics
        """
        cursor = self.conn.execute('''
            SELECT
                COUNT(*) as count,
                (SELECT COUNT(*) FROM vectors WHERE metadata IS NOT NULL) as with_metadata
            FROM vectors
        ''')
        row = cursor.fetchone()

        # Get database file size
        db_size = self.db_path.stat().st_size if self.db_path.exists() else 0

        return {
            'count': row['count'],
            'with_metadata': row['with_metadata'],
            'db_size_mb': db_size / (1024 ** 2),
            'db_path': str(self.db_path),
        }

    def close(self) -> None:
        """Close the database connection."""
        if self.conn:
            self.conn.close()
            logger.info("Closed metadata store connection")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()

    def __repr__(self) -> str:
        """String representation of the metadata store."""
        return f"MetadataStore(db_path={self.db_path}, count={self.count()})"
