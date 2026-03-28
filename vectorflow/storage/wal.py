"""
Write-Ahead Log (WAL) for crash recovery and durability.

This module implements record types and entry serialization
for the write-ahead log system.
"""

import json
import time
import os
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from enum import Enum
from dataclasses import dataclass, asdict

import fcntl

from vectorflow.utils.logger import get_logger

logger = get_logger(__name__)


class OperationType(str, Enum):
    """Types of operations that can be logged in WAL."""
    INSERT = "INSERT"
    DELETE = "DELETE"
    UPDATE = "UPDATE"
    BEGIN_TXN = "BEGIN_TXN"
    COMMIT_TXN = "COMMIT_TXN"
    ABORT_TXN = "ABORT_TXN"
    CHECKPOINT = "CHECKPOINT"


class OperationStatus(str, Enum):
    """Status of WAL operation."""
    PENDING = "PENDING"
    COMMITTED = "COMMITTED"
    ABORTED = "ABORTED"


@dataclass
class WALEntry:
    """
    A single entry in the Write-Ahead Log.

    Attributes:
        op_id: Unique operation ID (timestamp-based)
        op_type: Type of operation
        collection_name: Which collection this affects
        data: Operation-specific data
        status: Current status of operation
        timestamp: When operation occurred
        txn_id: Transaction ID (for grouping operations)
    """
    op_id: str
    op_type: OperationType
    collection_name: str
    data: Dict[str, Any]
    status: OperationStatus
    timestamp: float
    txn_id: Optional[str] = None

    def to_json(self) -> str:
        """Serialize to JSON string for storage."""
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, json_str: str) -> 'WALEntry':
        """Deserialize from JSON string."""
        data = json.loads(json_str)
        data['op_type'] = OperationType(data['op_type'])
        data['status'] = OperationStatus(data['status'])
        return cls(**data)



class WriteAheadLog:
    """Write-Ahead Log for crash recovery and durability."""

    def __init__(self, wal_path: str, fsync: bool = True, max_size_mb: int = 1000):
        """
        Initialize Write-Ahead Log.

        Args:
            wal_path: Path to WAL file
            fsync: If True, force OS to write to disk
            max_size_mb: Maximum WAL size before requiring checkpoint
        """
        self.wal_path = Path(wal_path)
        self.fsync = fsync
        self.max_size_mb = max_size_mb
        self.wal_path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.wal_path, 'a+', buffering=1)
        self.current_txn_id: Optional[str] = None
        logger.info(f"Initialized WAL at {self.wal_path} (fsync={fsync})")

    def _generate_id(self) -> str:
        return f"{time.time():.6f}"

    def begin_transaction(self) -> str:
        """Begin a new transaction."""
        txn_id = self._generate_id()
        self.current_txn_id = txn_id
        entry = WALEntry(
            op_id=self._generate_id(), op_type=OperationType.BEGIN_TXN,
            collection_name="", data={"txn_id": txn_id},
            status=OperationStatus.PENDING, timestamp=time.time(), txn_id=txn_id
        )
        self._write_entry(entry)
        return txn_id

    def commit_transaction(self, txn_id: Optional[str] = None) -> None:
        """Commit a transaction."""
        if txn_id is None:
            txn_id = self.current_txn_id
        if txn_id is None:
            raise ValueError("No transaction to commit")
        entry = WALEntry(
            op_id=self._generate_id(), op_type=OperationType.COMMIT_TXN,
            collection_name="", data={"txn_id": txn_id},
            status=OperationStatus.COMMITTED, timestamp=time.time(), txn_id=txn_id
        )
        self._write_entry(entry)
        self.current_txn_id = None

    def abort_transaction(self, txn_id: Optional[str] = None) -> None:
        """Abort a transaction."""
        if txn_id is None:
            txn_id = self.current_txn_id
        if txn_id is None:
            raise ValueError("No transaction to abort")
        entry = WALEntry(
            op_id=self._generate_id(), op_type=OperationType.ABORT_TXN,
            collection_name="", data={"txn_id": txn_id},
            status=OperationStatus.ABORTED, timestamp=time.time(), txn_id=txn_id
        )
        self._write_entry(entry)
        self.current_txn_id = None

    def log_insert(self, collection_name: str, vectors, txn_id: Optional[str] = None) -> str:
        """Log vector insertion."""
        entry = WALEntry(
            op_id=self._generate_id(), op_type=OperationType.INSERT,
            collection_name=collection_name, data={"vectors": vectors},
            status=OperationStatus.PENDING, timestamp=time.time(),
            txn_id=txn_id or self.current_txn_id
        )
        self._write_entry(entry)
        return entry.op_id

    def log_delete(self, collection_name: str, vector_ids, txn_id: Optional[str] = None) -> str:
        """Log vector deletion."""
        entry = WALEntry(
            op_id=self._generate_id(), op_type=OperationType.DELETE,
            collection_name=collection_name, data={"vector_ids": vector_ids},
            status=OperationStatus.PENDING, timestamp=time.time(),
            txn_id=txn_id or self.current_txn_id
        )
        self._write_entry(entry)
        return entry.op_id

    def log_checkpoint(self) -> str:
        """Log checkpoint marker."""
        entry = WALEntry(
            op_id=self._generate_id(), op_type=OperationType.CHECKPOINT,
            collection_name="", data={"timestamp": time.time()},
            status=OperationStatus.COMMITTED, timestamp=time.time()
        )
        self._write_entry(entry)
        return entry.op_id

    def _write_entry(self, entry: WALEntry) -> None:
        """Write entry to WAL file with file locking and optional fsync."""
        try:
            fcntl.flock(self.file.fileno(), fcntl.LOCK_EX)
            json_str = entry.to_json()
            self.file.write(json_str + "\n")
            if self.fsync:
                self.file.flush()
                os.fsync(self.file.fileno())
        finally:
            fcntl.flock(self.file.fileno(), fcntl.LOCK_UN)

    def read_entries(self) -> list:
        """Read all entries from WAL."""
        entries = []
        with open(self.wal_path, "r") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = WALEntry.from_json(line)
                    entries.append(entry)
                except json.JSONDecodeError as e:
                    logger.warning(
                        f"Corrupted WAL entry at line {line_num}: invalid JSON. "
                        f"Skipping entry ({len(line)} bytes)."
                    )
                    continue
                except (KeyError, TypeError) as e:
                    logger.warning(
                        f"Malformed WAL entry at line {line_num}: {e}. "
                        f"Entry may have been partially written during crash."
                    )
                    continue
                except Exception as e:
                    logger.error(f"Unexpected error reading WAL line {line_num}: {e}. Skipping.")
                    continue
        return entries

    def truncate(self) -> None:
        """Truncate the WAL file."""
        self.file.close()
        self.file = open(self.wal_path, "w+", buffering=1)

    def get_size_mb(self) -> float:
        """Get WAL file size in MB."""
        if not self.wal_path.exists():
            return 0.0
        return self.wal_path.stat().st_size / (1024 * 1024)

    def needs_checkpoint(self) -> bool:
        """Check if WAL needs checkpoint."""
        return self.get_size_mb() >= self.max_size_mb

    def recover(self) -> list:
        """
        Recover uncommitted operations from WAL.

        Recovery process:
        1. Read all entries
        2. Group by transaction ID
        3. Find uncommitted transactions
        4. Return entries that need to be replayed
        """
        entries = self.read_entries()
        if not entries:
            return []

        # Group by transaction
        transactions = {}
        standalone_ops = []

        for entry in entries:
            if entry.txn_id:
                if entry.txn_id not in transactions:
                    transactions[entry.txn_id] = []
                transactions[entry.txn_id].append(entry)
            elif entry.op_type not in (OperationType.CHECKPOINT,):
                standalone_ops.append(entry)

        # Find committed and aborted transactions
        committed = set()
        aborted = set()
        for txn_id, txn_entries in transactions.items():
            for entry in txn_entries:
                if entry.op_type == OperationType.COMMIT_TXN:
                    committed.add(txn_id)
                elif entry.op_type == OperationType.ABORT_TXN:
                    aborted.add(txn_id)

        # Collect entries to replay (committed but not yet applied)
        replay_entries = []
        for txn_id, txn_entries in transactions.items():
            if txn_id in committed:
                for entry in txn_entries:
                    if entry.op_type in (OperationType.INSERT, OperationType.DELETE, OperationType.UPDATE):
                        replay_entries.append(entry)

        logger.info(f"Recovery: {len(replay_entries)} entries to replay from {len(committed)} committed transactions")
        return replay_entries

    def close(self) -> None:
        """Close WAL file."""
        if self.file:
            self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __repr__(self) -> str:
        return f"WriteAheadLog(path={self.wal_path}, size={self.get_size_mb():.2f}MB)"
