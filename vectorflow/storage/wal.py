"""
Write-Ahead Log (WAL) for crash recovery and durability.

This module implements record types and entry serialization
for the write-ahead log system.
"""

import json
import time
from typing import Dict, Any, Optional
from enum import Enum
from dataclasses import dataclass, asdict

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
