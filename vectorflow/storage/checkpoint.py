"""
================================================================================
FILE: checkpoint.py
PURPOSE: Checkpointing System for Periodic State Persistence
================================================================================

This module implements checkpointing - periodically saving the complete state
of collections to disk and truncating the Write-Ahead Log (WAL).

WHAT IS CHECKPOINTING?
-----------------------
Checkpointing is the process of:
1. Pausing writes (or using copy-on-write)
2. Flushing all in-memory state to disk
3. Marking a point in WAL as "checkpoint"
4. Truncating WAL (removing old entries)
5. Resuming writes

REAL-WORLD ANALOGY:
-------------------
Think of checkpointing like saving a video game:
- Playing = normal operations with WAL
- Save game = checkpoint (save full state)
- Delete old saves = truncate WAL
- If crash, load from last save + replay recent moves (WAL)

WHY CHECKPOINT?
---------------
1. **Faster Recovery**: Don't replay entire WAL from beginning
2. **Smaller WAL**: Remove committed operations after flush
3. **Disk Space**: WAL doesn't grow unbounded
4. **Performance**: Flush batched writes efficiently

WITHOUT CHECKPOINTING:
----------------------
- WAL grows forever (GBs, TBs...)
- Recovery reads entire WAL (hours!)
- Disk fills up
- Performance degrades

WITH CHECKPOINTING:
-------------------
- WAL stays small (MB)
- Recovery is fast (seconds)
- Disk usage bounded
- Consistent performance

CHECKPOINT STRATEGIES:
----------------------

1. **Time-Based**: Every N minutes
   - Pros: Predictable, simple
   - Cons: May checkpoint too often or not often enough
   - Example: Every 5 minutes

2. **Size-Based**: When WAL exceeds size threshold
   - Pros: Disk-efficient
   - Cons: Variable timing
   - Example: When WAL > 1GB

3. **Operation-Based**: After N operations
   - Pros: Proportional to work
   - Cons: May be too frequent/infrequent
   - Example: Every 10,000 inserts

4. **Hybrid**: Combine above
   - Pros: Balances all concerns
   - Cons: More complex
   - Example: Every 5 min OR 1GB OR 10K ops

CHECKPOINT PROCESS:
-------------------
1. **Pause Writes** (using lock or copy-on-write)
   - Stop accepting new operations
   - Or use double-buffering

2. **Flush All Collections**
   - Save vector store to disk
   - Save indexes to disk
   - Save metadata to disk

3. **Log Checkpoint Marker**
   - Write to WAL: "CHECKPOINT at time T"
   - This marks safe recovery point

4. **Truncate WAL**
   - Keep only entries after checkpoint
   - Or start fresh WAL file

5. **Resume Writes**
   - Unlock and continue normal operations

CONSISTENCY GUARANTEES:
-----------------------
After checkpoint completes:
- All prior operations are on disk
- Recovery can start from checkpoint
- WAL only has recent operations

If crash during checkpoint:
- Old data is still on disk
- WAL has all operations since last checkpoint
- Recovery replays entire WAL (still safe!)

WRITE BLOCKING:
---------------
Naive approach: Block all writes during checkpoint
- Simple to implement
- Poor user experience (service unavailable)

Better approach: Copy-on-write / Double buffering
- Checkpoint works on snapshot
- Writes go to new buffer
- More complex but no downtime

Our approach (Phase 4):
- Brief lock during flush (1-5 seconds)
- Acceptable for learning project
- Production: Use copy-on-write

RECOVERY WITH CHECKPOINTS:
--------------------------
1. Find last checkpoint in WAL
2. Load state from checkpoint files
3. Replay only operations after checkpoint
4. Much faster than replaying entire history!

Example:
- Total operations: 1,000,000
- Last checkpoint: operation 990,000
- Recovery: Replay only 10,000 operations
- Speedup: 100x faster!

CHECKPOINT FILE STRUCTURE:
--------------------------
```
data/
├── collections/
│   └── my_collection/
│       ├── vectors.npy           # Vector data
│       ├── metadata.db           # SQLite metadata
│       ├── index.pkl             # Serialized index
│       └── checkpoint_manifest.json  # Checkpoint metadata
└── wal.log                       # Write-ahead log
```

CHECKPOINT MANIFEST:
--------------------
```json
{
  "checkpoint_id": "1234567890.123",
  "timestamp": "2024-01-15T10:30:00Z",
  "collections": {
    "my_collection": {
      "vector_count": 10000,
      "index_type": "hnsw",
      "files": [
        "vectors.npy",
        "metadata.db",
        "index.pkl"
      ]
    }
  },
  "wal_position": 1024000
}
```

INCREMENTAL CHECKPOINTING:
--------------------------
Advanced technique: Only save changed data
- Track which collections modified
- Only flush modified collections
- Faster but more complex

BACKGROUND CHECKPOINTING:
-------------------------
Run checkpoint in background thread/process:
- Snapshot current state
- Checkpoint snapshot while accepting new writes
- Merge changes when done

MONITORING:
-----------
Track checkpoint metrics:
- Checkpoint duration
- Checkpoint file sizes
- Time since last checkpoint
- WAL size growth rate

Alert if:
- Checkpoint takes too long (>5 minutes)
- WAL growing too fast
- Checkpoint failures

ERROR HANDLING:
---------------
If checkpoint fails:
- Keep old checkpoint
- Keep full WAL
- Log error
- Retry later

Never:
- Delete old checkpoint before new one succeeds
- Truncate WAL before flush completes
- Leave system in inconsistent state

TESTING CHECKPOINTS:
--------------------
1. Insert data
2. Checkpoint
3. Insert more data
4. Simulate crash
5. Recover
6. Verify all data present

PRODUCTION CONSIDERATIONS:
--------------------------
- Monitor checkpoint performance
- Alert on checkpoint failures
- Keep multiple checkpoint versions
- Archive old checkpoints (backups)
- Test recovery regularly
- Use SSDs for fast checkpointing

================================================================================
"""

import time
import json
import shutil
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime
import threading

from vectorflow.storage.wal import WriteAheadLog
from vectorflow.utils.logger import get_logger

logger = get_logger(__name__)


class Checkpoint:
    """
    Manages periodic checkpointing of vector database state.

    RESPONSIBILITIES:
    -----------------
    1. Schedule checkpoints (time/size based)
    2. Coordinate flushing all collections
    3. Truncate WAL after successful checkpoint
    4. Track checkpoint history
    5. Enable recovery from last checkpoint

    USAGE:
    ------
    ```python
    # Initialize
    checkpoint_mgr = Checkpoint(
        data_dir="/path/to/data",
        wal=wal_instance,
        interval_seconds=300  # Every 5 minutes
    )

    # Register collections to checkpoint
    checkpoint_mgr.register_collection("my_collection", collection_obj)

    # Start background checkpointing
    checkpoint_mgr.start_background_checkpointing()

    # Or manual checkpoint
    checkpoint_mgr.create_checkpoint()
    ```

    Attributes:
        data_dir: Root data directory
        wal: Write-Ahead Log instance
        collections: Dictionary of collections to checkpoint
        interval_seconds: Time between checkpoints
        max_wal_size_mb: Trigger checkpoint when WAL exceeds this
    """

    def __init__(
        self,
        data_dir: str,
        wal: WriteAheadLog,
        interval_seconds: int = 300,  # 5 minutes
        max_wal_size_mb: int = 1000,  # 1 GB
        keep_checkpoints: int = 3  # Keep last 3 checkpoints
    ):
        """
        Initialize checkpoint manager.

        Args:
            data_dir: Root directory for data
            wal: Write-Ahead Log instance
            interval_seconds: Minimum time between checkpoints
            max_wal_size_mb: Max WAL size before forcing checkpoint
            keep_checkpoints: Number of checkpoint versions to keep
        """
        self.data_dir = Path(data_dir)
        self.wal = wal
        self.interval_seconds = interval_seconds
        self.max_wal_size_mb = max_wal_size_mb
        self.keep_checkpoints = keep_checkpoints

        # Collections to checkpoint
        self.collections: Dict[str, Any] = {}

        # Checkpoint metadata
        self.checkpoint_dir = self.data_dir / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Last checkpoint time
        self.last_checkpoint_time = time.time()

        # Background thread
        self.background_thread: Optional[threading.Thread] = None
        self.running = False

        # Lock for thread-safe operations
        self.lock = threading.Lock()

        logger.info(
            f"Initialized Checkpoint manager "
            f"(interval={interval_seconds}s, max_wal={max_wal_size_mb}MB)"
        )

    def register_collection(self, name: str, collection: Any) -> None:
        """
        Register a collection for checkpointing.

        REGISTRATION:
        -------------
        Collections must be registered so checkpoint knows to save them.

        Args:
            name: Collection name
            collection: VectorCollection instance with save() method
        """
        with self.lock:
            self.collections[name] = collection
            logger.debug(f"Registered collection '{name}' for checkpointing")

    def unregister_collection(self, name: str) -> None:
        """
        Unregister a collection.

        Args:
            name: Collection name
        """
        with self.lock:
            if name in self.collections:
                del self.collections[name]
                logger.debug(f"Unregistered collection '{name}'")

    def should_checkpoint(self) -> bool:
        """
        Check if checkpoint should be triggered.

        TRIGGERS:
        ---------
        1. Time-based: Enough time passed since last checkpoint
        2. Size-based: WAL file too large

        Returns:
            True if checkpoint should happen
        """
        # Check time interval
        time_elapsed = time.time() - self.last_checkpoint_time
        time_trigger = time_elapsed >= self.interval_seconds

        # Check WAL size
        size_trigger = self.wal.get_size_mb() >= self.max_wal_size_mb

        if time_trigger:
            logger.debug(f"Time trigger: {time_elapsed:.1f}s >= {self.interval_seconds}s")
        if size_trigger:
            logger.debug(f"Size trigger: {self.wal.get_size_mb():.1f}MB >= {self.max_wal_size_mb}MB")

        return time_trigger or size_trigger

    def create_checkpoint(self, force: bool = False) -> Optional[str]:
        """
        Create a checkpoint.

        PROCESS:
        --------
        1. Check if checkpoint needed (unless force=True)
        2. Generate checkpoint ID
        3. Log checkpoint start in WAL
        4. Flush all collections to disk
        5. Create checkpoint manifest
        6. Truncate WAL
        7. Clean up old checkpoints

        Args:
            force: Force checkpoint even if not needed

        Returns:
            Checkpoint ID if created, None if skipped
        """
        # Check if needed
        if not force and not self.should_checkpoint():
            logger.debug("Checkpoint not needed yet")
            return None

        # Acquire lock (pause writes)
        with self.lock:
            checkpoint_id = f"checkpoint_{time.time():.6f}"
            start_time = time.time()

            logger.info(f"Starting checkpoint {checkpoint_id}")

            try:
                # Step 1: Log checkpoint start in WAL
                self.wal.log_checkpoint()

                # Step 2: Flush all collections
                collection_metadata = {}
                for name, collection in self.collections.items():
                    logger.debug(f"Flushing collection '{name}'")

                    # Call collection's save method
                    collection.save()

                    # Get collection stats for manifest
                    stats = collection.get_stats()
                    collection_metadata[name] = {
                        "vector_count": stats["vector_count"],
                        "index_type": stats["index_type"],
                        "dimension": stats["dimension"]
                    }

                # Step 3: Create checkpoint manifest
                manifest = {
                    "checkpoint_id": checkpoint_id,
                    "timestamp": datetime.now().isoformat(),
                    "unix_time": time.time(),
                    "collections": collection_metadata,
                    "wal_size_mb": self.wal.get_size_mb(),
                    "num_collections": len(self.collections)
                }

                # Save manifest
                manifest_path = self.checkpoint_dir / f"{checkpoint_id}.json"
                with open(manifest_path, 'w') as f:
                    json.dump(manifest, f, indent=2)

                logger.debug(f"Saved checkpoint manifest to {manifest_path}")

                # Step 4: Truncate WAL (all data now on disk)
                old_wal_size = self.wal.get_size_mb()
                self.wal.truncate()

                # Step 5: Update last checkpoint time
                self.last_checkpoint_time = time.time()

                # Step 6: Clean up old checkpoints
                self._cleanup_old_checkpoints()

                # Log success
                duration = time.time() - start_time
                logger.info(
                    f"Checkpoint {checkpoint_id} completed in {duration:.2f}s. "
                    f"Truncated WAL from {old_wal_size:.1f}MB to 0MB"
                )

                return checkpoint_id

            except Exception as e:
                logger.error(f"Checkpoint failed: {e}", exc_info=True)
                # Don't truncate WAL if checkpoint failed!
                return None

    def _cleanup_old_checkpoints(self) -> None:
        """
        Remove old checkpoint manifests.

        RETENTION:
        ----------
        Keep only the most recent N checkpoints.
        Older ones are deleted to save space.

        WHY KEEP MULTIPLE?
        ------------------
        - Redundancy in case latest is corrupted
        - Point-in-time recovery
        - Debugging

        WHY DELETE OLD?
        ---------------
        - Save disk space
        - Reduce clutter
        """
        # List all checkpoint manifests
        manifests = sorted(self.checkpoint_dir.glob("checkpoint_*.json"))

        # Keep only recent ones
        if len(manifests) > self.keep_checkpoints:
            old_manifests = manifests[:-self.keep_checkpoints]

            for manifest_path in old_manifests:
                logger.debug(f"Removing old checkpoint manifest: {manifest_path}")
                manifest_path.unlink()

            logger.info(
                f"Cleaned up {len(old_manifests)} old checkpoints, "
                f"keeping {self.keep_checkpoints} most recent"
            )

    def get_latest_checkpoint(self) -> Optional[Dict[str, Any]]:
        """
        Get metadata of the most recent checkpoint.

        USAGE:
        ------
        During recovery, find the latest checkpoint to load from.

        Returns:
            Checkpoint manifest dict, or None if no checkpoints exist
        """
        manifests = sorted(self.checkpoint_dir.glob("checkpoint_*.json"))

        if not manifests:
            return None

        # Load latest manifest
        latest_manifest_path = manifests[-1]
        with open(latest_manifest_path, 'r') as f:
            manifest = json.load(f)

        logger.debug(f"Latest checkpoint: {manifest['checkpoint_id']}")
        return manifest

    def list_checkpoints(self) -> List[Dict[str, Any]]:
        """
        List all available checkpoints.

        Returns:
            List of checkpoint manifests, sorted by time
        """
        manifests = []

        for manifest_path in sorted(self.checkpoint_dir.glob("checkpoint_*.json")):
            with open(manifest_path, 'r') as f:
                manifest = json.load(f)
                manifests.append(manifest)

        return manifests

    def start_background_checkpointing(self) -> None:
        """
        Start background thread for automatic checkpointing.

        BACKGROUND MODE:
        ----------------
        Checkpoint runs periodically in background thread.
        Non-blocking for normal operations.

        Thread checks every minute if checkpoint is needed.
        If yes, creates checkpoint.

        STOPPING:
        ---------
        Call stop_background_checkpointing() to stop thread.
        """
        if self.running:
            logger.warning("Background checkpointing already running")
            return

        self.running = True
        self.background_thread = threading.Thread(
            target=self._background_checkpoint_loop,
            daemon=True
        )
        self.background_thread.start()

        logger.info("Started background checkpointing thread")

    def stop_background_checkpointing(self) -> None:
        """Stop background checkpointing thread."""
        if not self.running:
            return

        self.running = False
        if self.background_thread:
            self.background_thread.join(timeout=10)

        logger.info("Stopped background checkpointing")

    def _background_checkpoint_loop(self) -> None:
        """
        Background thread loop.

        ALGORITHM:
        ----------
        while running:
            sleep(60 seconds)
            if should_checkpoint():
                create_checkpoint()
        """
        logger.debug("Background checkpoint loop started")

        while self.running:
            # Sleep for 1 minute (check interval)
            time.sleep(60)

            # Check if checkpoint needed
            if self.should_checkpoint():
                logger.debug("Background checkpoint triggered")
                self.create_checkpoint()

        logger.debug("Background checkpoint loop stopped")

    def get_stats(self) -> Dict[str, Any]:
        """
        Get checkpointing statistics.

        Returns:
            Dictionary with stats
        """
        checkpoints = self.list_checkpoints()

        return {
            "num_checkpoints": len(checkpoints),
            "latest_checkpoint": checkpoints[-1]["checkpoint_id"] if checkpoints else None,
            "last_checkpoint_time": self.last_checkpoint_time,
            "time_since_last_checkpoint": time.time() - self.last_checkpoint_time,
            "wal_size_mb": self.wal.get_size_mb(),
            "should_checkpoint": self.should_checkpoint(),
            "background_running": self.running,
            "registered_collections": list(self.collections.keys())
        }

    def __repr__(self) -> str:
        """String representation."""
        stats = self.get_stats()
        return (
            f"Checkpoint(checkpoints={stats['num_checkpoints']}, "
            f"wal_size={stats['wal_size_mb']:.1f}MB, "
            f"background={stats['background_running']})"
        )
