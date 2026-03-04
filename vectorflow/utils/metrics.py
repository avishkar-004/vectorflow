"""Performance metrics and monitoring utilities."""

import time
from contextlib import contextmanager
from typing import Dict, Optional
from dataclasses import dataclass, field
from vectorflow.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class MetricsCollector:
    """Collects and tracks performance metrics."""

    query_count: int = 0
    total_query_time: float = 0.0
    insert_count: int = 0
    total_insert_time: float = 0.0
    error_count: int = 0
    metrics_history: Dict[str, list] = field(default_factory=dict)

    def record_query(self, duration: float) -> None:
        """Record a query operation."""
        self.query_count += 1
        self.total_query_time += duration
        if "query_times" not in self.metrics_history:
            self.metrics_history["query_times"] = []
        self.metrics_history["query_times"].append(duration)

    def record_insert(self, duration: float) -> None:
        """Record an insert operation."""
        self.insert_count += 1
        self.total_insert_time += duration
        if "insert_times" not in self.metrics_history:
            self.metrics_history["insert_times"] = []
        self.metrics_history["insert_times"].append(duration)

    def record_error(self) -> None:
        """Record an error."""
        self.error_count += 1

    def get_avg_query_time(self) -> float:
        """Get average query time in seconds."""
        if self.query_count == 0:
            return 0.0
        return self.total_query_time / self.query_count

    def get_avg_insert_time(self) -> float:
        """Get average insert time in seconds."""
        if self.insert_count == 0:
            return 0.0
        return self.total_insert_time / self.insert_count

    def get_qps(self, time_window: Optional[float] = None) -> float:
        """
        Get queries per second.

        Args:
            time_window: Time window in seconds. If None, uses total time.

        Returns:
            Queries per second
        """
        if time_window:
            recent_queries = [
                1 for t in self.metrics_history.get("query_times", [])
                if t <= time_window
            ]
            return len(recent_queries) / time_window if time_window > 0 else 0.0
        return self.query_count / self.total_query_time if self.total_query_time > 0 else 0.0

    def get_summary(self) -> Dict:
        """Get a summary of all metrics."""
        return {
            "query_count": self.query_count,
            "avg_query_time_ms": self.get_avg_query_time() * 1000,
            "insert_count": self.insert_count,
            "avg_insert_time_ms": self.get_avg_insert_time() * 1000,
            "error_count": self.error_count,
            "qps": self.get_qps(),
        }

    def reset(self) -> None:
        """Reset all metrics."""
        self.query_count = 0
        self.total_query_time = 0.0
        self.insert_count = 0
        self.total_insert_time = 0.0
        self.error_count = 0
        self.metrics_history.clear()


# Global metrics collector
_metrics_collector: Optional[MetricsCollector] = None


def get_metrics_collector() -> MetricsCollector:
    """Get the global metrics collector instance."""
    global _metrics_collector
    if _metrics_collector is None:
        _metrics_collector = MetricsCollector()
    return _metrics_collector


@contextmanager
def timer(operation: str = "operation"):
    """
    Context manager for timing operations.

    Usage:
        with timer("search"):
            results = index.search(query)
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        duration = time.perf_counter() - start
        logger.debug(f"{operation} took {duration*1000:.2f}ms")
