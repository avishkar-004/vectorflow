"""Configuration management for VectorFlow."""

from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings


class Config(BaseSettings):
    """Application configuration."""

    model_config = {
        "env_prefix": "VECTORFLOW_",
        "env_file": ".env",
        "case_sensitive": False,
    }

    # Server settings
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4

    # Storage settings
    data_dir: Path = Path("./data")
    max_vectors_per_collection: int = 10_000_000

    # Index settings
    hnsw_m: int = 16  # Max neighbors per node
    hnsw_ef_construction: int = 200  # Search width during construction
    hnsw_ef_search: int = 50  # Search width during query

    # Performance settings
    use_numba: bool = True
    enable_mmap: bool = True

    # API settings
    api_key: Optional[str] = None
    enable_auth: bool = False
    rate_limit_per_minute: int = 100

    # Logging
    log_level: str = "INFO"
    log_file: Optional[Path] = None

    # Distributed settings
    enable_sharding: bool = False
    num_shards: int = 1
    redis_url: Optional[str] = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Create data directory if it doesn't exist
        self.data_dir.mkdir(parents=True, exist_ok=True)


# Global config instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = Config()
    return _config


def set_config(config: Config) -> None:
    """Set the global configuration instance."""
    global _config
    _config = config
