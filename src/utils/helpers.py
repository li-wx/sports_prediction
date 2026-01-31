"""Utility helper functions for the NBA prediction project."""

import os
from pathlib import Path


def get_project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).parent.parent.parent


def ensure_dir(path: Path | str) -> Path:
    """Ensure a directory exists, create if it doesn't."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_data_dir() -> Path:
    """Get the data directory path."""
    return ensure_dir(get_project_root() / "data")


def get_raw_data_dir() -> Path:
    """Get the raw data directory path."""
    return ensure_dir(get_data_dir() / "raw")


def get_processed_data_dir() -> Path:
    """Get the processed data directory path."""
    return ensure_dir(get_data_dir() / "processed")


def get_models_dir() -> Path:
    """Get the models directory path."""
    return ensure_dir(get_project_root() / "models")
