"""Data processing system for multi-source relationship discovery."""

from .loader import DataLoader, DuckDBLoader
from .profiler import DataProfiler
from .matcher import MatchType, RecordMatcher
from .pipeline import Pipeline

__all__ = [
    "DataLoader",
    "DuckDBLoader",
    "DataProfiler",
    "MatchType",
    "RecordMatcher",
    "Pipeline",
]
