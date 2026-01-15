"""
Data loading utilities optimized for large datasets.

Uses Polars as the primary engine for performance, with fallbacks to pandas.
Supports: CSV, JSON, Parquet, Excel, and database connections via DuckDB.
"""

from pathlib import Path
from typing import Literal

import polars as pl
from loguru import logger


class DataLoader:
    """Unified data loader supporting multiple formats and large files."""

    SUPPORTED_FORMATS = {".csv", ".json", ".parquet", ".xlsx", ".xls"}

    def __init__(self, base_path: Path | str = "data/raw"):
        self.base_path = Path(base_path)

    def load(
        self,
        file_path: str | Path,
        format: str | None = None,
        lazy: bool = False,
        **kwargs,
    ) -> pl.DataFrame | pl.LazyFrame:
        """
        Load data from file into Polars DataFrame.

        Args:
            file_path: Path to data file (absolute or relative to base_path)
            format: File format override (auto-detected if None)
            lazy: If True, return LazyFrame for deferred execution (memory efficient)
            **kwargs: Format-specific arguments passed to reader

        Returns:
            Polars DataFrame or LazyFrame
        """
        path = self._resolve_path(file_path)
        fmt = format or path.suffix.lower()

        logger.info(f"Loading {path} (format={fmt}, lazy={lazy})")

        loader_map = {
            ".csv": self._load_csv,
            ".json": self._load_json,
            ".parquet": self._load_parquet,
            ".xlsx": self._load_excel,
            ".xls": self._load_excel,
        }

        if fmt not in loader_map:
            raise ValueError(f"Unsupported format: {fmt}. Supported: {self.SUPPORTED_FORMATS}")

        df = loader_map[fmt](path, lazy=lazy, **kwargs)
        logger.info(f"Loaded {df.shape if isinstance(df, pl.DataFrame) else 'lazy'} records")
        return df

    def load_multiple(
        self,
        file_paths: list[str | Path],
        lazy: bool = True,
    ) -> dict[str, pl.DataFrame | pl.LazyFrame]:
        """Load multiple files into a dictionary keyed by filename."""
        return {Path(p).stem: self.load(p, lazy=lazy) for p in file_paths}

    def scan_directory(
        self,
        pattern: str = "*",
        formats: set[str] | None = None,
    ) -> list[Path]:
        """Find all data files matching pattern in base_path."""
        formats = formats or self.SUPPORTED_FORMATS
        files = []
        for f in self.base_path.glob(pattern):
            if f.suffix.lower() in formats:
                files.append(f)
        return sorted(files)

    def _resolve_path(self, file_path: str | Path) -> Path:
        path = Path(file_path)
        if not path.is_absolute():
            path = self.base_path / path
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")
        return path

    def _load_csv(self, path: Path, lazy: bool = False, **kwargs) -> pl.DataFrame | pl.LazyFrame:
        """Load CSV with automatic type inference."""
        defaults = {
            "infer_schema_length": 10000,
            "ignore_errors": True,
            "truncate_ragged_lines": True,
        }
        defaults.update(kwargs)

        if lazy:
            return pl.scan_csv(path, **defaults)
        return pl.read_csv(path, **defaults)

    def _load_json(self, path: Path, lazy: bool = False, **kwargs) -> pl.DataFrame | pl.LazyFrame:
        """Load JSON (newline-delimited or array)."""
        if lazy:
            return pl.scan_ndjson(path, **kwargs)
        # Try newline-delimited first, then regular JSON
        try:
            return pl.read_ndjson(path, **kwargs)
        except Exception:
            return pl.read_json(path, **kwargs)

    def _load_parquet(
        self, path: Path, lazy: bool = False, **kwargs
    ) -> pl.DataFrame | pl.LazyFrame:
        """Load Parquet (optimal for large datasets)."""
        if lazy:
            return pl.scan_parquet(path, **kwargs)
        return pl.read_parquet(path, **kwargs)

    def _load_excel(self, path: Path, lazy: bool = False, **kwargs) -> pl.DataFrame:
        """Load Excel file (always eager, Excel doesn't support lazy)."""
        sheet = kwargs.pop("sheet_name", 0)
        df = pl.read_excel(path, sheet_name=sheet, **kwargs)
        if lazy:
            logger.warning("Excel files don't support lazy loading, returning eager DataFrame")
        return df


class DuckDBLoader:
    """SQL-based loader for complex queries and larger-than-memory datasets."""

    def __init__(self, db_path: str = ":memory:"):
        import duckdb

        self.conn = duckdb.connect(db_path)

    def query(self, sql: str) -> pl.DataFrame:
        """Execute SQL query and return Polars DataFrame."""
        return self.conn.execute(sql).pl()

    def register_file(self, name: str, file_path: str | Path) -> None:
        """Register a file as a virtual table for SQL queries."""
        path = Path(file_path)
        suffix = path.suffix.lower()

        if suffix == ".csv":
            self.conn.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM '{path}'")
        elif suffix == ".parquet":
            self.conn.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM '{path}'")
        elif suffix == ".json":
            self.conn.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM '{path}'")
        else:
            raise ValueError(f"Unsupported format for DuckDB: {suffix}")

        logger.info(f"Registered {path} as table '{name}'")

    def join_datasets(
        self,
        left_table: str,
        right_table: str,
        on: str | list[str],
        how: Literal["inner", "left", "right", "outer"] = "inner",
    ) -> pl.DataFrame:
        """Join two registered tables."""
        if isinstance(on, str):
            on = [on]
        join_cond = " AND ".join(f"l.{col} = r.{col}" for col in on)
        sql = f"""
            SELECT * FROM {left_table} l
            {how.upper()} JOIN {right_table} r ON {join_cond}
        """
        return self.query(sql)

    def close(self):
        self.conn.close()
