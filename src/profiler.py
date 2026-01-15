"""
Data profiling and exploration utilities.

Quickly understand dataset structure, quality, and statistics
before building relationship logic.
"""

from dataclasses import dataclass
from typing import Any

import polars as pl
from rich.console import Console
from rich.table import Table


@dataclass
class ColumnProfile:
    """Profile statistics for a single column."""

    name: str
    dtype: str
    null_count: int
    null_pct: float
    unique_count: int
    unique_pct: float
    sample_values: list[Any]
    min_value: Any = None
    max_value: Any = None
    mean_value: float | None = None


@dataclass
class DatasetProfile:
    """Complete profile for a dataset."""

    name: str
    row_count: int
    column_count: int
    columns: list[ColumnProfile]
    memory_mb: float
    potential_keys: list[str]  # Columns that could be join keys


class DataProfiler:
    """Fast profiling for understanding datasets before processing."""

    def __init__(self, sample_size: int = 5):
        self.sample_size = sample_size
        self.console = Console()

    def profile(
        self,
        df: pl.DataFrame | pl.LazyFrame,
        name: str = "dataset",
    ) -> DatasetProfile:
        """
        Generate comprehensive profile of a dataset.

        Args:
            df: Polars DataFrame or LazyFrame to profile
            name: Name for the dataset

        Returns:
            DatasetProfile with statistics and insights
        """
        # Materialize if lazy (sample first for efficiency)
        if isinstance(df, pl.LazyFrame):
            df = df.collect()

        row_count = len(df)
        columns = []
        potential_keys = []

        for col_name in df.columns:
            col = df[col_name]
            null_count = col.null_count()
            unique_count = col.n_unique()

            profile = ColumnProfile(
                name=col_name,
                dtype=str(col.dtype),
                null_count=null_count,
                null_pct=round(null_count / row_count * 100, 2) if row_count > 0 else 0,
                unique_count=unique_count,
                unique_pct=round(unique_count / row_count * 100, 2) if row_count > 0 else 0,
                sample_values=col.drop_nulls().head(self.sample_size).to_list(),
            )

            # Add numeric stats if applicable
            if col.dtype.is_numeric():
                profile.min_value = col.min()
                profile.max_value = col.max()
                profile.mean_value = col.mean()

            columns.append(profile)

            # Identify potential join keys (high uniqueness, low nulls)
            if profile.unique_pct > 90 and profile.null_pct < 5:
                potential_keys.append(col_name)

        return DatasetProfile(
            name=name,
            row_count=row_count,
            column_count=len(df.columns),
            columns=columns,
            memory_mb=round(df.estimated_size("mb"), 2),
            potential_keys=potential_keys,
        )

    def display(self, profile: DatasetProfile) -> None:
        """Pretty-print a dataset profile to console."""
        self.console.print(f"\n[bold blue]Dataset: {profile.name}[/bold blue]")
        self.console.print(
            f"Rows: {profile.row_count:,} | Columns: {profile.column_count} | "
            f"Memory: {profile.memory_mb} MB"
        )

        if profile.potential_keys:
            self.console.print(f"[green]Potential keys:[/green] {', '.join(profile.potential_keys)}")

        table = Table(show_header=True, header_style="bold")
        table.add_column("Column", style="cyan")
        table.add_column("Type")
        table.add_column("Nulls %", justify="right")
        table.add_column("Unique %", justify="right")
        table.add_column("Sample Values")

        for col in profile.columns:
            samples = str(col.sample_values[:3])[1:-1]  # Truncate for display
            if len(samples) > 40:
                samples = samples[:40] + "..."

            table.add_row(
                col.name,
                col.dtype,
                f"{col.null_pct}%",
                f"{col.unique_pct}%",
                samples,
            )

        self.console.print(table)

    def compare_schemas(
        self,
        profiles: list[DatasetProfile],
    ) -> dict[str, list[str]]:
        """
        Compare schemas across multiple datasets to find common columns.

        Returns dict mapping column names to list of datasets containing them.
        """
        column_map: dict[str, list[str]] = {}

        for profile in profiles:
            for col in profile.columns:
                if col.name not in column_map:
                    column_map[col.name] = []
                column_map[col.name].append(profile.name)

        return column_map

    def find_join_candidates(
        self,
        profiles: list[DatasetProfile],
    ) -> list[dict[str, Any]]:
        """
        Identify potential join keys between datasets.

        Returns list of join candidates with confidence scores.
        """
        column_map = self.compare_schemas(profiles)
        candidates = []

        # Find columns present in multiple datasets
        for col_name, datasets in column_map.items():
            if len(datasets) < 2:
                continue

            # Check if this column is a potential key in all datasets
            is_key_in_all = True
            for profile in profiles:
                if profile.name in datasets:
                    if col_name not in profile.potential_keys:
                        is_key_in_all = False
                        break

            candidates.append({
                "column": col_name,
                "datasets": datasets,
                "is_likely_key": is_key_in_all,
                "confidence": "high" if is_key_in_all else "medium",
            })

        # Sort by confidence
        return sorted(candidates, key=lambda x: x["confidence"] == "high", reverse=True)

    def quick_stats(self, df: pl.DataFrame | pl.LazyFrame) -> dict[str, Any]:
        """Get quick summary statistics without full profiling."""
        if isinstance(df, pl.LazyFrame):
            df = df.collect()

        return {
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": df.columns,
            "dtypes": {col: str(df[col].dtype) for col in df.columns},
            "memory_mb": round(df.estimated_size("mb"), 2),
            "null_counts": {col: df[col].null_count() for col in df.columns},
        }
