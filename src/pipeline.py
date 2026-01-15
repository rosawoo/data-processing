"""
Main pipeline orchestrator for data processing workflows.

Combines loading, profiling, matching, and output generation
into reusable pipeline patterns.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import polars as pl
from loguru import logger

from .loader import DataLoader, DuckDBLoader
from .matcher import MatchRule, MatchType, RecordMatcher
from .profiler import DataProfiler, DatasetProfile


@dataclass
class PipelineConfig:
    """Configuration for a data processing pipeline."""

    name: str
    data_dir: Path = Path("data/raw")
    output_dir: Path = Path("data/output")
    log_level: str = "INFO"


@dataclass
class PipelineResult:
    """Result of a pipeline execution."""

    success: bool
    datasets_loaded: int
    records_processed: int
    matches_found: int
    output_files: list[Path] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    profiles: dict[str, DatasetProfile] = field(default_factory=dict)


class Pipeline:
    """
    Orchestrates data loading, transformation, and matching workflows.

    Example usage:
        pipeline = Pipeline("transaction_matching")
        pipeline.load("transactions.csv", "invoices.csv")
        pipeline.profile_all()
        pipeline.match("transactions", "invoices", on=["amount", "date"])
        result = pipeline.run()
    """

    def __init__(self, config: PipelineConfig | str):
        if isinstance(config, str):
            config = PipelineConfig(name=config)

        self.config = config
        self.loader = DataLoader(config.data_dir)
        self.profiler = DataProfiler()
        self.matcher = RecordMatcher()
        self.duckdb = DuckDBLoader()

        self.datasets: dict[str, pl.DataFrame | pl.LazyFrame] = {}
        self.profiles: dict[str, DatasetProfile] = {}
        self._steps: list[Callable] = []

        logger.info(f"Pipeline '{config.name}' initialized")

    def load(self, *file_paths: str | Path, lazy: bool = False) -> "Pipeline":
        """Load one or more data files."""
        for path in file_paths:
            name = Path(path).stem
            self.datasets[name] = self.loader.load(path, lazy=lazy)
            logger.info(f"Loaded dataset '{name}'")
        return self

    def load_from_dict(self, data: dict[str, list[dict]]) -> "Pipeline":
        """Load datasets from in-memory dictionaries (useful for testing)."""
        for name, records in data.items():
            self.datasets[name] = pl.DataFrame(records)
            logger.info(f"Loaded dataset '{name}' from memory ({len(records)} records)")
        return self

    def profile(self, dataset_name: str) -> DatasetProfile:
        """Profile a specific dataset."""
        if dataset_name not in self.datasets:
            raise ValueError(f"Dataset '{dataset_name}' not loaded")

        df = self.datasets[dataset_name]
        if isinstance(df, pl.LazyFrame):
            df = df.collect()

        profile = self.profiler.profile(df, name=dataset_name)
        self.profiles[dataset_name] = profile
        return profile

    def profile_all(self, display: bool = True) -> dict[str, DatasetProfile]:
        """Profile all loaded datasets."""
        for name in self.datasets:
            profile = self.profile(name)
            if display:
                self.profiler.display(profile)
        return self.profiles

    def find_relationships(self) -> list[dict[str, Any]]:
        """Analyze datasets to find potential join relationships."""
        if len(self.profiles) < 2:
            self.profile_all(display=False)

        candidates = self.profiler.find_join_candidates(list(self.profiles.values()))
        return candidates

    def exact_match(
        self,
        left_name: str,
        right_name: str,
        on: str | list[str],
        result_name: str | None = None,
    ) -> pl.DataFrame:
        """Perform exact matching between two datasets."""
        left_df = self._get_df(left_name)
        right_df = self._get_df(right_name)

        result = self.matcher.exact_match(left_df, right_df, on=on)

        if result_name:
            self.datasets[result_name] = result

        return result

    def fuzzy_match(
        self,
        left_name: str,
        right_name: str,
        left_col: str,
        right_col: str,
        threshold: float = 80,
        result_name: str | None = None,
    ) -> pl.DataFrame:
        """Perform fuzzy string matching between two datasets."""
        left_df = self._get_df(left_name)
        right_df = self._get_df(right_name)

        result = self.matcher.fuzzy_match(
            left_df, right_df, left_col, right_col, threshold=threshold
        )

        if result_name:
            self.datasets[result_name] = result

        return result

    def composite_match(
        self,
        left_name: str,
        right_name: str,
        rules: list[tuple],
        min_score: float = 0.8,
        result_name: str | None = None,
    ) -> pl.DataFrame:
        """
        Match using multiple rules with weighted scoring.

        Args:
            left_name: Name of left dataset
            right_name: Name of right dataset
            rules: List of tuples (left_col, right_col, match_type, weight)
            min_score: Minimum score threshold
            result_name: Optional name to store result

        Returns:
            DataFrame with matched records and scores
        """
        left_df = self._get_df(left_name)
        right_df = self._get_df(right_name)

        # Build matcher with rules
        matcher = RecordMatcher()
        for rule in rules:
            left_col, right_col = rule[0], rule[1]
            match_type = rule[2] if len(rule) > 2 else MatchType.EXACT
            weight = rule[3] if len(rule) > 3 else 1.0

            matcher.add_rule(left_col, right_col, match_type=match_type, weight=weight)

        result, summary = matcher.composite_match(left_df, right_df, min_score=min_score)

        logger.info(
            f"Composite match: {summary.matched_count} matches, "
            f"left coverage: {summary.match_rate_left:.1f}%, "
            f"right coverage: {summary.match_rate_right:.1f}%"
        )

        if result_name:
            self.datasets[result_name] = result

        return result

    def sql(self, query: str, result_name: str | None = None) -> pl.DataFrame:
        """
        Execute SQL query against loaded datasets.

        Datasets are available as tables with their dataset names.
        """
        # Register all datasets with DuckDB
        for name, df in self.datasets.items():
            if isinstance(df, pl.LazyFrame):
                df = df.collect()
            # Create temp table from Polars DataFrame
            self.duckdb.conn.register(name, df.to_arrow())

        result = self.duckdb.query(query)

        if result_name:
            self.datasets[result_name] = result

        return result

    def transform(
        self,
        dataset_name: str,
        func: Callable[[pl.DataFrame], pl.DataFrame],
    ) -> pl.DataFrame:
        """Apply a transformation function to a dataset."""
        df = self._get_df(dataset_name)
        result = func(df)
        self.datasets[dataset_name] = result
        return result

    def save(
        self,
        dataset_name: str,
        filename: str | None = None,
        format: str = "parquet",
    ) -> Path:
        """Save a dataset to the output directory."""
        df = self._get_df(dataset_name)
        filename = filename or f"{dataset_name}.{format}"
        output_path = self.config.output_dir / filename

        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format == "parquet":
            df.write_parquet(output_path)
        elif format == "csv":
            df.write_csv(output_path)
        elif format == "json":
            df.write_json(output_path)
        else:
            raise ValueError(f"Unsupported output format: {format}")

        logger.info(f"Saved {dataset_name} to {output_path}")
        return output_path

    def _get_df(self, name: str) -> pl.DataFrame:
        """Get a dataset as a DataFrame (collect if lazy)."""
        if name not in self.datasets:
            raise ValueError(f"Dataset '{name}' not found")

        df = self.datasets[name]
        if isinstance(df, pl.LazyFrame):
            df = df.collect()
            self.datasets[name] = df
        return df

    def summary(self) -> dict[str, Any]:
        """Get summary of current pipeline state."""
        return {
            "name": self.config.name,
            "datasets": list(self.datasets.keys()),
            "profiles": list(self.profiles.keys()),
            "dataset_sizes": {
                name: len(self._get_df(name)) for name in self.datasets
            },
        }
