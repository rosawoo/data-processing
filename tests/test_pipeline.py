"""Tests for the data processing pipeline."""

import polars as pl
import pytest

from src.loader import DataLoader
from src.matcher import MatchType, RecordMatcher
from src.pipeline import Pipeline
from src.profiler import DataProfiler


class TestDataProfiler:
    """Tests for DataProfiler."""

    def test_profile_basic(self):
        df = pl.DataFrame({
            "id": [1, 2, 3, 4, 5],
            "name": ["Alice", "Bob", "Charlie", None, "Eve"],
            "amount": [100.0, 200.0, 150.0, 300.0, 250.0],
        })

        profiler = DataProfiler()
        profile = profiler.profile(df, name="test")

        assert profile.row_count == 5
        assert profile.column_count == 3
        assert len(profile.columns) == 3

        # Check null detection
        name_col = next(c for c in profile.columns if c.name == "name")
        assert name_col.null_count == 1
        assert name_col.null_pct == 20.0

    def test_find_potential_keys(self):
        df = pl.DataFrame({
            "id": [1, 2, 3, 4, 5],  # Unique, should be key
            "category": ["A", "A", "B", "B", "C"],  # Not unique
        })

        profiler = DataProfiler()
        profile = profiler.profile(df, name="test")

        assert "id" in profile.potential_keys
        assert "category" not in profile.potential_keys


class TestRecordMatcher:
    """Tests for RecordMatcher."""

    def test_exact_match(self):
        left = pl.DataFrame({
            "id": [1, 2, 3],
            "value": ["A", "B", "C"],
        })
        right = pl.DataFrame({
            "id": [2, 3, 4],
            "other": ["X", "Y", "Z"],
        })

        matcher = RecordMatcher()
        result = matcher.exact_match(left, right, on="id")

        assert len(result) == 2  # ids 2 and 3 match
        assert set(result["id"].to_list()) == {2, 3}

    def test_fuzzy_match(self):
        left = pl.DataFrame({
            "name": ["John Smith", "Jane Doe", "Bob Wilson"],
        })
        right = pl.DataFrame({
            "customer": ["Jon Smith", "Janet Doe", "Robert Wilson"],
        })

        matcher = RecordMatcher()
        result = matcher.fuzzy_match(
            left, right, "name", "customer", threshold=70
        )

        # Should find fuzzy matches
        assert len(result) >= 1

    def test_composite_match(self):
        left = pl.DataFrame({
            "name": ["John", "Jane"],
            "amount": [100.0, 200.0],
        })
        right = pl.DataFrame({
            "customer": ["John", "Janet"],
            "value": [100.0, 200.0],
        })

        matcher = RecordMatcher()
        matcher.add_rule("name", "customer", MatchType.FUZZY, weight=1.0)
        matcher.add_rule("amount", "value", MatchType.EXACT, weight=1.0)

        result, summary = matcher.composite_match(left, right, min_score=0.5)

        assert summary.total_left == 2
        assert summary.total_right == 2
        assert summary.matched_count >= 1


class TestPipeline:
    """Tests for Pipeline orchestrator."""

    def test_load_from_dict(self):
        pipeline = Pipeline("test")
        pipeline.load_from_dict({
            "users": [{"id": 1, "name": "Alice"}, {"id": 2, "name": "Bob"}],
            "orders": [{"order_id": 1, "user_id": 1}],
        })

        assert "users" in pipeline.datasets
        assert "orders" in pipeline.datasets
        assert len(pipeline.datasets["users"]) == 2

    def test_profile_all(self):
        pipeline = Pipeline("test")
        pipeline.load_from_dict({
            "data": [{"x": 1, "y": "a"}, {"x": 2, "y": "b"}],
        })

        profiles = pipeline.profile_all(display=False)

        assert "data" in profiles
        assert profiles["data"].row_count == 2

    def test_exact_match_via_pipeline(self):
        pipeline = Pipeline("test")
        pipeline.load_from_dict({
            "left": [{"key": 1, "a": "x"}, {"key": 2, "a": "y"}],
            "right": [{"key": 2, "b": "z"}, {"key": 3, "b": "w"}],
        })

        result = pipeline.exact_match("left", "right", on="key")

        assert len(result) == 1
        assert result["key"][0] == 2

    def test_sql_query(self):
        pipeline = Pipeline("test")
        pipeline.load_from_dict({
            "transactions": [
                {"id": 1, "amount": 100},
                {"id": 2, "amount": 200},
                {"id": 3, "amount": 150},
            ],
        })

        result = pipeline.sql("SELECT * FROM transactions WHERE amount > 120")

        assert len(result) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
