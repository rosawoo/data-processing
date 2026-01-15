"""
Record matching and relationship discovery engine.

Supports exact matching, fuzzy matching, and composite key matching
for connecting records across multiple data sources.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import polars as pl
from loguru import logger
from rapidfuzz import fuzz, process


class MatchType(Enum):
    """Types of matching strategies."""

    EXACT = "exact"
    FUZZY = "fuzzy"
    PHONETIC = "phonetic"
    NUMERIC_TOLERANCE = "numeric_tolerance"
    DATE_RANGE = "date_range"


@dataclass
class MatchRule:
    """Configuration for a single matching rule."""

    left_col: str
    right_col: str
    match_type: MatchType = MatchType.EXACT
    weight: float = 1.0
    threshold: float = 0.8  # For fuzzy matching
    tolerance: float = 0.0  # For numeric tolerance


@dataclass
class MatchResult:
    """Result of a matching operation."""

    left_idx: int
    right_idx: int
    score: float
    matched_on: list[str]
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class MatchSummary:
    """Summary statistics for a matching run."""

    total_left: int
    total_right: int
    matched_count: int
    match_rate_left: float
    match_rate_right: float
    score_distribution: dict[str, int]


class RecordMatcher:
    """
    Engine for matching records across datasets.

    Supports multiple matching strategies and composite rules.
    """

    def __init__(self, rules: list[MatchRule] | None = None):
        self.rules = rules or []

    def add_rule(
        self,
        left_col: str,
        right_col: str,
        match_type: MatchType = MatchType.EXACT,
        weight: float = 1.0,
        threshold: float = 0.8,
        tolerance: float = 0.0,
    ) -> "RecordMatcher":
        """Add a matching rule (fluent interface)."""
        self.rules.append(
            MatchRule(
                left_col=left_col,
                right_col=right_col,
                match_type=match_type,
                weight=weight,
                threshold=threshold,
                tolerance=tolerance,
            )
        )
        return self

    def exact_match(
        self,
        left_df: pl.DataFrame,
        right_df: pl.DataFrame,
        on: str | list[str],
        how: str = "inner",
    ) -> pl.DataFrame:
        """
        Simple exact matching on one or more columns.

        Args:
            left_df: Left dataset
            right_df: Right dataset
            on: Column(s) to match on
            how: Join type (inner, left, right, outer)

        Returns:
            Joined DataFrame with matched records
        """
        if isinstance(on, str):
            on = [on]

        logger.info(f"Exact matching on columns: {on}")
        result = left_df.join(right_df, on=on, how=how, suffix="_right")
        logger.info(f"Matched {len(result)} records")
        return result

    def fuzzy_match(
        self,
        left_df: pl.DataFrame,
        right_df: pl.DataFrame,
        left_col: str,
        right_col: str,
        threshold: float = 80,
        scorer: Callable = fuzz.ratio,
        limit: int = 1,
    ) -> pl.DataFrame:
        """
        Fuzzy string matching between two columns.

        Args:
            left_df: Left dataset
            right_df: Right dataset
            left_col: Column from left dataset to match
            right_col: Column from right dataset to match
            threshold: Minimum similarity score (0-100)
            scorer: Scoring function from rapidfuzz
            limit: Max matches per left record

        Returns:
            DataFrame with matches and similarity scores
        """
        logger.info(f"Fuzzy matching {left_col} -> {right_col} (threshold={threshold})")

        # Build lookup from right dataset
        right_values = right_df[right_col].to_list()
        right_indices = list(range(len(right_df)))

        matches = []
        for left_idx, left_val in enumerate(left_df[left_col].to_list()):
            if left_val is None:
                continue

            # Find best matches
            results = process.extract(
                left_val,
                right_values,
                scorer=scorer,
                limit=limit,
                score_cutoff=threshold,
            )

            for match_val, score, right_list_idx in results:
                matches.append({
                    "left_idx": left_idx,
                    "right_idx": right_indices[right_list_idx],
                    "left_value": left_val,
                    "right_value": match_val,
                    "similarity_score": score,
                })

        if not matches:
            logger.warning("No fuzzy matches found above threshold")
            return pl.DataFrame()

        # Build result DataFrame
        match_df = pl.DataFrame(matches)
        logger.info(f"Found {len(match_df)} fuzzy matches")

        # Join back to get full records
        result = (
            match_df.join(
                left_df.with_row_index("left_idx"),
                on="left_idx",
            )
            .join(
                right_df.with_row_index("right_idx"),
                on="right_idx",
                suffix="_right",
            )
            .drop(["left_idx", "right_idx"])
        )

        return result

    def composite_match(
        self,
        left_df: pl.DataFrame,
        right_df: pl.DataFrame,
        min_score: float = 0.8,
    ) -> tuple[pl.DataFrame, MatchSummary]:
        """
        Match using multiple rules with weighted scoring.

        Uses all configured rules to compute composite match scores.

        Args:
            left_df: Left dataset
            right_df: Right dataset
            min_score: Minimum weighted score to consider a match

        Returns:
            Tuple of (matched DataFrame, MatchSummary)
        """
        if not self.rules:
            raise ValueError("No matching rules configured. Use add_rule() first.")

        logger.info(f"Composite matching with {len(self.rules)} rules")

        matches = []
        total_weight = sum(r.weight for r in self.rules)

        # Compare each pair (for large datasets, use blocking first)
        for left_idx in range(len(left_df)):
            left_row = left_df.row(left_idx, named=True)

            for right_idx in range(len(right_df)):
                right_row = right_df.row(right_idx, named=True)

                # Compute score for each rule
                weighted_score = 0.0
                matched_rules = []

                for rule in self.rules:
                    left_val = left_row.get(rule.left_col)
                    right_val = right_row.get(rule.right_col)

                    score = self._compute_rule_score(left_val, right_val, rule)

                    if score >= rule.threshold:
                        weighted_score += score * rule.weight
                        matched_rules.append(rule.left_col)

                # Normalize score
                final_score = weighted_score / total_weight if total_weight > 0 else 0

                if final_score >= min_score:
                    matches.append(
                        MatchResult(
                            left_idx=left_idx,
                            right_idx=right_idx,
                            score=final_score,
                            matched_on=matched_rules,
                        )
                    )

        # Build summary
        summary = MatchSummary(
            total_left=len(left_df),
            total_right=len(right_df),
            matched_count=len(matches),
            match_rate_left=len(set(m.left_idx for m in matches)) / len(left_df) * 100
            if left_df.height > 0
            else 0,
            match_rate_right=len(set(m.right_idx for m in matches)) / len(right_df) * 100
            if right_df.height > 0
            else 0,
            score_distribution=self._score_distribution(matches),
        )

        # Convert to DataFrame
        if matches:
            result_df = self._matches_to_dataframe(matches, left_df, right_df)
        else:
            result_df = pl.DataFrame()

        logger.info(f"Composite matching complete: {summary.matched_count} matches")
        return result_df, summary

    def blocking_match(
        self,
        left_df: pl.DataFrame,
        right_df: pl.DataFrame,
        blocking_col: str,
        match_rules: list[MatchRule] | None = None,
        min_score: float = 0.8,
    ) -> pl.DataFrame:
        """
        Efficient matching using blocking strategy.

        Only compares records that share the same blocking key value,
        dramatically reducing comparisons for large datasets.

        Args:
            left_df: Left dataset
            right_df: Right dataset
            blocking_col: Column to use for blocking (must exist in both)
            match_rules: Rules to apply within blocks
            min_score: Minimum score threshold

        Returns:
            DataFrame with matched records
        """
        rules = match_rules or self.rules
        if not rules:
            raise ValueError("No matching rules provided")

        logger.info(f"Blocking match on '{blocking_col}'")

        # Group by blocking column
        left_groups = left_df.group_by(blocking_col)
        right_groups = {
            key: group for key, group in right_df.group_by(blocking_col).iter()
        }

        all_matches = []
        blocks_processed = 0

        for (block_key,), left_block in left_groups:
            if block_key is None:
                continue

            right_block = right_groups.get((block_key,))
            if right_block is None:
                continue

            blocks_processed += 1

            # Match within block using composite scoring
            temp_matcher = RecordMatcher(rules)
            block_matches, _ = temp_matcher.composite_match(
                left_block, right_block, min_score=min_score
            )

            if len(block_matches) > 0:
                all_matches.append(block_matches)

        logger.info(f"Processed {blocks_processed} blocks")

        if all_matches:
            return pl.concat(all_matches)
        return pl.DataFrame()

    def _compute_rule_score(
        self,
        left_val: Any,
        right_val: Any,
        rule: MatchRule,
    ) -> float:
        """Compute match score for a single rule."""
        if left_val is None or right_val is None:
            return 0.0

        if rule.match_type == MatchType.EXACT:
            return 1.0 if left_val == right_val else 0.0

        elif rule.match_type == MatchType.FUZZY:
            if not isinstance(left_val, str) or not isinstance(right_val, str):
                return 1.0 if left_val == right_val else 0.0
            return fuzz.ratio(str(left_val), str(right_val)) / 100.0

        elif rule.match_type == MatchType.NUMERIC_TOLERANCE:
            try:
                diff = abs(float(left_val) - float(right_val))
                return 1.0 if diff <= rule.tolerance else 0.0
            except (ValueError, TypeError):
                return 0.0

        return 0.0

    def _score_distribution(self, matches: list[MatchResult]) -> dict[str, int]:
        """Compute score distribution buckets."""
        buckets = {"0.8-0.85": 0, "0.85-0.9": 0, "0.9-0.95": 0, "0.95-1.0": 0}
        for m in matches:
            if m.score < 0.85:
                buckets["0.8-0.85"] += 1
            elif m.score < 0.9:
                buckets["0.85-0.9"] += 1
            elif m.score < 0.95:
                buckets["0.9-0.95"] += 1
            else:
                buckets["0.95-1.0"] += 1
        return buckets

    def _matches_to_dataframe(
        self,
        matches: list[MatchResult],
        left_df: pl.DataFrame,
        right_df: pl.DataFrame,
    ) -> pl.DataFrame:
        """Convert match results to joined DataFrame."""
        match_data = [
            {"left_idx": m.left_idx, "right_idx": m.right_idx, "match_score": m.score}
            for m in matches
        ]
        match_df = pl.DataFrame(match_data)

        result = (
            match_df.join(left_df.with_row_index("left_idx"), on="left_idx")
            .join(right_df.with_row_index("right_idx"), on="right_idx", suffix="_right")
            .drop(["left_idx", "right_idx"])
            .sort("match_score", descending=True)
        )

        return result
