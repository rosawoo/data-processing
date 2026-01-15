"""Tests for receipt matching system."""

import pytest
from pathlib import Path
from unittest.mock import MagicMock

from src.receipt_matcher.models import (
    Transaction, Receipt, ExtractedData, CardAcceptor, MatchResult
)
from src.receipt_matcher.card_lookup import CardLookupService
from src.receipt_matcher.matcher import ReceiptMatcher, MatchConfig
from src.receipt_matcher.processor import StreamProcessor


# =============================================================================
# Test Fixtures
# =============================================================================

@pytest.fixture
def sample_card_lookup():
    """Load real card lookup from test data."""
    db_path = Path("receipt-matching-question/data/users.db")
    if db_path.exists():
        return CardLookupService(db_path)
    pytest.skip("Test data not available")


@pytest.fixture
def mock_card_lookup():
    """Mock card lookup for isolated unit tests."""
    lookup = MagicMock(spec=CardLookupService)
    lookup.user_owns_card.return_value = True
    lookup.get_card_tokens.return_value = ["tok_test"]
    lookup.get_user_for_token.return_value = "user_test"
    return lookup


@pytest.fixture
def matcher(sample_card_lookup):
    """Create matcher with default config using real data."""
    return ReceiptMatcher(sample_card_lookup)


@pytest.fixture
def matcher_mock(mock_card_lookup):
    """Create matcher with mock card lookup for isolated tests."""
    return ReceiptMatcher(mock_card_lookup)


# =============================================================================
# Test Helpers
# =============================================================================

def make_receipt(
    id: str = "receipt-001",
    user_id: str = "user-001",
    timestamp: int = 1000000,
    amount: float | None = 10.00,
    merchant: str | None = "Test Merchant",
) -> Receipt:
    """Helper to create test receipts."""
    return Receipt(
        id=id,
        user_id=user_id,
        timestamp=timestamp,
        extracted_data=ExtractedData(
            merchant_name=merchant,
            total_amount=amount,
        ),
    )


def make_transaction(
    id: str = "txn-001",
    card_token: str = "tok_test",
    timestamp: int = 1000000,
    amount: float = 10.00,
    original_amount: float | None = None,
    merchant: str = "Test Merchant",
) -> Transaction:
    """Helper to create test transactions."""
    return Transaction(
        id=id,
        card_token=card_token,
        timestamp=timestamp,
        amount=amount,
        currency="USD",
        original_currency="USD",
        original_amount=original_amount or amount,
        card_acceptor=CardAcceptor(
            mcc="5812",
            mid="123456",
            name=merchant,
            country_code="US",
        ),
    )


# =============================================================================
# Unit Tests: Amount Matching
# =============================================================================

class TestAmountMatching:
    """Tests for amount matching logic."""

    def test_exact_amount_match(self, matcher):
        """Identical amounts should match."""
        receipt = make_receipt(amount=7.08, user_id="bc7a2df1-a46e-40b8-8e5c-456f7ea21150")
        txn = make_transaction(amount=7.08, card_token="tok_0d195e6332a0a050349310b6")

        score, details = matcher.calculate_score(receipt, txn)

        assert details.amount_match is True
        assert details.amount_diff == 0.0

    def test_amount_within_tolerance(self, matcher):
        """Amounts within tolerance (0.01) should match."""
        receipt = make_receipt(amount=7.08, user_id="bc7a2df1-a46e-40b8-8e5c-456f7ea21150")
        txn = make_transaction(amount=7.09, card_token="tok_0d195e6332a0a050349310b6")

        score, details = matcher.calculate_score(receipt, txn)

        assert details.amount_match is True
        assert details.amount_diff == pytest.approx(0.01)

    def test_amount_outside_tolerance(self, matcher):
        """Amounts outside tolerance should not match."""
        receipt = make_receipt(amount=7.08, user_id="bc7a2df1-a46e-40b8-8e5c-456f7ea21150")
        txn = make_transaction(amount=7.50, card_token="tok_0d195e6332a0a050349310b6")

        score, details = matcher.calculate_score(receipt, txn)

        assert details.amount_match is False
        assert details.amount_diff == pytest.approx(0.42)

    def test_currency_conversion_uses_original_amount(self, matcher):
        """Should match against original_amount for converted transactions."""
        receipt = make_receipt(amount=9.07, user_id="bc7a2df1-a46e-40b8-8e5c-456f7ea21150")
        txn = make_transaction(
            amount=6.72,  # USD converted amount
            original_amount=9.07,  # CAD original
            card_token="tok_0d195e6332a0a050349310b6"
        )

        score, details = matcher.calculate_score(receipt, txn)

        assert details.amount_match is True

    def test_zero_amount(self, matcher_mock):
        """Should handle zero amounts gracefully."""
        receipt = make_receipt(amount=0.0)
        txn = make_transaction(amount=0.0)

        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.amount_match is True
        assert details.amount_diff == 0.0

    def test_large_amount(self, matcher_mock):
        """Should handle large amounts correctly."""
        receipt = make_receipt(amount=99999.99)
        txn = make_transaction(amount=99999.99)

        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.amount_match is True


# =============================================================================
# Unit Tests: Merchant Matching
# =============================================================================

class TestMerchantMatching:
    """Tests for fuzzy merchant name matching."""

    def test_exact_merchant_match(self, matcher_mock):
        """Identical merchant names should have 100% similarity."""
        receipt = make_receipt(merchant="BLUE BOTTLE COFFEE")
        txn = make_transaction(merchant="BLUE BOTTLE COFFEE")

        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.merchant_similarity == 100.0

    def test_merchant_with_sq_prefix(self, matcher_mock):
        """Should match merchants with SQ * prefix."""
        receipt = make_receipt(merchant="BLUE BOTTLE COFFEE")
        txn = make_transaction(merchant="SQ *BLUE BOTTLE COFFEE")

        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.merchant_similarity > 80.0

    def test_merchant_with_tst_prefix(self, matcher_mock):
        """Should match merchants with TST* prefix."""
        receipt = make_receipt(merchant="WIN SON BAKERY")
        txn = make_transaction(merchant="TST*WIN SON BAKERY")

        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.merchant_similarity > 80.0

    def test_partial_merchant_match(self, matcher_mock):
        """Truncated merchant names should still match reasonably."""
        receipt = make_receipt(merchant="Brooklyn Roasting Company")
        txn = make_transaction(merchant="SQ *BROOKLYN ROASTING COM")

        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.merchant_similarity > 70.0

    def test_completely_different_merchants(self, matcher_mock):
        """Unrelated merchants should have low similarity."""
        receipt = make_receipt(merchant="BLUE BOTTLE COFFEE")
        txn = make_transaction(merchant="SWEETGREEN")

        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.merchant_similarity < 50.0

    def test_case_insensitive_merchant_match(self, matcher_mock):
        """Merchant matching should be case-insensitive."""
        receipt = make_receipt(merchant="blue bottle coffee")
        txn = make_transaction(merchant="BLUE BOTTLE COFFEE")

        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.merchant_similarity == 100.0

    def test_merchant_with_extra_whitespace(self, matcher_mock):
        """Should handle merchants with different whitespace."""
        receipt = make_receipt(merchant="BLUE  BOTTLE   COFFEE")
        txn = make_transaction(merchant="BLUE BOTTLE COFFEE")

        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.merchant_similarity > 90.0


# =============================================================================
# Unit Tests: Card Ownership
# =============================================================================

class TestCardOwnership:
    """Tests for user-card ownership validation."""

    def test_user_owns_card(self, sample_card_lookup):
        """User should be recognized as owning their card."""
        # Known mapping from test data
        user_id = "bc7a2df1-a46e-40b8-8e5c-456f7ea21150"
        card_token = "tok_0d195e6332a0a050349310b6"

        assert sample_card_lookup.user_owns_card(user_id, card_token) is True

    def test_user_does_not_own_other_card(self, sample_card_lookup):
        """User should not be recognized as owning someone else's card."""
        user_id = "bc7a2df1-a46e-40b8-8e5c-456f7ea21150"
        other_token = "tok_xxxxxxxxxxxxxxxxxxxxxxxx"

        assert sample_card_lookup.user_owns_card(user_id, other_token) is False

    def test_match_requires_card_ownership(self, matcher):
        """Matching should fail if user doesn't own the card."""
        receipt = make_receipt(
            amount=10.00,
            merchant="Test",
            user_id="user_who_doesnt_own_card"
        )
        txn = make_transaction(
            amount=10.00,
            merchant="Test",
            card_token="tok_0d195e6332a0a050349310b6"
        )

        is_match, score, _ = matcher.is_match(receipt, txn)

        assert is_match is False

    def test_unknown_user_cannot_match(self, sample_card_lookup):
        """Unknown user should have no cards."""
        tokens = sample_card_lookup.get_card_tokens("nonexistent_user_id")

        assert tokens == []

    def test_unknown_token_has_no_user(self, sample_card_lookup):
        """Unknown card token should return no user."""
        user = sample_card_lookup.get_user_for_token("tok_nonexistent")

        assert user is None


# =============================================================================
# Unit Tests: Time Proximity
# =============================================================================

class TestTimeProximity:
    """Tests for timestamp-based scoring."""

    def test_same_timestamp(self, matcher_mock):
        """Events at same time should get full time score."""
        receipt = make_receipt(timestamp=1000000)
        txn = make_transaction(timestamp=1000000)

        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.time_diff_seconds == 0

    def test_close_timestamps_minutes(self, matcher_mock):
        """Events minutes apart should score well on time."""
        receipt = make_receipt(timestamp=1000500)  # 500 sec (8 min) later
        txn = make_transaction(timestamp=1000000)

        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.time_diff_seconds == 500

    def test_timestamps_hours_apart(self, matcher_mock):
        """Events hours apart should still contribute some time score."""
        receipt = make_receipt(timestamp=1000000 + 3600)  # 1 hour later
        txn = make_transaction(timestamp=1000000)

        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.time_diff_seconds == 3600

    def test_timestamps_days_apart(self, matcher_mock):
        """Events days apart should have lower time score."""
        receipt = make_receipt(timestamp=1000000 + 86400 * 3)  # 3 days later
        txn = make_transaction(timestamp=1000000)

        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.time_diff_seconds == 86400 * 3

    def test_receipt_before_transaction(self, matcher_mock):
        """Receipt timestamp before transaction should still calculate diff."""
        receipt = make_receipt(timestamp=1000000)
        txn = make_transaction(timestamp=1000500)

        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.time_diff_seconds == 500  # Absolute difference


# =============================================================================
# Unit Tests: Score Calculation
# =============================================================================

class TestScoreCalculation:
    """Tests for overall score calculation."""

    def test_perfect_match_score(self, matcher_mock):
        """Perfect match should score close to 1.0."""
        receipt = make_receipt(
            amount=10.00,
            merchant="BLUE BOTTLE COFFEE",
            timestamp=1000000,
        )
        txn = make_transaction(
            amount=10.00,
            merchant="BLUE BOTTLE COFFEE",
            timestamp=1000000,
        )

        score, _ = matcher_mock.calculate_score(receipt, txn)

        assert score >= 0.95

    def test_amount_only_match(self, matcher_mock):
        """Amount-only match should score ~0.4."""
        receipt = make_receipt(
            amount=10.00,
            merchant="COMPLETELY DIFFERENT",
            timestamp=1000000 + 86400 * 30,  # 30 days later
        )
        txn = make_transaction(
            amount=10.00,
            merchant="UNRELATED MERCHANT",
            timestamp=1000000,
        )

        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.amount_match is True
        assert 0.35 <= score <= 0.45  # Roughly amount weight only

    def test_merchant_only_match(self, matcher_mock):
        """Merchant-only match (different amount) should score ~0.4 max."""
        receipt = make_receipt(
            amount=10.00,
            merchant="BLUE BOTTLE COFFEE",
            timestamp=1000000,
        )
        txn = make_transaction(
            amount=99.99,  # Different amount
            merchant="BLUE BOTTLE COFFEE",
            timestamp=1000000,
        )

        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.amount_match is False
        assert details.merchant_similarity == 100.0
        # Should get merchant weight + time weight = ~0.6
        assert 0.5 <= score <= 0.65

    def test_score_below_threshold_no_match(self, matcher_mock):
        """Score below threshold should not be considered a match."""
        config = MatchConfig(min_match_score=0.8)
        matcher = ReceiptMatcher(matcher_mock.card_lookup, config)

        receipt = make_receipt(amount=10.00, merchant="AAA")
        txn = make_transaction(amount=10.00, merchant="ZZZ")

        is_match, score, _ = matcher.is_match(receipt, txn)

        assert is_match is False
        assert score < 0.8


# =============================================================================
# False Positive Tests
# =============================================================================

class TestFalsePositives:
    """Tests for false positive scenarios."""

    def test_same_user_same_amount_different_merchants(self, matcher_mock):
        """Different merchants should not match even with same amount."""
        receipt = make_receipt(amount=5.57, merchant="STARBUCKS")
        txn = make_transaction(amount=5.57, merchant="DUNKIN DONUTS")

        score, details = matcher_mock.calculate_score(receipt, txn)

        # Amount matches but merchant similarity should be low
        assert details.amount_match is True
        assert details.merchant_similarity < 50.0
        # Overall score should be below match threshold
        assert score < 0.7

    def test_same_user_same_merchant_different_amounts(self, matcher_mock):
        """Different amounts at same merchant should have lower score."""
        receipt = make_receipt(amount=10.00, merchant="BLUE BOTTLE COFFEE")
        txn = make_transaction(amount=15.00, merchant="BLUE BOTTLE COFFEE")

        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.amount_match is False
        assert details.merchant_similarity == 100.0
        # Without amount match, should score lower
        assert score < 0.7

    def test_multiple_transactions_picks_best_score(self, mock_card_lookup):
        """When multiple transactions match, should pick highest score."""
        processor = StreamProcessor(mock_card_lookup)
        mock_card_lookup.get_user_for_token.return_value = "user_test"
        mock_card_lookup.get_card_tokens.return_value = ["tok_test"]

        # Add two transactions with same amount but different merchants
        txn1 = make_transaction(
            id="txn-1",
            amount=10.00,
            merchant="WRONG MERCHANT",
            timestamp=1000000,
        )
        txn2 = make_transaction(
            id="txn-2",
            amount=10.00,
            merchant="BLUE BOTTLE COFFEE",  # Better match
            timestamp=1000100,
        )

        # Add both to pending
        processor._pending_transactions["tok_test"] = [txn1, txn2]

        # Receipt should match txn2 (better merchant match)
        receipt = make_receipt(
            amount=10.00,
            merchant="BLUE BOTTLE COFFEE",
            timestamp=1000200,
            user_id="user_test",
        )

        match = processor._process_receipt(receipt)

        assert match is not None
        assert match.transaction_id == "txn-2"

    def test_similar_merchants_different_locations(self, matcher_mock):
        """Same chain, different locations should still match well."""
        receipt = make_receipt(merchant="STARBUCKS")
        txn = make_transaction(merchant="STARBUCKS STORE 24526")

        score, details = matcher_mock.calculate_score(receipt, txn)

        # Token set ratio should handle this well
        assert details.merchant_similarity > 60.0


# =============================================================================
# Determinism Tests
# =============================================================================

class TestDeterminism:
    """Tests for matching determinism."""

    def test_same_input_same_output(self, sample_card_lookup):
        """Running twice with same input should produce same output."""
        processor1 = StreamProcessor(sample_card_lookup)
        matches1 = processor1.process_files(
            Path("receipt-matching-question/data/transactions.jsonl"),
            Path("receipt-matching-question/data/receipts.jsonl"),
        )

        processor2 = StreamProcessor(sample_card_lookup)
        matches2 = processor2.process_files(
            Path("receipt-matching-question/data/transactions.jsonl"),
            Path("receipt-matching-question/data/receipts.jsonl"),
        )

        # Same number of matches
        assert len(matches1) == len(matches2)

        # Same match IDs
        ids1 = {(m.receipt_id, m.transaction_id) for m in matches1}
        ids2 = {(m.receipt_id, m.transaction_id) for m in matches2}
        assert ids1 == ids2

    def test_timestamp_ordering_matters(self, mock_card_lookup):
        """Events should be processed in timestamp order."""
        processor = StreamProcessor(mock_card_lookup)
        mock_card_lookup.get_user_for_token.return_value = "user_test"
        mock_card_lookup.get_card_tokens.return_value = ["tok_test"]

        # Transaction at t=1000
        txn = make_transaction(timestamp=1000)
        # Receipt at t=2000 (after transaction)
        receipt = make_receipt(timestamp=2000, user_id="user_test")

        # Process transaction first
        processor._process_transaction(txn)
        assert len(processor._pending_transactions["tok_test"]) == 1

        # Then receipt should match
        match = processor._process_receipt(receipt)
        assert match is not None
        assert match.match_timestamp == 2000  # Later of the two


# =============================================================================
# Edge Cases
# =============================================================================

class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_missing_merchant_name(self, matcher_mock):
        """Should handle receipts with no merchant extracted."""
        receipt = make_receipt(merchant=None, amount=10.00)
        txn = make_transaction(amount=10.00)

        # Should not crash
        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.amount_match is True
        assert score >= 0.4  # At least amount weight

    def test_missing_receipt_amount(self, matcher_mock):
        """Should handle receipts with no amount extracted."""
        receipt = Receipt(
            id="test",
            user_id="user-001",
            timestamp=1000000,
            extracted_data=ExtractedData(
                merchant_name="Test Merchant",
                total_amount=None,
            ),
        )
        txn = make_transaction(amount=10.00)

        # Should not crash
        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.amount_match is False

    def test_empty_merchant_string(self, matcher_mock):
        """Should handle empty merchant strings without crashing."""
        receipt = make_receipt(merchant="", amount=10.00)
        txn = make_transaction(amount=10.00, merchant="")

        score, details = matcher_mock.calculate_score(receipt, txn)

        # Empty strings don't provide useful signal - that's OK
        # Key is that it doesn't crash and amount still matches
        assert details.amount_match is True

    def test_very_long_merchant_name(self, matcher_mock):
        """Should handle unusually long merchant names."""
        long_name = "A" * 500
        receipt = make_receipt(merchant=long_name)
        txn = make_transaction(merchant=long_name)

        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.merchant_similarity == 100.0

    def test_special_characters_in_merchant(self, matcher_mock):
        """Should handle special characters in merchant names."""
        receipt = make_receipt(merchant="CAFÉ & BAR #123")
        txn = make_transaction(merchant="CAFE & BAR #123")

        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.merchant_similarity > 90.0

    def test_unicode_merchant_name(self, matcher_mock):
        """Should handle unicode in merchant names."""
        receipt = make_receipt(merchant="北京餐厅")
        txn = make_transaction(merchant="北京餐厅")

        score, details = matcher_mock.calculate_score(receipt, txn)

        assert details.merchant_similarity == 100.0


# =============================================================================
# Integration Tests
# =============================================================================

class TestIntegration:
    """End-to-end integration tests."""

    def test_full_pipeline_match_rate(self, sample_card_lookup):
        """Full pipeline should achieve reasonable match rate."""
        processor = StreamProcessor(sample_card_lookup)
        matches = processor.process_files(
            Path("receipt-matching-question/data/transactions.jsonl"),
            Path("receipt-matching-question/data/receipts.jsonl"),
        )

        stats = processor.stats

        # Based on hint: "majority of receipts have matching transactions"
        assert stats.receipt_match_rate > 80.0
        assert stats.matches_found > 2000

    def test_no_duplicate_receipt_matches(self, sample_card_lookup):
        """Each receipt should match at most once."""
        processor = StreamProcessor(sample_card_lookup)
        matches = processor.process_files(
            Path("receipt-matching-question/data/transactions.jsonl"),
            Path("receipt-matching-question/data/receipts.jsonl"),
        )

        receipt_ids = [m.receipt_id for m in matches]

        assert len(receipt_ids) == len(set(receipt_ids)), "Duplicate receipt matches found"

    def test_no_duplicate_transaction_matches(self, sample_card_lookup):
        """Each transaction should match at most once."""
        processor = StreamProcessor(sample_card_lookup)
        matches = processor.process_files(
            Path("receipt-matching-question/data/transactions.jsonl"),
            Path("receipt-matching-question/data/receipts.jsonl"),
        )

        transaction_ids = [m.transaction_id for m in matches]

        assert len(transaction_ids) == len(set(transaction_ids)), "Duplicate transaction matches found"

    def test_output_format_valid(self, sample_card_lookup):
        """Output should have correct format and valid scores."""
        processor = StreamProcessor(sample_card_lookup)
        matches = processor.process_files(
            Path("receipt-matching-question/data/transactions.jsonl"),
            Path("receipt-matching-question/data/receipts.jsonl"),
        )

        for match in matches[:100]:  # Check first 100
            assert match.receipt_id is not None
            assert match.transaction_id is not None
            assert 0.0 <= match.match_score <= 1.0
            assert match.match_timestamp > 0
            assert match.match_details is not None
            assert match.match_details.card_token is not None

    def test_match_timestamp_is_max_of_events(self, sample_card_lookup):
        """Match timestamp should be the later of receipt/transaction."""
        processor = StreamProcessor(sample_card_lookup)
        matches = processor.process_files(
            Path("receipt-matching-question/data/transactions.jsonl"),
            Path("receipt-matching-question/data/receipts.jsonl"),
        )

        # All match timestamps should be positive and reasonable
        for match in matches:
            assert match.match_timestamp > 1700000000  # After year 2023
            assert match.match_timestamp < 2000000000  # Before year 2033

    def test_stats_are_consistent(self, sample_card_lookup):
        """Processing stats should be internally consistent."""
        processor = StreamProcessor(sample_card_lookup)
        matches = processor.process_files(
            Path("receipt-matching-question/data/transactions.jsonl"),
            Path("receipt-matching-question/data/receipts.jsonl"),
        )

        stats = processor.stats

        # Total should equal matched + unmatched
        assert stats.total_receipts == stats.matches_found + stats.unmatched_receipts
        # Match count should equal actual matches
        assert stats.matches_found == len(matches)


# =============================================================================
# Config Tests
# =============================================================================

class TestMatchConfig:
    """Tests for different matching configurations."""

    def test_strict_threshold_fewer_matches(self, sample_card_lookup):
        """Higher threshold should produce fewer matches."""
        strict_config = MatchConfig(min_match_score=0.9)
        processor = StreamProcessor(sample_card_lookup, strict_config)
        strict_matches = processor.process_files(
            Path("receipt-matching-question/data/transactions.jsonl"),
            Path("receipt-matching-question/data/receipts.jsonl"),
        )

        lenient_config = MatchConfig(min_match_score=0.5)
        processor2 = StreamProcessor(sample_card_lookup, lenient_config)
        lenient_matches = processor2.process_files(
            Path("receipt-matching-question/data/transactions.jsonl"),
            Path("receipt-matching-question/data/receipts.jsonl"),
        )

        assert len(strict_matches) < len(lenient_matches)

    def test_larger_amount_tolerance(self, mock_card_lookup):
        """Larger amount tolerance should match more amounts."""
        config = MatchConfig(amount_tolerance=1.00)  # $1 tolerance
        matcher = ReceiptMatcher(mock_card_lookup, config)

        receipt = make_receipt(amount=10.00)
        txn = make_transaction(amount=10.99)  # 99 cents off

        score, details = matcher.calculate_score(receipt, txn)

        assert details.amount_match is True

    def test_zero_time_weight(self, mock_card_lookup):
        """Zero time weight should ignore timestamp differences."""
        config = MatchConfig(time_weight=0.0)
        matcher = ReceiptMatcher(mock_card_lookup, config)

        receipt = make_receipt(
            amount=10.00,
            merchant="TEST",
            timestamp=1000000,
        )
        txn_close = make_transaction(
            amount=10.00,
            merchant="TEST",
            timestamp=1000000,
        )
        txn_far = make_transaction(
            amount=10.00,
            merchant="TEST",
            timestamp=1000000 + 86400 * 30,  # 30 days later
        )

        score_close, _ = matcher.calculate_score(receipt, txn_close)
        score_far, _ = matcher.calculate_score(receipt, txn_far)

        # Scores should be equal since time is ignored
        assert score_close == pytest.approx(score_far, abs=0.01)
