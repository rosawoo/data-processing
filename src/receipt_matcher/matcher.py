"""Receipt-Transaction matching engine."""

from dataclasses import dataclass
from rapidfuzz import fuzz

from .models import Transaction, Receipt, MatchResult, MatchDetails
from .card_lookup import CardLookupService


@dataclass
class MatchConfig:
    """Configuration for matching thresholds."""
    # Minimum overall score to consider a match
    min_match_score: float = 0.7

    # Amount matching
    amount_tolerance: float = 0.01  # Allow 1 cent difference
    amount_weight: float = 0.4

    # Merchant name matching
    merchant_min_similarity: float = 50.0  # Minimum fuzzy score
    merchant_weight: float = 0.4

    # Time proximity
    max_time_diff_seconds: int = 86400 * 7  # 7 days
    time_weight: float = 0.2


class ReceiptMatcher:
    """
    Matches receipts to transactions using weighted scoring.

    Scoring criteria:
    - Amount match (40%): exact or within tolerance
    - Merchant similarity (40%): fuzzy string matching
    - Time proximity (20%): closer timestamps score higher
    """

    def __init__(self, card_lookup: CardLookupService, config: MatchConfig | None = None):
        self.card_lookup = card_lookup
        self.config = config or MatchConfig()

    def calculate_score(self, receipt: Receipt, transaction: Transaction) -> tuple[float, MatchDetails]:
        """
        Calculate match score between a receipt and transaction.

        Returns:
            Tuple of (score, match_details)
        """
        cfg = self.config
        score = 0.0

        # Get amounts
        receipt_amount = receipt.extracted_data.total_amount or 0.0
        # Try both amount and original_amount (for currency conversion cases)
        txn_amount = transaction.amount
        txn_original = transaction.original_amount

        # Amount match - check against both converted and original amount
        amount_diff = min(
            abs(receipt_amount - txn_amount),
            abs(receipt_amount - txn_original)
        )
        amount_match = amount_diff <= cfg.amount_tolerance
        if amount_match:
            score += cfg.amount_weight

        # Merchant name fuzzy match
        receipt_merchant = receipt.extracted_data.merchant_name or ""
        txn_merchant = transaction.card_acceptor.name

        # Clean up merchant names for comparison
        # Payment networks often prefix with "SQ *" etc.
        txn_merchant_clean = self._clean_merchant_name(txn_merchant)
        receipt_merchant_clean = self._clean_merchant_name(receipt_merchant)

        merchant_similarity = fuzz.token_set_ratio(
            receipt_merchant_clean.lower(),
            txn_merchant_clean.lower()
        )

        if merchant_similarity >= cfg.merchant_min_similarity:
            score += cfg.merchant_weight * (merchant_similarity / 100.0)

        # Time proximity
        time_diff = abs(receipt.timestamp - transaction.timestamp)
        if time_diff <= cfg.max_time_diff_seconds:
            # Linear decay: closer = higher score
            time_score = 1.0 - (time_diff / cfg.max_time_diff_seconds)
            score += cfg.time_weight * time_score

        details = MatchDetails(
            amount_match=amount_match,
            amount_diff=amount_diff,
            merchant_similarity=merchant_similarity,
            time_diff_seconds=time_diff,
            card_token=transaction.card_token,
        )

        return score, details

    def _clean_merchant_name(self, name: str) -> str:
        """Remove common prefixes and clean merchant names."""
        # Remove common payment processor prefixes
        prefixes = ["SQ *", "TST* ", "PAYPAL *", "STRIPE *"]
        cleaned = name
        for prefix in prefixes:
            if cleaned.upper().startswith(prefix):
                cleaned = cleaned[len(prefix):]
        return cleaned.strip()

    def is_match(self, receipt: Receipt, transaction: Transaction) -> tuple[bool, float, MatchDetails]:
        """
        Check if a receipt matches a transaction.

        Returns:
            Tuple of (is_match, score, details)
        """
        # First check: user must own the card
        if not self.card_lookup.user_owns_card(receipt.user_id, transaction.card_token):
            details = MatchDetails(
                amount_match=False,
                amount_diff=float('inf'),
                merchant_similarity=0.0,
                time_diff_seconds=0,
                card_token=transaction.card_token,
            )
            return False, 0.0, details

        score, details = self.calculate_score(receipt, transaction)
        return score >= self.config.min_match_score, score, details

    def create_match_result(
        self,
        receipt: Receipt,
        transaction: Transaction,
        score: float,
        details: MatchDetails,
    ) -> MatchResult:
        """Create a MatchResult for a confirmed match."""
        # Match timestamp is the later of the two events
        match_timestamp = max(receipt.timestamp, transaction.timestamp)

        return MatchResult(
            receipt_id=receipt.id,
            transaction_id=transaction.id,
            match_timestamp=match_timestamp,
            match_score=round(score, 4),
            match_details=details,
            receipt=receipt,
            transaction=transaction,
        )
