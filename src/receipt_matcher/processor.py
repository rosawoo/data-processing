"""Stream processor for real-time receipt matching simulation."""

import json
import heapq
from pathlib import Path
from dataclasses import dataclass, field
from collections import defaultdict

from .models import Transaction, Receipt, MatchResult, Event
from .matcher import ReceiptMatcher, MatchConfig
from .card_lookup import CardLookupService


@dataclass
class ProcessingStats:
    """Statistics from a processing run."""
    total_transactions: int = 0
    total_receipts: int = 0
    matches_found: int = 0
    unmatched_transactions: int = 0
    unmatched_receipts: int = 0

    @property
    def receipt_match_rate(self) -> float:
        if self.total_receipts == 0:
            return 0.0
        return (self.matches_found / self.total_receipts) * 100


@dataclass(order=True)
class PrioritizedEvent:
    """Event wrapper for priority queue ordering by timestamp."""
    timestamp: int
    event_type: str = field(compare=False)
    data: dict = field(compare=False)


class StreamProcessor:
    """
    Processes transaction and receipt events in timestamp order,
    simulating a real-time matching system.

    Architecture:
    - Events are merged into a single time-ordered stream
    - Pending receipts wait for matching transactions (and vice versa)
    - Matches are emitted when found with appropriate timestamp
    """

    def __init__(
        self,
        card_lookup: CardLookupService,
        match_config: MatchConfig | None = None,
    ):
        self.card_lookup = card_lookup
        self.matcher = ReceiptMatcher(card_lookup, match_config)

        # Pending items indexed by card_token for efficient lookup
        # receipts don't have card_token directly, so we index by user_id
        self._pending_receipts: dict[str, list[Receipt]] = defaultdict(list)
        self._pending_transactions: dict[str, list[Transaction]] = defaultdict(list)

        # Track matched IDs to avoid duplicates
        self._matched_receipt_ids: set[str] = set()
        self._matched_transaction_ids: set[str] = set()

        self.stats = ProcessingStats()

    def process_files(
        self,
        transactions_path: Path | str,
        receipts_path: Path | str,
    ) -> list[MatchResult]:
        """
        Process transaction and receipt files, returning matches.

        Events are processed in timestamp order to simulate real-time.
        """
        transactions_path = Path(transactions_path)
        receipts_path = Path(receipts_path)

        # Load and merge events into priority queue (min-heap by timestamp)
        event_queue: list[PrioritizedEvent] = []

        # Load transactions
        with open(transactions_path) as f:
            for line in f:
                data = json.loads(line)
                heapq.heappush(event_queue, PrioritizedEvent(
                    timestamp=data["timestamp"],
                    event_type="transaction",
                    data=data,
                ))
                self.stats.total_transactions += 1

        # Load receipts
        with open(receipts_path) as f:
            for line in f:
                data = json.loads(line)
                heapq.heappush(event_queue, PrioritizedEvent(
                    timestamp=data["timestamp"],
                    event_type="receipt",
                    data=data,
                ))
                self.stats.total_receipts += 1

        # Process events in timestamp order
        matches: list[MatchResult] = []

        while event_queue:
            event = heapq.heappop(event_queue)

            if event.event_type == "transaction":
                txn = Transaction(**event.data)
                match = self._process_transaction(txn)
                if match:
                    matches.append(match)
            else:
                receipt = Receipt(**event.data)
                match = self._process_receipt(receipt)
                if match:
                    matches.append(match)

        # Update final stats
        self.stats.unmatched_receipts = sum(
            len(receipts) for receipts in self._pending_receipts.values()
        )
        self.stats.unmatched_transactions = sum(
            len(txns) for txns in self._pending_transactions.values()
        )
        self.stats.matches_found = len(matches)

        return matches

    def _process_transaction(self, transaction: Transaction) -> MatchResult | None:
        """Process a new transaction event."""
        if transaction.id in self._matched_transaction_ids:
            return None

        # Find user who owns this card
        user_id = self.card_lookup.get_user_for_token(transaction.card_token)

        if user_id:
            # Check pending receipts from this user
            pending = self._pending_receipts.get(user_id, [])
            best_match = self._find_best_match_for_transaction(transaction, pending)

            if best_match:
                receipt, score, details = best_match
                # Remove matched receipt from pending
                self._pending_receipts[user_id].remove(receipt)
                self._matched_receipt_ids.add(receipt.id)
                self._matched_transaction_ids.add(transaction.id)

                return self.matcher.create_match_result(receipt, transaction, score, details)

        # No match found - add to pending
        self._pending_transactions[transaction.card_token].append(transaction)
        return None

    def _process_receipt(self, receipt: Receipt) -> MatchResult | None:
        """Process a new receipt event."""
        if receipt.id in self._matched_receipt_ids:
            return None

        # Get card tokens for this user
        card_tokens = self.card_lookup.get_card_tokens(receipt.user_id)

        # Check pending transactions for each of user's cards
        best_match = None
        best_score = 0.0

        for token in card_tokens:
            pending = self._pending_transactions.get(token, [])
            match = self._find_best_match_for_receipt(receipt, pending)

            if match:
                transaction, score, details = match
                if score > best_score:
                    best_match = (transaction, score, details, token)
                    best_score = score

        if best_match:
            transaction, score, details, token = best_match
            # Remove matched transaction from pending
            self._pending_transactions[token].remove(transaction)
            self._matched_receipt_ids.add(receipt.id)
            self._matched_transaction_ids.add(transaction.id)

            return self.matcher.create_match_result(receipt, transaction, score, details)

        # No match found - add to pending
        self._pending_receipts[receipt.user_id].append(receipt)
        return None

    def _find_best_match_for_transaction(
        self,
        transaction: Transaction,
        receipts: list[Receipt],
    ) -> tuple[Receipt, float, any] | None:
        """Find the best matching receipt for a transaction."""
        best_match = None
        best_score = 0.0

        for receipt in receipts:
            if receipt.id in self._matched_receipt_ids:
                continue

            is_match, score, details = self.matcher.is_match(receipt, transaction)
            if is_match and score > best_score:
                best_match = (receipt, score, details)
                best_score = score

        return best_match

    def _find_best_match_for_receipt(
        self,
        receipt: Receipt,
        transactions: list[Transaction],
    ) -> tuple[Transaction, float, any] | None:
        """Find the best matching transaction for a receipt."""
        best_match = None
        best_score = 0.0

        for transaction in transactions:
            if transaction.id in self._matched_transaction_ids:
                continue

            is_match, score, details = self.matcher.is_match(receipt, transaction)
            if is_match and score > best_score:
                best_match = (transaction, score, details)
                best_score = score

        return best_match
