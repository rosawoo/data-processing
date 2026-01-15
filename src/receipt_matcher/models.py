"""Pydantic models for receipt matching system."""

from pydantic import BaseModel, Field
from typing import Literal


class CardAcceptor(BaseModel):
    """Merchant information from the payment network."""
    mcc: str
    mid: str
    name: str
    country_code: str


class LineItem(BaseModel):
    """Individual item from receipt OCR."""
    item_date: str | None = None
    item_name: str | None = None
    item_quantity: float | None = None
    item_unit_price: float | None = None
    item_total_price: float | None = None


class ExtractedData(BaseModel):
    """OCR-extracted data from receipt."""
    merchant_name: str | None = None
    line_items: list[LineItem] | None = None
    total_amount: float | None = None
    tip: float | None = None


class Transaction(BaseModel):
    """Transaction webhook payload."""
    id: str
    timestamp: int
    amount: float
    currency: str
    original_currency: str
    original_amount: float
    card_token: str
    card_acceptor: CardAcceptor


class Receipt(BaseModel):
    """Receipt webhook payload."""
    id: str
    timestamp: int
    extracted_data: ExtractedData
    user_id: str


class Event(BaseModel):
    """Unified event wrapper for stream processing."""
    event_type: Literal["transaction", "receipt"]
    timestamp: int
    data: Transaction | Receipt


class MatchDetails(BaseModel):
    """Details about how a match was determined."""
    amount_match: bool
    amount_diff: float
    merchant_similarity: float
    time_diff_seconds: int
    card_token: str


class MatchResult(BaseModel):
    """Output format for a matched receipt-transaction pair."""
    receipt_id: str
    transaction_id: str
    match_timestamp: int
    match_score: float = Field(ge=0.0, le=1.0)
    match_details: MatchDetails
    # Full source data for verification
    receipt: "Receipt"
    transaction: "Transaction"
