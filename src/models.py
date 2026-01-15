"""
Pydantic models for data validation and schema definitions.

Use these to validate incoming data and define expected structures.
"""

from datetime import date, datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class BaseRecord(BaseModel):
    """Base class for all record types with common config."""

    model_config = ConfigDict(
        extra="allow",  # Allow extra fields in data
        str_strip_whitespace=True,
        validate_assignment=True,
    )


# Example financial record types - customize based on actual data


class Transaction(BaseRecord):
    """Financial transaction record."""

    transaction_id: str
    amount: Decimal
    currency: str = "USD"
    transaction_date: date | datetime
    description: str | None = None
    category: str | None = None
    account_id: str | None = None
    counterparty: str | None = None

    @field_validator("amount", mode="before")
    @classmethod
    def parse_amount(cls, v: Any) -> Decimal:
        if isinstance(v, str):
            # Handle currency symbols and commas
            v = v.replace("$", "").replace(",", "").strip()
        return Decimal(str(v))

    @field_validator("transaction_date", mode="before")
    @classmethod
    def parse_date(cls, v: Any) -> date | datetime:
        if isinstance(v, str):
            # Try common date formats
            for fmt in ["%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y-%m-%dT%H:%M:%S"]:
                try:
                    return datetime.strptime(v, fmt)
                except ValueError:
                    continue
        return v


class Account(BaseRecord):
    """Account/entity record."""

    account_id: str
    account_name: str
    account_type: str | None = None
    status: str = "active"
    created_date: date | None = None
    balance: Decimal | None = None


class Party(BaseRecord):
    """Counterparty/customer record."""

    party_id: str
    name: str
    party_type: str | None = None  # individual, company, etc.
    tax_id: str | None = None
    address: str | None = None
    city: str | None = None
    country: str | None = None
    email: str | None = None
    phone: str | None = None


class MatchedPair(BaseRecord):
    """Result of a record match between two sources."""

    source_a_id: str
    source_b_id: str
    match_score: float = Field(ge=0.0, le=1.0)
    match_type: str  # exact, fuzzy, composite
    matched_fields: list[str] = []
    confidence: str = "medium"  # low, medium, high

    @field_validator("confidence", mode="before")
    @classmethod
    def compute_confidence(cls, v: Any, info) -> str:
        if v:
            return v
        # Auto-compute from score if not provided
        score = info.data.get("match_score", 0)
        if score >= 0.95:
            return "high"
        elif score >= 0.85:
            return "medium"
        return "low"


# Schema validation helpers


def validate_records(data: list[dict], model: type[BaseRecord]) -> tuple[list, list]:
    """
    Validate a list of records against a Pydantic model.

    Returns:
        Tuple of (valid_records, validation_errors)
    """
    valid = []
    errors = []

    for i, record in enumerate(data):
        try:
            validated = model.model_validate(record)
            valid.append(validated)
        except Exception as e:
            errors.append({"index": i, "record": record, "error": str(e)})

    return valid, errors
