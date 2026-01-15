"""Card lookup service - maps users to their card tokens."""

import sqlite3
from pathlib import Path
from collections import defaultdict


class CardLookupService:
    """
    Service to lookup card tokens for users.

    Loads the user → card mapping from SQLite into memory for fast lookups.
    """

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self._user_to_tokens: dict[str, list[str]] = defaultdict(list)
        self._token_to_user: dict[str, str] = {}
        self._load_mappings()

    def _load_mappings(self) -> None:
        """Load all user-card mappings from SQLite."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Join through spend_allocation_mapping to get user_id → card_token
        cursor.execute('''
            SELECT sam.user_id, c.token
            FROM spend_allocation_mapping sam
            JOIN cards c ON sam.card_id = c.id
        ''')

        for user_id, card_token in cursor.fetchall():
            self._user_to_tokens[user_id].append(card_token)
            self._token_to_user[card_token] = user_id

        conn.close()

    def get_card_tokens(self, user_id: str) -> list[str]:
        """Get all card tokens associated with a user."""
        return self._user_to_tokens.get(user_id, [])

    def get_user_for_token(self, card_token: str) -> str | None:
        """Get the user_id that owns a card token."""
        return self._token_to_user.get(card_token)

    def user_owns_card(self, user_id: str, card_token: str) -> bool:
        """Check if a user owns a specific card token."""
        return card_token in self._user_to_tokens.get(user_id, [])

    @property
    def total_users(self) -> int:
        return len(self._user_to_tokens)

    @property
    def total_cards(self) -> int:
        return len(self._token_to_user)
