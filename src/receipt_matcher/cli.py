"""Command-line interface for receipt matcher."""

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

from .card_lookup import CardLookupService
from .processor import StreamProcessor
from .matcher import MatchConfig


console = Console()


def main():
    parser = argparse.ArgumentParser(
        description="Match receipts to corporate card transactions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python -m receipt_matcher transactions.jsonl receipts.jsonl users.db -o matches.jsonl
        """,
    )

    parser.add_argument(
        "transactions",
        type=Path,
        help="Path to transactions JSONL file",
    )
    parser.add_argument(
        "receipts",
        type=Path,
        help="Path to receipts JSONL file",
    )
    parser.add_argument(
        "database",
        type=Path,
        help="Path to users SQLite database",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=Path("matches.jsonl"),
        help="Output file path (default: matches.jsonl)",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.7,
        help="Minimum match score threshold (default: 0.7)",
    )
    parser.add_argument(
        "--amount-tolerance",
        type=float,
        default=0.01,
        help="Amount matching tolerance in dollars (default: 0.01)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Show detailed output",
    )

    args = parser.parse_args()

    # Validate input files
    for path, name in [(args.transactions, "Transactions"), (args.receipts, "Receipts"), (args.database, "Database")]:
        if not path.exists():
            console.print(f"[red]Error:[/red] {name} file not found: {path}")
            sys.exit(1)

    # Configure matching
    config = MatchConfig(
        min_match_score=args.min_score,
        amount_tolerance=args.amount_tolerance,
    )

    console.print("\n[bold]Receipt Matcher[/bold]")
    console.print("─" * 40)

    # Load card lookup
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Loading user/card mappings...", total=None)
        card_lookup = CardLookupService(args.database)
        progress.update(task, completed=True)

    console.print(f"  Loaded {card_lookup.total_users} users, {card_lookup.total_cards} cards")

    # Process events
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Processing events...", total=None)
        processor = StreamProcessor(card_lookup, config)
        matches = processor.process_files(args.transactions, args.receipts)
        progress.update(task, completed=True)

    # Write output
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for match in matches:
            f.write(match.model_dump_json() + "\n")

    console.print(f"  Output written to: {args.output}")

    # Display summary
    stats = processor.stats
    console.print("\n[bold]Results[/bold]")
    console.print("─" * 40)

    table = Table(show_header=False, box=None)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")

    table.add_row("Transactions processed", str(stats.total_transactions))
    table.add_row("Receipts processed", str(stats.total_receipts))
    table.add_row("Matches found", f"[green]{stats.matches_found}[/green]")
    table.add_row("Receipt match rate", f"[green]{stats.receipt_match_rate:.1f}%[/green]")
    table.add_row("Unmatched receipts", str(stats.unmatched_receipts))
    table.add_row("Unmatched transactions", str(stats.unmatched_transactions))

    console.print(table)

    if args.verbose and matches:
        console.print("\n[bold]Sample Matches[/bold]")
        console.print("─" * 40)
        for match in matches[:5]:
            console.print(f"  Receipt {match.receipt_id[:8]}... → Txn {match.transaction_id[:8]}... (score: {match.match_score:.2f})")

    console.print()


if __name__ == "__main__":
    main()
