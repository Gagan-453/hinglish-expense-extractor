"""Turn an Extraction (spans) into Expense records (exact values).

This is the deterministic half of the system. It is the same for every
extractor, so differences in end-to-end accuracy between extractors come
only from the extractors.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

from ..schema import Expense, ExtractedItem, Extraction
from .dates import resolve_date
from .numbers import UnparseableNumber, parse_number
from .split import my_share


@dataclass
class Resolution:
    expenses: list[Expense] = field(default_factory=list)
    # Items whose amount could not be parsed: shown to the user, never saved blindly.
    failed: list[tuple[ExtractedItem, str]] = field(default_factory=list)


def resolve(extraction: Extraction, ref_date: dt.date) -> Resolution:
    out = Resolution()
    if not extraction.is_expense:
        return out
    for item in extraction.items:
        try:
            amount = parse_number(item.amount)
        except UnparseableNumber as e:
            out.failed.append((item, f"amount_unresolved: {e}"))
            continue
        date, date_flags = resolve_date(item.date, ref_date)
        share, split_flags = my_share(amount, item.split)
        out.expenses.append(Expense(
            amount=amount, my_share=share, item=item.item, category=item.category,
            date=date, flags=date_flags + split_flags,
        ))
    return out


__all__ = ["Resolution", "resolve"]
