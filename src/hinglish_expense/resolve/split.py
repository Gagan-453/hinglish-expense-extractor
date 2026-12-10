"""Compute my share of a split bill.

The model decides *who* is counted (``includes_me``); this module only does
arithmetic. "4 log, includes_me=True" -> amount / 4.
"teen dost, includes_me=False" -> amount / (3 + 1).
"aadha aadha" / "half half" -> amount / 2.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

from ..schema import Split
from .numbers import UnparseableNumber, parse_count
from .text import skeleton, tokens

_HALF = {skeleton(w) for w in "aadha adha half".split()}
PAISE = Decimal("0.01")


def my_share(amount: Decimal, split: Split | None) -> tuple[Decimal, list[str]]:
    if split is None:
        return amount, []
    if any(skeleton(t) in _HALF for t in tokens(split.people)):
        people = 2
    else:
        try:
            n = parse_count(split.people)
        except UnparseableNumber:
            return amount, ["split_unresolved"]
        people = n if split.includes_me else n + 1
    if people < 2:
        return amount, ["split_unresolved"]
    return (amount / people).quantize(PAISE, rounding=ROUND_HALF_UP), []
