"""Grounding check: is every extracted span really in the message?

Because the model must *copy* spans (PLAN.md D1), any span that does not occur
in the input is a hallucination by definition. Used in three places:
  * evaluation — hallucination rate as a metric;
  * synthetic data — reject generated examples whose labels are not grounded;
  * the app — refuse to save an ungrounded record silently.
"""

from __future__ import annotations

import re

from .schema import Extraction

_WS = re.compile(r"\s+")


def _norm(s: str) -> str:
    return _WS.sub(" ", s.lower()).strip()


def is_grounded(span: str, text: str) -> bool:
    return bool(_norm(span)) and _norm(span) in _norm(text)


def ungrounded_spans(text: str, extraction: Extraction) -> list[str]:
    """Return 'field: span' for every span not found in ``text`` (case/space-insensitive)."""
    haystack = _norm(text)
    problems: list[str] = []
    for i, it in enumerate(extraction.items):
        spans = {"amount": it.amount, "item": it.item, "date": it.date,
                 "split.people": it.split.people if it.split else None}
        for name, span in spans.items():
            if span is not None and _norm(span) not in haystack:
                problems.append(f"items[{i}].{name}: {span!r}")
    return problems
