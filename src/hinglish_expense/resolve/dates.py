"""Resolve date spans ("kal", "parso", "pichle somvar", "5 tareekh") to real dates.

Every message has a reference date ``ref`` (when it was sent). Expenses are
logged after they happen, so ambiguous words resolve to the PAST (PLAN.md D4):
"kal" = yesterday (it can also mean tomorrow in Hindi), "parso" = 2 days ago.

The resolver never guesses silently. It returns (date, flags):
  * ``approximate_date`` – vague spans like "pichle hafte" (last week);
  * ``date_unresolved``  – nothing matched; the date falls back to ``ref``.
"""

from __future__ import annotations

import calendar
import datetime as dt

from .numbers import UnparseableNumber, parse_number
from .text import skeleton, tokens


def _set(words: str) -> set[str]:
    return {skeleton(w) for w in words.split()}


def _map(entries: dict[int, str]) -> dict[str, int]:
    return {skeleton(w): v for v, ws in entries.items() for w in ws.split()}


# Words that carry no date information inside a date span.
FILLER = _set("ko ki ke ka se mein me pe par on the at wala wale vali wali "
              "raat rat subah subha shaam sham dopahar morning evening night afternoon "
              "date tareekh tarikh tarik th st nd rd")
DAYS_AGO = _map({0: "aaj aj today abhi", 1: "kal kl yesterday", 2: "parso parson",
                 3: "narso narson"})
PAST_MARKER = _set("pehle pahle pehele pahale ago back")
LAST = _set("pichle pichhle pichla pichli pichhale pichhala pichhali last previous")
THIS = _set("is iss this")
UNIT_DAYS = _map({1: "din day days", 7: "hafte hafta hafton week weeks"})
UNIT_MONTH = _set("mahine mahina mahino month months")
WEEKDAYS = _map({
    0: "somvar somwar monday mon", 1: "mangalvar mangal tuesday tue",
    2: "budhvar budhawar budh wednesday wed", 3: "guruvar veervar brihaspativar thursday thu",
    4: "shukravar shukra friday fri", 5: "shanivar shani saturday",
    6: "ravivar itvar itwaar raviwar sunday",
})
MONTHS = _map({
    1: "jan january", 2: "feb february", 3: "mar march", 4: "apr april", 5: "may",
    6: "jun june", 7: "jul july", 8: "aug august", 9: "sep sept september sitambar sitamber",
    10: "oct october octomber", 11: "nov november", 12: "dec december",
})


def _minus_months(ref: dt.date, n: int) -> dt.date:
    y, m = divmod(ref.year * 12 + (ref.month - 1) - n, 12)
    day = min(ref.day, calendar.monthrange(y, m + 1)[1])
    return dt.date(y, m + 1, day)


def _safe_date(y: int, m: int, d: int) -> dt.date | None:
    try:
        return dt.date(y, m, d)
    except ValueError:
        return None


def resolve_date(span: str | None, ref: dt.date) -> tuple[dt.date, list[str]]:
    if span is None or not span.strip():
        return ref, []

    raw = tokens(span)
    words = [skeleton(t) if not t[0].isdigit() else t for t in raw]
    words = [w for w in words if w not in FILLER]
    if not words:                                   # e.g. "raat ko" -> tonight
        return ref, []

    # 1. aaj / kal / parso / narso
    if len(words) == 1 and words[0] in DAYS_AGO:
        return ref - dt.timedelta(days=DAYS_AGO[words[0]]), []

    has_last = any(w in LAST for w in words)
    has_this = any(w in THIS for w in words)

    # 2. "3 din pehle", "do hafte pehle", "ek mahina pehle"
    if any(w in PAST_MARKER for w in words):
        unit_idx = next((i for i, w in enumerate(words) if w in UNIT_DAYS or w in UNIT_MONTH), None)
        if unit_idx is not None:
            num_words = words[:unit_idx]
            try:
                n = int(parse_number(" ".join(num_words))) if num_words else 1
            except UnparseableNumber:
                return ref, ["date_unresolved"]
            unit = words[unit_idx]
            if unit in UNIT_MONTH:
                return _minus_months(ref, n), []
            return ref - dt.timedelta(days=n * UNIT_DAYS[unit]), []

    # 3. weekday names: "somvar ko", "pichle friday"
    wd = next((WEEKDAYS[w] for w in words if w in WEEKDAYS), None)
    if wd is not None:
        back = (ref.weekday() - wd) % 7
        if back == 0 and has_last:
            back = 7                                # "pichle somvar" said on a Monday
        return ref - dt.timedelta(days=back), []

    # 4. vague periods: "pichle hafte", "last month", "is hafte"
    if has_last or has_this:
        if any(w in UNIT_DAYS and UNIT_DAYS[w] == 7 for w in words):
            return (ref - dt.timedelta(days=7) if has_last else ref), ["approximate_date"]
        if any(w in UNIT_MONTH for w in words):
            return (_minus_months(ref, 1) if has_last else ref), ["approximate_date"]

    # 5. explicit dates: "5", "5 tareekh", "5th", "5 dec", "dec 5", "5/12", "5/12/2026"
    nums = [int(w) for w in words if w.isdigit()]
    month = next((MONTHS[w] for w in words if w in MONTHS), None)
    others = [w for w in words if not w.isdigit() and w not in MONTHS]
    if nums and not others:
        if month is None and len(nums) >= 2:
            day, month = nums[0], nums[1]           # Indian order: DD/MM
            year = nums[2] if len(nums) >= 3 else None
            if year is not None and year < 100:
                year += 2000
        elif len(nums) == 1:
            day, year = nums[0], None
        else:
            return ref, ["date_unresolved"]

        if month is None:                           # day only: latest such day not in future
            d = _safe_date(ref.year, ref.month, day)
            if d is None or d > ref:
                prev = _minus_months(ref.replace(day=1), 1)
                d = _safe_date(prev.year, prev.month, day)
        elif year is None:                          # day + month: latest such date
            d = _safe_date(ref.year, month, day)
            if d is not None and d > ref:
                d = _safe_date(ref.year - 1, month, day)
        else:
            d = _safe_date(year, month, day)
        if d is not None:
            return d, ([] if d <= ref else ["future_date"])

    return ref, ["date_unresolved"]
