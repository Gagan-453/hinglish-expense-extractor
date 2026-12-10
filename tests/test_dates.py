import datetime as dt

import pytest

from hinglish_expense.resolve.dates import resolve_date

REF = dt.date(2026, 12, 10)  # a Thursday


@pytest.mark.parametrize("span, expected", [
    (None, REF), ("aaj", REF), ("raat ko", REF),
    ("kal", dt.date(2026, 12, 9)), ("kal raat", dt.date(2026, 12, 9)), ("yesterday", dt.date(2026, 12, 9)),
    ("parso", dt.date(2026, 12, 8)), ("parson shaam", dt.date(2026, 12, 8)),
    ("3 din pehle", dt.date(2026, 12, 7)), ("teen din pehle", dt.date(2026, 12, 7)),
    ("do hafte pehle", dt.date(2026, 11, 26)), ("ek mahina pehle", dt.date(2026, 11, 10)),
    ("2 days ago", dt.date(2026, 12, 8)),
    # weekdays: most recent occurrence, today counts unless "pichle"
    ("somvar ko", dt.date(2026, 12, 7)), ("monday", dt.date(2026, 12, 7)),
    ("guruvar", REF), ("pichle guruvar", dt.date(2026, 12, 3)), ("friday", dt.date(2026, 12, 4)),
    # explicit dates: latest such date not in the future
    ("5 tareekh", dt.date(2026, 12, 5)), ("5th", dt.date(2026, 12, 5)), ("5 ko", dt.date(2026, 12, 5)),
    ("25 tareekh", dt.date(2026, 11, 25)),
    ("5 dec", dt.date(2026, 12, 5)), ("dec 5", dt.date(2026, 12, 5)), ("20 december", dt.date(2025, 12, 20)),
    ("5/12", dt.date(2026, 12, 5)), ("3/11/2026", dt.date(2026, 11, 3)), ("3-11-26", dt.date(2026, 11, 3)),
])
def test_resolves(span, expected):
    date, flags = resolve_date(span, REF)
    assert (date, flags) == (expected, [])


@pytest.mark.parametrize("span, expected", [
    ("pichle hafte", dt.date(2026, 12, 3)), ("last week", dt.date(2026, 12, 3)),
    ("pichle mahine", dt.date(2026, 11, 10)),
])
def test_vague_dates_are_flagged(span, expected):
    assert resolve_date(span, REF) == (expected, ["approximate_date"])


@pytest.mark.parametrize("span", ["kabhi", "diwali pe", "32 tareekh",
                                  "31 tareekh"])  # on 10 Dec: Nov has no 31st -> ask, don't guess
def test_unknown_falls_back_with_flag(span):
    assert resolve_date(span, REF) == (REF, ["date_unresolved"])


@pytest.mark.parametrize("span, expected", [
    ("pichhale budhawar", dt.date(2026, 12, 9)), ("do din pahale", dt.date(2026, 12, 8)),
    ("5 sitamber", dt.date(2026, 9, 5)), ("10 octomber", dt.date(2026, 10, 10)),
])
def test_attested_date_variants(span, expected):
    assert resolve_date(span, REF) == (expected, [])
