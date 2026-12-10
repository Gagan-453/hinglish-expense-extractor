import datetime as dt
from decimal import Decimal

import pytest

from hinglish_expense.grounding import ungrounded_spans
from hinglish_expense.resolve import resolve
from hinglish_expense.resolve.split import my_share
from hinglish_expense.schema import Category, ExtractedItem, Extraction, Split

REF = dt.date(2026, 12, 10)


@pytest.mark.parametrize("people, includes_me, share", [
    ("4", True, "100.00"), ("4 log", True, "100.00"),
    ("teen", False, "100.00"),            # me + 3 friends
    ("aadha aadha", True, "200.00"), ("half", False, "200.00"),
    ("3", True, "133.33"),
])
def test_split(people, includes_me, share):
    got, flags = my_share(Decimal(400), Split(people=people, includes_me=includes_me))
    assert (got, flags) == (Decimal(share), [])


def test_split_unparseable_is_flagged():
    assert my_share(Decimal(400), Split(people="sab", includes_me=True)) == (Decimal(400), ["split_unresolved"])


def _example() -> Extraction:
    return Extraction(is_expense=True, items=[
        ExtractedItem(amount="250", item="petrol", category=Category.FUEL, date="kal"),
        ExtractedItem(amount="80", item="chai", category=Category.FOOD, date="kal"),
    ])


def test_end_to_end_resolution():
    res = resolve(_example(), REF)
    assert [(e.amount, e.item, e.date) for e in res.expenses] == [
        (Decimal(250), "petrol", dt.date(2026, 12, 9)),
        (Decimal(80), "chai", dt.date(2026, 12, 9)),
    ]
    assert res.failed == []


def test_bad_amount_goes_to_failed_not_guessed():
    ex = Extraction(is_expense=True, items=[ExtractedItem(amount="kuch", item="x", category=Category.OTHER)])
    res = resolve(ex, REF)
    assert res.expenses == [] and len(res.failed) == 1


def test_not_expense_resolves_to_nothing():
    assert resolve(Extraction(is_expense=False), REF).expenses == []


def test_grounding():
    text = "Kal 250 ka petrol, aur 80 chai pe"
    assert ungrounded_spans(text, _example()) == []
    bad = _example()
    bad.items[1].amount = "90"
    assert ungrounded_spans(text, bad) == ["items[1].amount: '90'"]


def test_schema_rejects_unknown_fields_and_categories():
    with pytest.raises(ValueError):
        Extraction.model_validate({"is_expense": True, "items": [
            {"amount": "1", "item": "x", "category": "snacks"}]})
    with pytest.raises(ValueError):
        Extraction.model_validate({"is_expense": True, "items": [], "total": 5})
