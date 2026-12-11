import datetime as dt

from hinglish_expense.datagen import llm_write as W
from hinglish_expense.datagen.generate import DateChoice
from hinglish_expense.schema import Category

REF = dt.date(2026, 5, 10)


def target(date=None, split=None):
    return {"items": [
        {"cat": Category.FOOD, "item": "chai", "value": 50, "span": "50", "shown": "50"},
        {"cat": Category.TRANSPORT, "item": "auto", "value": 150, "span": "150", "shown": "150"}],
        "date": date, "split": split}


def test_accepts_message_matching_target_in_text_order():
    gold, why = W.check("kal auto 150 aur chai 50", target(DateChoice("kal", REF - dt.timedelta(days=1))), REF, "")
    assert why == "ok"
    assert [(i.item, i.amount, i.date) for i in gold.items] == [("auto", "150", "kal"), ("chai", "50", "kal")]


def test_rejects_extra_amount_and_extra_date():
    assert W.check("chai 50, auto 150, total 200", target(), REF, "")[1] == "extra_amount"
    assert W.check("chai 50 aur auto 150 today", target(), REF, "")[1] == "extra_date"


def test_amount_must_match_as_whole_number():
    assert W._find("auto 150", "50") == -1                      # not inside 150
    assert W.check("auto 150 chai 500", target(), REF, "")[1] == "span_missing"


def test_split_share_is_checked():
    t = {"items": [{"cat": Category.FOOD, "item": "pizza", "value": 900, "span": "900", "shown": "900"}],
         "date": None, "split": {"phrase": "3 dosto ke saath", "people": "3", "includes_me": False}}
    gold, why = W.check("pizza 900, 3 dosto ke saath", t, REF, "")
    assert why == "ok" and gold.items[0].split.people == "3" and gold.items[0].split.includes_me is False


def test_format_filter():
    assert W.clean_format("chai 50 🍵")
    assert not W.clean_format("chai 50 加快")                  # other scripts
    assert not W.clean_format("Regards, [Your Name]")
    assert not W.clean_format("paid kiya haiYNC")
