import pytest

from hinglish_expense.baselines.rules import RuleExtractor
from hinglish_expense.grounding import ungrounded_spans

R = RuleExtractor()


def items(text):
    e = R.extract(text)
    assert not ungrounded_spans(text, e)
    return [(i.amount, i.item, i.category.value, i.date) for i in e.items] if e.is_expense else None


def test_two_items_share_date():
    assert items("Kal 250 ka petrol, aur 80 chai pe") == [
        ("250", "petrol", "fuel", "Kal"), ("80", "chai", "food", "Kal")]


@pytest.mark.parametrize("text", ["salary aa gayi 50k", "Neha se 500 lene hain", "petrol kitne ka hai?",
                                  "kal bijli bill bharna hai", "kya haal hai"])
def test_not_expense(text):
    assert items(text) is None


def test_bill_prefers_previous_word():
    assert items("lunch ka bill 222 aaya") == [("222", "lunch", "food", None)]


def test_date_and_split_words_are_not_amounts():
    assert items("Diesel 3.2k & paid 490 for movie 26 mar") == [
        ("3.2k", "Diesel", "fuel", "26 mar"), ("490", "movie", "entertainment", "26 mar")]
    e = R.extract("10 tareekh, shoes pe 2800 aadha aadha kiya")
    assert [i.amount for i in e.items] == ["2800"]
    assert e.items[0].split.people == "aadha aadha"


def test_split_patterns():
    e = R.extract("teen dosto ke saath 900 ka pizza")
    assert (e.items[0].split.people, e.items[0].split.includes_me) == ("teen", False)
    e = R.extract("Kal petrol 1949 ka 6 log the")
    assert (e.items[0].amount, e.items[0].split.people, e.items[0].split.includes_me) == ("1949", "6", True)


def test_indian_money_style_and_newlines():
    assert items("Kal 2300/- exam fees ke liye diye") == [("2300", "exam fees", "education", "Kal")]
    assert [a for a, *_ in items("Kal cng: 475\n19 chai")] == ["475", "19"]


def test_phrase_category_beats_word():
    assert items("bus ticket: 1550") == [("1550", "bus ticket", "travel", None)]
