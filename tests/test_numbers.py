from decimal import Decimal

import pytest

from hinglish_expense.resolve.numbers import UNITS, UnparseableNumber, parse_count, parse_number


@pytest.mark.parametrize("span, expected", [
    # digits and formatting
    ("250", "250"), ("1,200", "1200"), ("1,50,000", "150000"), ("99.50", "99.50"),
    ("₹300/-", "300"), ("Rs. 80", "80"), ("80rs", "80"), ("500 rupaye", "500"),
    ("2k", "2000"), ("2.5k", "2500"), ("1.5 lakh", "150000"), ("2 hazaar", "2000"),
    # Hindi number words
    ("pachees", "25"), ("pachchis", "25"), ("saath", "60"), ("assi", "80"), ("sau", "100"),
    ("teen sau pachaas", "350"), ("do hazaar paanch sau", "2500"), ("ek lakh pachaas hazaar", "150000"),
    ("hajaar", "1000"), ("hazar", "1000"),
    # fractional words and modifiers
    ("dedh sau", "150"), ("dhai hazaar", "2500"), ("saadhe teen sau", "350"),
    ("sawa sau", "125"), ("paune do sau", "175"), ("sawa do hazaar", "2250"), ("dedh", "1.5"),
    # English
    ("two hundred fifty", "250"), ("twenty five", "25"), ("two hundred twenty five", "225"), ("fifty", "50"), ("one thousand", "1000"),
])
def test_parse_number(span, expected):
    assert parse_number(span) == Decimal(expected)


def test_integers_print_plainly():
    assert str(parse_number("250")) == "250"


@pytest.mark.parametrize("span", ["", "petrol", "kuch", "sawa", "0", "250-300 approx",
                                  "250-300", "250 300", "do teen", "teen do sau"])
def test_unparseable_raises(span):
    with pytest.raises(UnparseableNumber):
        parse_number(span)


def test_no_lexicon_collisions():
    # _lex() raises at import time on collisions; also check every Hindi 1-99 is present.
    assert {int(v) for v in UNITS.values() if v == v.to_integral() and 0 < v < 100} >= set(range(1, 100))


@pytest.mark.parametrize("span, n", [("teen", 3), ("4 log", 4), ("char dosto", 4), ("5", 5)])
def test_parse_count(span, n):
    assert parse_count(span) == n


# Spellings attested by Dakshina annotators (data/derived/romanization_variants.json).
@pytest.mark.parametrize("span, expected", [
    ("terh", "13"), ("atarah", "18"), ("ekkis", "21"), ("unatees", "29"), ("pentis", "35"),
    ("chaunsath", "64"), ("chihattar", "76"), ("do karor", "20000000"),
])
def test_attested_variants(span, expected):
    assert parse_number(span) == Decimal(expected)


# Common words that a "loose" spelling matcher turned into numbers on real tweets (PHINC).
# They must never parse: a wrong amount is worse than asking the user.
@pytest.mark.parametrize("word", ["be", "this", "phone", "then", "lal", "chance", "chacha", "chai", "der"])
def test_common_words_are_not_numbers(word):
    with pytest.raises(UnparseableNumber):
        parse_number(word)
