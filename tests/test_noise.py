from collections import Counter

from hinglish_expense.datamine.noise import _is_vowel_drop, _ok_variant, adjacent, spelling_variants, typo_channel


def test_vowel_drop_and_variant_rules():
    assert _is_vowel_drop("nhi", "nahi") and _is_vowel_drop("kr", "kar")
    assert not _is_vowel_drop("nhi", "nh")
    assert _ok_variant("yaaar", "yaar")            # stretched vowels are always variants
    assert not _ok_variant("bhi", "bhai")          # "also" is a different word
    assert not _ok_variant("hee", "nahi")          # normalises to "hi", a different word


def test_variant_distribution_and_typo_channel():
    counts = Counter({"nahi": 60, "nhi": 30, "nahii": 10, "bhi": 500, "kharcha": 4000, "kharhca": 10})
    v = spelling_variants(counts, min_count=3)
    assert v["nahi"] == {"nahi": 0.6, "nhi": 0.3, "nahii": 0.1}
    t = typo_channel(counts, min_word=100)
    assert t["op_distribution"] == {"transposition": 1.0}
    assert adjacent("a", "s") and not adjacent("a", "p")
