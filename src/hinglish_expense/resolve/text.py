"""Spelling normalisation for romanised Hindi.

People spell the same word many ways: "hazaar / hazar / hajaar", "pachees /
pachchis", "chhe / che". Rather than listing every variant in every lexicon,
we map each word to a canonical *skeleton* and apply the same function to both
the lexicon keys and the input. Variants then compare equal.

The rules are deliberately few. Each one merges spellings that people really
interchange; tests/test_numbers.py checks that no two different numbers end up
with the same skeleton (a "collision").
"""

from __future__ import annotations

import re

_DIGRAPHS = [
    ("chch", "ch"),
    ("cch", "ch"),
    ("chh", "ch"),
    ("w", "v"),
    ("z", "j"),
    ("q", "k"),
    ("ck", "k"),
    ("ee", "i"),
    ("oo", "u"),
]
_REPEAT = re.compile(r"(.)\1+")


def skeleton(word: str) -> str:
    """Canonical form of one romanised word, e.g. 'Hazaar' -> 'hajar'."""
    w = word.lower()
    for a, b in _DIGRAPHS:
        w = w.replace(a, b)
    w = _REPEAT.sub(r"\1", w)          # aa->a, ss->s, tt->t ...
    if len(w) > 2 and w.endswith("h") and w[-2] in "aeiou":
        w = w[:-1]                      # barah -> bara, gyarah -> gyara
    return w


_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[a-z]+", re.IGNORECASE)


def tokens(text: str) -> list[str]:
    """Split into number and word tokens: '2.5k rs' -> ['2.5', 'k', 'rs'].

    Punctuation and symbols such as '₹' and '/-' are dropped.
    """
    return _TOKEN.findall(text)
