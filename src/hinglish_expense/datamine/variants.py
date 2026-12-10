"""How do people actually romanise the words our resolver must read?

Source: Google Dakshina Hindi lexicons (CC BY-SA 4.0). Each line is
``devanagari \\t roman \\t count``, where count = how many annotators wrote that
romanisation. For every number / date word the resolver knows, we collect all
attested spellings and check whether the resolver reads each one correctly.

    uv run python -m hinglish_expense.datamine.variants data/external/dakshina/*.tsv

Writes data/derived/romanization_variants.json (word -> spellings with counts),
which is small, derived, and attributed (see data/derived/README.md).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from ..resolve.dates import DAYS_AGO, LAST, MONTHS, PAST_MARKER, UNIT_DAYS, UNIT_MONTH, WEEKDAYS
from ..resolve.numbers import UnparseableNumber, parse_number
from ..resolve.text import skeleton

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "derived" / "romanization_variants.json"

_NUM_DEVA = (
    "एक दो तीन चार पांच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस "
    "बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस "
    "चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस "
    "छियालीस सैंतालीस अड़तालीस उनचास पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन "
    "उनसठ साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर "
    "तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी अस्सी इक्यासी बयासी तिरासी चौरासी "
    "पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे छियानवे "
    "सत्तानवे अट्ठानवे निन्यानवे"
).split()
assert len(_NUM_DEVA) == 99

# devanagari -> expected numeric value of the romanised word on its own
NUMBERS: dict[str, Decimal] = {w: Decimal(i) for i, w in enumerate(_NUM_DEVA, 1)}
NUMBERS |= {"पाँच": Decimal(5), "छः": Decimal(6), "छै": Decimal(6),
            "सौ": Decimal(100), "हज़ार": Decimal(1000), "हजार": Decimal(1000),
            "लाख": Decimal(100000), "करोड़": Decimal(10**7),
            "डेढ़": Decimal("1.5"), "ढाई": Decimal("2.5"), "आधा": Decimal("0.5")}
# modifiers only make sense before a number: check "<variant> सौ"
MODIFIERS = {"सवा": Decimal(125), "साढ़े": Decimal(150), "पौने": Decimal(75)}

# devanagari -> the resolver vocabulary it must belong to
DATE_WORDS: dict[str, tuple[str, set[str]]] = {
    **{w: ("days_ago", set(DAYS_AGO)) for w in ["आज", "कल", "परसों", "नरसों"]},
    **{w: ("weekday", set(WEEKDAYS)) for w in
       ["सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "वीरवार", "शुक्रवार", "शनिवार", "रविवार", "इतवार"]},
    **{w: ("past_marker", PAST_MARKER) for w in ["पहले"]},
    **{w: ("last", LAST) for w in ["पिछले", "पिछला", "पिछली"]},
    **{w: ("unit_days", set(UNIT_DAYS)) for w in ["दिन", "हफ्ते", "हफ़्ते", "हफ्ता", "हफ़्ता"]},
    **{w: ("unit_month", UNIT_MONTH) for w in ["महीने", "महीना"]},
    **{w: ("month", set(MONTHS)) for w in ["जनवरी", "फरवरी", "मार्च", "अप्रैल", "जून", "जुलाई",
                                           "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"]},
}


_C = "bcdfghjklmnpqrstvxyz"
_SCHWA = re.compile(rf"(?<=[{_C}])a(?=[{_C}])")
_ASPIRATED = re.compile(rf"([{_C}])h")
_NASAL = re.compile(rf"n(?=[{_C.replace('n', '')}])")


def loose(word: str) -> str:
    """Coarse spelling key: drops schwa 'a' between consonants, aspiration 'h'
    and pre-consonant nasal 'n' (pahale~pahle, atharah~atarah, chaunsath~chausath).

    DISCOVERY ONLY. Tried as a resolver fallback (2026-12-10) it raised Dakshina
    coverage 91.8% -> 95.9% but turned common PHINC words into numbers
    ("be"->90, "this"->30, "phone"->paune, "lal"->lakh). Precision matters more
    than recall for amounts, so variants found this way are vetted and added
    to the lexicons explicitly instead (see tests/test_numbers.py).
    """
    w = skeleton(word)
    w = _ASPIRATED.sub(r"\1", w)
    w = _SCHWA.sub("", w)
    w = _NASAL.sub("", w)
    return re.sub(r"(.)\1+", r"\1", w)


def load_lexicon(paths: list[Path]) -> dict[str, Counter]:
    lex: dict[str, Counter] = defaultdict(Counter)
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) == 3:
                lex[parts[0]][parts[1].lower()] += int(parts[2])
    return lex


def _reads_as(roman: str, expected: Decimal, modifier: bool) -> bool:
    try:
        return parse_number(f"{roman} sau" if modifier else roman) == expected
    except UnparseableNumber:
        return False


def coverage(lex: dict[str, Counter]) -> dict:
    """Per word: attested spellings, and which of them the resolver gets wrong."""
    rows = {}
    for deva, value in NUMBERS.items():
        rows[deva] = ("number", value, False)
    for deva, value in MODIFIERS.items():
        rows[deva] = ("modifier", value, True)

    result: dict = {"words": {}, "missing_from_lexicon": []}
    tot = ok = 0
    for deva, (kind, value, is_mod) in rows.items():
        spellings = lex.get(deva)
        if not spellings:
            result["missing_from_lexicon"].append(deva)
            continue
        wrong = {r: n for r, n in spellings.items() if not _reads_as(r, value, is_mod)}
        tot += sum(spellings.values())
        ok += sum(spellings.values()) - sum(wrong.values())
        result["words"][deva] = {"kind": kind, "value": str(value),
                                 "spellings": dict(spellings.most_common()), "not_understood": wrong}
    for deva, (kind, vocab) in DATE_WORDS.items():
        spellings = lex.get(deva)
        if not spellings:
            result["missing_from_lexicon"].append(deva)
            continue
        wrong = {r: n for r, n in spellings.items() if skeleton(r) not in vocab}
        tot += sum(spellings.values())
        ok += sum(spellings.values()) - sum(wrong.values())
        result["words"][deva] = {"kind": kind, "spellings": dict(spellings.most_common()),
                                 "not_understood": wrong}
    result["attestation_coverage"] = round(ok / max(tot, 1), 3)
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("lexicons", nargs="+", type=Path)
    a = p.parse_args(argv)
    res = coverage(load_lexicon(a.lexicons))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"words found: {len(res['words'])}, not in Dakshina: {len(res['missing_from_lexicon'])}")
    print(f"share of annotator spellings the resolver understands: {res['attestation_coverage']}")
    print("spellings NOT understood (word: spelling × annotators):")
    for deva, w in res["words"].items():
        if w["not_understood"]:
            print(f"  {deva} ({w.get('value', w['kind'])}): {w['not_understood']}   [all: {w['spellings']}]")


if __name__ == "__main__":
    main()
