"""Parse amount spans into exact Decimals.

Handles digits ("250", "1,200", "2.5k", "₹300/-"), romanised Hindi number
words ("teen sau pachaas", "dedh hazaar", "saadhe teen sau"), basic English
number words ("two hundred fifty") and mixtures ("2 hazaar").

Algorithm (how a person reads an Indian-system number):
  current  – the group being built, e.g. "teen sau pachaas" -> 350
  total    – completed groups, e.g. "do hazaar ..." -> 2000
  * a plain number adds to current;
  * sau/hundred multiplies current (or 1 if empty);
  * hazaar/lakh/crore multiply current and move it into total;
  * sawa/saadhe/paune modify the *next* number (+1/4, +1/2, -1/4);
    on their own before a multiplier they modify 1 ("sawa sau" = 125).
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation

from .text import skeleton, tokens


class UnparseableNumber(ValueError):
    """Raised when a span cannot be read as a number. Never guess."""


def _lex(entries: dict[int | float, str]) -> dict[str, Decimal]:
    """Build {skeleton: value} from {value: 'spelling1 spelling2 ...'}."""
    out: dict[str, Decimal] = {}
    for value, spellings in entries.items():
        for s in spellings.split():
            key = skeleton(s)
            if key in out and out[key] != Decimal(str(value)):
                raise AssertionError(f"lexicon collision: {s!r} -> {key!r}")
            out[key] = Decimal(str(value))
    return out


# Hindi 1–99 (common romanisations; skeleton() absorbs most other variants).
_HINDI_UNITS = {
    0: "shunya zero", 1: "ek", 2: "do", 3: "teen tin", 4: "char chaar",
    5: "paanch panch", 6: "chhe che chah chhah chheh", 7: "saat sat",
    8: "aath aat", 9: "nau nao", 10: "das dus", 11: "gyarah gyara igyarah",
    12: "barah bara", 13: "terah tera terh", 14: "chaudah chauda chodah", 15: "pandrah pandra",
    16: "solah sola", 17: "satrah satra", 18: "atharah athara atarah", 19: "unnis unis",
    20: "bees bis", 21: "ikkis ikkees ekkis ekkees", 22: "bais baees", 23: "teis", 24: "chaubis chaubees",
    25: "pachchis pachees pacchis", 26: "chhabbis chabbees", 27: "sattais", 28: "atthais athais",
    29: "untees untis unatees", 30: "tees tis", 31: "iktees iktis", 32: "battees battis",
    33: "taintees taintis", 34: "chauntees chauntis", 35: "paintees paintis pentis",
    36: "chhattees chattis", 37: "saintees saintis", 38: "adtees artis", 39: "untalis untaalees",
    40: "chalis chaalees chaalis", 41: "iktalis", 42: "bayalis", 43: "taintalis",
    44: "chavalis chauvalis", 45: "paintalis", 46: "chhiyalis", 47: "saintalis saitalis",
    48: "adtalis artalis", 49: "unchas", 50: "pachas pachaas", 51: "ikyavan",
    52: "bavan baavan", 53: "tirpan", 54: "chauvan", 55: "pachpan", 56: "chhappan chappan",
    57: "sattavan", 58: "atthavan", 59: "unsath", 60: "saath", 61: "iksath",
    62: "basath", 63: "tirsath", 64: "chausath chaunsath", 65: "painsath", 66: "chhiyasath",
    67: "sadsath", 68: "adsath arsath", 69: "unhattar", 70: "sattar", 71: "ikhattar",
    72: "bahattar", 73: "tihattar", 74: "chauhattar", 75: "pachhattar pachattar",
    76: "chhihattar chihattar chihattr chihttr", 77: "sathattar", 78: "athhattar", 79: "unasi", 80: "assi",
    81: "ikyasi", 82: "bayasi", 83: "tirasi", 84: "chaurasi", 85: "pachasi",
    86: "chhiyasi", 87: "sattasi", 88: "athasi", 89: "navasi", 90: "nabbe nabbey",
    91: "ikyanave", 92: "banave", 93: "tiranave", 94: "chauranave", 95: "pachanave",
    96: "chhiyanave", 97: "sattanave", 98: "atthanave", 99: "ninyanave",
}

_ENGLISH_UNITS = {
    1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
    8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen",
    14: "fourteen", 15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen",
    19: "nineteen", 20: "twenty", 30: "thirty", 40: "forty fourty", 50: "fifty",
    60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety",
}

UNITS: dict[str, Decimal] = _lex(_HINDI_UNITS) | _lex(_ENGLISH_UNITS)
# Standalone fractional numbers.
UNITS |= _lex({1.5: "dedh derh dedha", 2.5: "dhai dhaai adhai", 0.5: "aadha adha half"})

HUNDRED = _lex({100: "sau so hundred"})
GROUP = _lex({1000: "hazaar hazar hajar thousand k", 100000: "lakh lac lakhs l",
              10000000: "crore cr karod karor crode"})
MODIFIER = _lex({0.25: "sawa sava", 0.5: "saadhe sadhe", -0.25: "paune pone"})

# Tokens that may appear in an amount span but carry no value.
IGNORE = {skeleton(w) for w in
          "rs rupay rupaye rupees rupee rupaya inr re ka ke ki ko ke and aur bas sirf only".split()}


def _parse_digits(tok: str) -> Decimal:
    try:
        return Decimal(tok.replace(",", ""))
    except InvalidOperation as e:  # pragma: no cover - regex only lets digits through
        raise UnparseableNumber(tok) from e


def parse_number(span: str) -> Decimal:
    """'dedh sau' -> Decimal('150'); raises UnparseableNumber if unsure."""
    toks = tokens(span)
    if not toks:
        raise UnparseableNumber(span)

    total = Decimal(0)
    current: Decimal | None = None
    pending_mod: Decimal | None = None
    saw_value = False
    prev_unit: tuple[Decimal, bool] | None = None   # (value, was_digits) of the previous token if it was a unit

    for raw in toks:
        if raw[0].isdigit():
            value: Decimal | None = _parse_digits(raw)
            kind = "unit"
        else:
            key = skeleton(raw)
            if key in IGNORE:
                continue
            if key in UNITS:
                value, kind = UNITS[key], "unit"
            elif key in HUNDRED:
                value, kind = HUNDRED[key], "hundred"
            elif key in GROUP:
                value, kind = GROUP[key], "group"
            elif key in MODIFIER:
                if pending_mod is not None:
                    raise UnparseableNumber(span)
                pending_mod = MODIFIER[key]
                continue
            else:
                raise UnparseableNumber(f"{span!r}: unknown word {raw!r}")

        if kind == "unit":
            is_digits = raw[0].isdigit()
            if prev_unit is not None:
                # Two plain numbers in a row are only valid as "twenty five" (tens word + digit word).
                # "250 300" / "250-300" (a range) or "do teen" must not silently become a sum.
                pv, p_digits = prev_unit
                if p_digits or is_digits or not (pv >= 20 and pv % 10 == 0 and value < 10):
                    raise UnparseableNumber(f"{span!r}: adjacent numbers")
            prev_unit = (value, is_digits)
            if pending_mod is not None:
                value = value + pending_mod
                pending_mod = None
            current = (current or 0) + value
        else:
            prev_unit = None
            base = current
            if base is None:
                base = Decimal(1)
            if pending_mod is not None:        # "sawa sau" -> 1.25 * 100
                base += pending_mod
                pending_mod = None
            if kind == "hundred":
                current = base * value
            else:
                total += base * value
                current = None
        saw_value = True

    if pending_mod is not None or not saw_value:
        raise UnparseableNumber(span)
    result = total + (current or 0)
    if result <= 0:
        raise UnparseableNumber(span)
    # Show 250 as "250", not "2.5E+2" (what Decimal.normalize() would give).
    return result.quantize(Decimal(1)) if result == result.to_integral() else result


def parse_count(span: str) -> int:
    """Parse a count of people: 'teen' -> 3, '4 log' -> 4."""
    words = [t for t in tokens(span) if skeleton(t) not in _COUNT_NOUNS]
    n = parse_number(" ".join(words))
    if n != n.to_integral() or n < 1:
        raise UnparseableNumber(span)
    return int(n)


_COUNT_NOUNS = {skeleton(w) for w in
                "log logo logon log people persons person friends dost dosto doston "
                "bande bando jan jane mein me main".split()}
