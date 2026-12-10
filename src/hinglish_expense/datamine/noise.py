"""Estimate a noise model (how real people spell and mistype) from real Hinglish text.

Two parts, both measured on human-written corpora (PHINC, CMU DoG, HingCorpus):

1. Spelling-variant distributions for words the synthetic generator uses:
   "nahi" -> {nahi: .55, nhi: .30, nai: .10, ...}. A variant must share the
   word's loose key (schwa/aspiration/nasal differences) or be the word with
   some vowels dropped (nahi -> nhi, kar -> kr), and must not itself be a
   different word we know (ki/ke/ka stay distinct).

2. A typo channel (the "noisy channel" from classic spelling correction):
   for frequent words W, corpus tokens one edit away that are >= 50x rarer
   than W are treated as typos of W. We count edit types (deletion,
   insertion, substitution, transposition), how often substitutions hit a
   neighbouring QWERTY key, and the overall typo rate per word.

    uv run python -m hinglish_expense.datamine.noise --hingcorpus-limit 3000000

Writes data/derived/noise_model.json (aggregate statistics only, no text).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from .corpus import iter_cmu_dog, iter_hingcorpus, iter_phinc, scrub
from ..resolve.text import skeleton
from .variants import loose

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "derived" / "noise_model.json"

# Words the generator will write. Spelling variants are measured for each.
TARGETS = """
hai nahi kya kar karo kiya kiye diya diye liya liye mein ka ki ke aur se ko tha thi the bhai yaar
abhi kal aaj parso pehle wala paise rupaye rupees kharcha kharch kharida khana chai petrol auto
ticket recharge bill dinner lunch nashta doodh sabzi dawai kiraya samaan hazaar sau lakh dedh dhai
saath dost log bas sirf total hua gaya gaye lage laga mera meri maine humne apna ek do teen char
paanch das bees pachas please thoda wapas diye bheje bhej pay kiya ho gaya hoga raha rahe
""".split()

# Distinct words that must never be counted as a variant of another word.
DISTINCT = set(TARGETS) | set("""
hi ha haan ho he hu hun na ne main mai me mujhe tu tum to toh ab jab sab kab ke ki ka ko ya
bhi pas paas khaya kaya kanya men min ps sau so kal kali bilal khan
""".split())
_DISTINCT_SKELETONS = {skeleton(w) for w in DISTINCT}

VOWELS = set("aeiou")
_ALPHA = re.compile(r"^[a-z]+$")
QWERTY = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
_POS = {c: (r, i) for r, row in enumerate(QWERTY) for i, c in enumerate(row)}


def adjacent(a: str, b: str) -> bool:
    if a not in _POS or b not in _POS:
        return False
    (r1, c1), (r2, c2) = _POS[a], _POS[b]
    return abs(r1 - r2) <= 1 and abs(c1 - c2) <= 1 and (a != b)


def token_counts(texts: Iterable[str]) -> Counter:
    c: Counter = Counter()
    for t in texts:
        for w in scrub(t).lower().split():
            w = w.strip(".,!?;:()\"'…*-")
            if _ALPHA.match(w):
                c[w] += 1
    return c


def _is_vowel_drop(variant: str, word: str) -> bool:
    """variant = word with >= 1 vowels removed (and nothing else changed)."""
    if len(variant) >= len(word):
        return False
    it = iter(word)
    if not all(ch in it for ch in variant):        # subsequence check
        return False
    removed = Counter(word) - Counter(variant)
    return all(ch in VOWELS for ch in removed.elements())


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _ok_variant(cand: str, word: str) -> bool:
    if cand == word:
        return True
    if cand in DISTINCT:
        return False
    # "hee" normalises to "hi": a different word, not a spelling of "nahi"
    if skeleton(cand) in _DISTINCT_SKELETONS and skeleton(cand) != skeleton(word):
        return False
    # Letter repeats ("yaaar", "haiii") and vowel drops ("nhi") are variants; otherwise
    # at most 1 edit ("bilal" is 2 edits from "bill" and is a name, not a spelling).
    return skeleton(cand) == skeleton(word) or _is_vowel_drop(cand, word) or levenshtein(cand, word) <= 1


def spelling_variants(counts: Counter, min_count: int = 3, max_variants: int = 8) -> dict:
    by_loose: dict[str, list[str]] = {}
    for w, n in counts.items():
        if n >= min_count and len(w) <= 15:
            by_loose.setdefault(loose(w), []).append(w)
    out = {}
    for word in TARGETS:
        cands = {word} | set(by_loose.get(loose(word), []))
        cands |= {w for w in counts if counts[w] >= min_count and w[:1] == word[:1] and _is_vowel_drop(w, word)}
        cands = {w for w in cands if _ok_variant(w, word)}
        freq = {w: counts[w] for w in cands if counts[w] > 0}
        total = sum(freq.values())
        if not total:
            continue
        top = sorted(freq.items(), key=lambda x: -x[1])[:max_variants]
        out[word] = {w: round(n / total, 4) for w, n in top}
    return out


def _edits1(w: str) -> Iterable[tuple[str, str, str | None]]:
    """(candidate, op, detail) for every single edit of w."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    for i in range(len(w)):
        yield w[:i] + w[i + 1:], "deletion", None
    for i in range(len(w) - 1):
        if w[i] != w[i + 1]:
            yield w[:i] + w[i + 1] + w[i] + w[i + 2:], "transposition", None
    for i in range(len(w)):
        for c in letters:
            if c != w[i]:
                yield w[:i] + c + w[i + 1:], "substitution", f"{w[i]}>{c}"
    for i in range(len(w) + 1):
        for c in letters:
            yield w[:i] + c + w[i:], "insertion", c


def typo_channel(counts: Counter, min_word: int = 200, ratio: int = 50, top_n: int = 3000) -> dict:
    frequent = [w for w, n in counts.most_common(top_n * 3) if n >= min_word and len(w) >= 4][:top_n]
    frequent_set = set(frequent)
    ops: Counter = Counter()
    sub_pairs: Counter = Counter()
    inserted: Counter = Counter()
    adj = subs = 0
    typo_tokens = clean_tokens = 0
    for w in frequent:
        clean_tokens += counts[w]
        seen = set()
        for cand, op, detail in _edits1(w):
            if cand in seen or cand in frequent_set or cand in DISTINCT:
                continue
            seen.add(cand)
            n = counts.get(cand, 0)
            if n >= 2 and n * ratio <= counts[w]:
                ops[op] += n
                typo_tokens += n
                if op == "insertion":
                    inserted[detail] += n
                if op == "substitution":
                    sub_pairs[detail] += n
                    subs += n
                    a, b = detail.split(">")
                    adj += n * adjacent(a, b)
    total = sum(ops.values()) or 1
    return {
        "words_considered": len(frequent),
        "typo_rate_per_word": round(typo_tokens / max(typo_tokens + clean_tokens, 1), 4),
        "op_distribution": {k: round(v / total, 3) for k, v in ops.most_common()},
        "substitution_adjacent_key_share": round(adj / max(subs, 1), 3),
        "top_substitutions": {k: round(v / max(subs, 1), 3) for k, v in sub_pairs.most_common(15)},
        "top_inserted_letters": {k: round(v / max(sum(inserted.values()), 1), 3)
                                 for k, v in inserted.most_common(8)},
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--hingcorpus-limit", type=int, default=0, help="0 = skip HingCorpus")
    a = p.parse_args(argv)

    def texts():
        yield from iter_phinc()
        yield from iter_cmu_dog()
        if a.hingcorpus_limit:
            try:
                yield from iter_hingcorpus(limit=a.hingcorpus_limit)
            except (EOFError, OSError) as e:          # partially downloaded archive
                print(f"(HingCorpus stream ended early: {type(e).__name__})")

    counts = token_counts(texts())
    model = {
        "sources": ["PHINC", "CMU Hinglish DoG"] + (["L3Cube-HingCorpus"] if a.hingcorpus_limit else []),
        "tokens": sum(counts.values()),
        "vocabulary": len(counts),
        "spelling_variants": spelling_variants(counts),
        "typos": typo_channel(counts),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(model, indent=1, ensure_ascii=False))
    print(f"tokens={model['tokens']:,} vocab={model['vocabulary']:,}")
    print("typos:", json.dumps(model["typos"]))
    for w in ["nahi", "hai", "kya", "kar", "kiya", "rupaye", "kharcha", "paise", "bhai", "yaar", "mein", "hazaar", "petrol", "diye"]:
        print(f"  {w:8s} {model['spelling_variants'].get(w)}")


if __name__ == "__main__":
    main()
