"""Extractor registry. Every extractor implements `extract(text) -> Extraction` (PLAN.md D7)."""

from __future__ import annotations

from ..schema import Extraction


class Oracle:
    """Returns the gold answer: a harness self-test (must score 100%)."""

    name = "oracle"

    def __init__(self, records: list[dict]):
        self._gold = {r["text"]: r["gold"] for r in records}

    def extract(self, text: str) -> Extraction:
        return Extraction.model_validate(self._gold[text])


class Nothing:
    """Always says 'not an expense': the trivial floor."""

    name = "nothing"

    def extract(self, text: str) -> Extraction:
        return Extraction(is_expense=False)


def get_extractor(name: str, records: list[dict] | None = None):
    if name == "oracle":
        return Oracle(records or [])
    if name == "nothing":
        return Nothing()
    if name == "rules":
        from .rules import RuleExtractor
        return RuleExtractor()
    if name.startswith("llm:"):                 # e.g. llm:qwen2.5-14b (whatever llama-server is serving)
        from .llm import LLMExtractor
        return LLMExtractor(name)
    raise SystemExit(f"unknown extractor {name!r}")
