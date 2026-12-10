"""The one interface every extractor implements, and the end-to-end pipeline.

Rule-based, prompted-LLM and fine-tuned extractors all look the same to the
rest of the system (PLAN.md D7), so the evaluation harness and the app can
swap them freely.
"""

from __future__ import annotations

import datetime as dt
from typing import Protocol

from .resolve import Resolution, resolve
from .schema import Extraction


class Extractor(Protocol):
    name: str

    def extract(self, text: str) -> Extraction: ...


def process(text: str, ref_date: dt.date, extractor: Extractor) -> Resolution:
    return resolve(extractor.extract(text), ref_date)
