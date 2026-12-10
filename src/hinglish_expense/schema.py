"""Data shapes used everywhere in the project.

Two layers:

* ``Extraction`` — what an extractor (rules, prompted LLM, fine-tuned model)
  outputs. Text fields are *spans*: copied verbatim from the message, never
  computed. This is also the training target for fine-tuning.
* ``Expense`` — what the resolver produces from an ``Extraction``: exact
  amounts, real dates, and flags for anything it could not resolve confidently.

Field order inside ``ExtractedItem`` is deliberate (see PLAN.md, D3): a model
generates JSON left to right, so it writes ``item`` before choosing
``category``.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Category(StrEnum):
    """Closed set of categories. See docs/annotation_guidelines.md for what goes where."""

    FOOD = "food"                   # eating out, chai, snacks, food delivery
    GROCERIES = "groceries"         # sabzi, doodh, kirana, supermarket
    TRANSPORT = "transport"         # auto, cab, metro, bus, train tickets in-city, parking
    FUEL = "fuel"                   # petrol, diesel, CNG
    SHOPPING = "shopping"           # clothes, electronics, household items
    BILLS = "bills"                 # recharge, electricity, internet, subscriptions
    RENT = "rent"                   # rent, PG, maintenance
    HEALTH = "health"               # medicines, doctor, tests, gym
    ENTERTAINMENT = "entertainment" # movies, events, games, outings
    TRAVEL = "travel"               # out-of-town tickets, hotels, trips
    EDUCATION = "education"         # fees, books, courses
    PERSONAL = "personal"           # haircut, salon, laundry, personal care
    GIFTS = "gifts"                 # gifts, donations, shagun
    OTHER = "other"


class Split(BaseModel):
    """How a bill was shared. ``people`` is a span, e.g. "4", "teen", "char log".

    ``includes_me`` distinguishes "4 logo mein baanta" (4 people total, me
    included → True) from "teen dosto ke saath" (me + 3 friends → False).
    Deciding that requires reading the language, so it is the model's job;
    the division itself is the resolver's job.
    """

    model_config = ConfigDict(extra="forbid")

    people: str = Field(description="Span giving the number of people.")
    includes_me: bool = Field(description="Does that number already include the speaker?")


class ExtractedItem(BaseModel):
    """One expense as found in the text. All strings except ``category`` are spans."""

    model_config = ConfigDict(extra="forbid")

    amount: str = Field(description='Amount span, e.g. "250", "dedh sau", "2.5k".')
    item: str = Field(description='What was bought, span, e.g. "petrol", "chai".')
    category: Category
    date: str | None = Field(
        default=None, description='Date span, e.g. "kal", "parso", "5 tareekh"; null if none.'
    )
    split: Split | None = None


class Extraction(BaseModel):
    """Full output for one message: the model's training target."""

    model_config = ConfigDict(extra="forbid")

    is_expense: bool = Field(description="False for messages that log no expense.")
    items: list[ExtractedItem] = Field(default_factory=list)


class Expense(BaseModel):
    """A resolved expense record, ready to store."""

    amount: Decimal = Field(description="Total amount paid for this item, INR.")
    my_share: Decimal = Field(description="Equal to amount unless split.")
    item: str
    category: Category
    date: dt.date
    flags: list[str] = Field(
        default_factory=list,
        description="Anything the resolver was unsure about, e.g. 'date_unresolved'.",
    )
