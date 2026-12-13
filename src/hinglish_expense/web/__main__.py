"""uv run python -m hinglish_expense.web [--port 8000]   (needs llama-server; see scripts/web.sh)"""

from __future__ import annotations

import argparse
import os

from ..baselines.llm import LLMExtractor
from ..bot.__main__ import ROOT, load_env
from ..bot.core import Bot
from ..bot.store import Store
from .server import serve


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m hinglish_expense.web")
    p.add_argument("--port", type=int, default=int(os.environ.get("WEB_PORT", "8000")))
    a = p.parse_args(argv)
    load_env()
    model = os.environ.get("HE_MODEL", "llama3.2-3b-v3a+ft")
    extractor = LLMExtractor(f"llm:{model}", os.environ.get("HE_MODEL_URL", "http://127.0.0.1:8088"), timeout=60)
    bot = Bot(Store(os.environ.get("HE_DB", ROOT / "data/private/expenses.db")), extractor)
    serve(bot, os.environ.get("HE_WEB_USER", "web:local"), a.port)


if __name__ == "__main__":
    main()
