"""Run the expense bot.

    uv run python -m hinglish_expense.bot chat        # try it in the terminal
    uv run python -m hinglish_expense.bot telegram
    uv run python -m hinglish_expense.bot whatsapp

Needs the model served by llama-server (see docs/bot.md). Settings come from environment variables
or data/private/bot.env (KEY=value lines; git-ignored, so tokens never reach GitHub).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from ..baselines.llm import LLMExtractor
from .core import Bot
from .store import Store

ROOT = Path(__file__).resolve().parents[3]
ENV_FILE = ROOT / "data/private/bot.env"


def load_env(path: Path = ENV_FILE) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def need(key: str) -> str:
    v = os.environ.get(key)
    if not v:
        sys.exit(f"missing setting {key} (set it in {ENV_FILE.relative_to(ROOT)}; see docs/bot.md)")
    return v


def id_set(key: str) -> set[str]:
    return {x.strip().lstrip("+") for x in os.environ.get(key, "").split(",") if x.strip()}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m hinglish_expense.bot")
    p.add_argument("front", choices=["chat", "telegram", "whatsapp"])
    a = p.parse_args(argv)
    load_env()
    model = os.environ.get("HE_MODEL", "llama3.2-3b-v3a+ft")
    extractor = LLMExtractor(f"llm:{model}", os.environ.get("HE_MODEL_URL", "http://127.0.0.1:8088"), timeout=60)
    bot = Bot(Store(os.environ.get("HE_DB", ROOT / "data/private/expenses.db")), extractor)

    if a.front == "chat":
        print("Type expenses or commands (help). Ctrl+D to quit.")
        for line in sys.stdin:
            if line.strip():
                print(bot.handle("chat:local", line.strip()), end="\n\n")
    elif a.front == "telegram":
        from .telegram import Telegram
        Telegram(need("TELEGRAM_BOT_TOKEN"), id_set("TELEGRAM_ALLOWED"), bot).run()
    else:
        from .wa_cloud import WhatsApp
        WhatsApp(need("WHATSAPP_TOKEN"), need("WHATSAPP_PHONE_NUMBER_ID"), need("WHATSAPP_VERIFY_TOKEN"),
                 need("WHATSAPP_APP_SECRET"), id_set("WHATSAPP_ALLOWED"), bot,
                 os.environ.get("GRAPH_VERSION", "v27.0")).run(int(os.environ.get("WHATSAPP_PORT", "8080")))


if __name__ == "__main__":
    main()
