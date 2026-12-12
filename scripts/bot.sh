#!/usr/bin/env bash
# Start the model (if not already running) and the bot.
#   scripts/bot.sh chat|telegram|whatsapp
# MODEL_GGUF overrides the model file; the extractor name comes from HE_MODEL (data/private/bot.env).
set -u
cd "$(dirname "$0")/.."
FRONT=${1:-chat}
GGUF=${MODEL_GGUF:-models/llama3.2-3b-v3a/model-Q4_0.gguf}
if ! curl -sf http://127.0.0.1:8088/health > /dev/null; then
  echo "starting model server ($GGUF)"
  llama-server -m "$GGUF" --jinja --host 127.0.0.1 --port 8088 -c 2048 -ngl 99 --parallel 2 \
      > /tmp/hinglish-bot-llama.log 2>&1 &
  trap 'kill $!' EXIT
  until curl -sf http://127.0.0.1:8088/health > /dev/null; do sleep 1; done
fi
uv run python -m hinglish_expense.bot "$FRONT"
