#!/usr/bin/env bash
# Few-shot baselines: each local GGUF model in turn behind llama-server, scored by the same harness.
# Real set (private WhatsApp, local only) + first 300 of synthetic seed 1. Prints metrics only.
# Qwen2.5-14B drafted the real labels (D23), so it is scored on synthetic only.
set -u
cd "$(dirname "$0")/.."
G=${GGUF_DIR:-$HOME/fieldmind-build/gguf}
PORT=8088
REAL=data/private/wild_labeled.jsonl
SYN=data/synthetic/template_v0_seed1.jsonl

MODELS=(
  "qwen3-0.6b|Qwen3-0.6B-Q4_0-pure-embq8.gguf|both"
  "llama3.2-1b|Llama-3.2-1B-Instruct-Q4_0-pure-embq8.gguf|both"
  "gemma3-1b|gemma-3-1b-it-qat-Q8_0-pure.gguf|both"
  "qwen2.5-1.5b|Qwen2.5-1.5B-Instruct-Q4_0-pure-embq8.gguf|both"
  "qwen3-1.7b|Qwen3-1.7B-Q8_0-pure.gguf|both"
  "llama3.2-3b|Llama-3.2-3B-Instruct-Q4_0-pure-embq8.gguf|both"
  "llama3.1-8b|Meta-Llama-3.1-8B-Instruct-Q4_0-pure-embq8.gguf|both"
  "qwen2.5-14b|Qwen2.5-14B-Instruct-Q4_0-pure-embq8.gguf|synthetic"
)

for spec in "${MODELS[@]}"; do
  IFS='|' read -r name file sets <<< "$spec"
  echo "=== $name"
  llama-server -m "$G/$file" --host 127.0.0.1 --port $PORT -c 8192 -ngl 99 --parallel 1 \
      > "/tmp/llama-$name.log" 2>&1 &
  pid=$!
  until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
    kill -0 $pid 2>/dev/null || { echo "server failed: see /tmp/llama-$name.log"; continue 2; }
    sleep 2
  done
  if [ "$sets" = both ]; then
    uv run python -m hinglish_expense.eval.run --extractor "llm:$name" --data $REAL | sed -n '1,4p;13p;16,17p'
  fi
  uv run python -m hinglish_expense.eval.run --extractor "llm:$name" --data $SYN --limit 300 | sed -n '1,4p;13p;16,17p'
  kill $pid; wait $pid 2>/dev/null
done
uv run python -m hinglish_expense.eval.leaderboard > /dev/null && echo "leaderboard updated"
