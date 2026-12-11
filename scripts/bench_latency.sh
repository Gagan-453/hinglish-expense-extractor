#!/usr/bin/env bash
# Clean latency benchmark: one extractor at a time, nothing else on the GPU, same 89 real messages.
# Each server gets 5 warm-up calls first so model loading / first-call compilation is not counted.
# Usage: scripts/bench_latency.sh   (needs port 8088 free; leaves other servers alone)
set -u
cd "$(dirname "$0")/.."
G=${GGUF_DIR:-$HOME/fieldmind-build/gguf}
PORT=8088
REAL=data/private/wild_labeled.jsonl
OUT=results/latency.txt

# name | server arguments
MODELS=(
  "qwen3-1.7b+rec|-m $G/Qwen3-1.7B-Q8_0-pure.gguf"
  "qwen3-1.7b+ft|-m $G/Qwen3-1.7B-Q8_0-pure.gguf --lora models/adapter.gguf"
  "qwen3-1.7b-v1mlx+ft|-m models/qwen3-1.7b-v1mlx/model-Q8_0.gguf"
  "qwen3-1.7b-v2+ft|-m models/qwen3-1.7b-v2/model-Q8_0.gguf"
  "llama3.2-3b|-m $G/Llama-3.2-3B-Instruct-Q4_0-pure-embq8.gguf"
  "llama3.2-3b-v2+ft|-m models/llama3.2-3b-v2/model-Q4_0.gguf"
  "llama3.1-8b|-m $G/Meta-Llama-3.1-8B-Instruct-Q4_0-pure-embq8.gguf"
)

echo "# latency on $REAL, $(date '+%F %T'), $(sysctl -n machdep.cpu.brand_string)" > $OUT
uv run python -m hinglish_expense.eval.run --extractor rules --data $REAL | grep -E "latency" | sed 's/^/rules /' >> $OUT

for spec in "${MODELS[@]}"; do
  IFS='|' read -r name args <<< "$spec"
  echo "=== $name"
  # shellcheck disable=SC2086
  llama-server $args --jinja --host 127.0.0.1 --port $PORT -c 4096 -ngl 99 --parallel 1 \
      > "/tmp/bench-$name.log" 2>&1 &
  pid=$!
  until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
    kill -0 $pid 2>/dev/null || { echo "server failed: see /tmp/bench-$name.log"; continue 2; }
    sleep 2
  done
  for _ in 1 2 3 4 5; do
    uv run python -m hinglish_expense.baselines.llm try --model "$name" --text "200 chai" > /dev/null 2>&1
  done
  uv run python -m hinglish_expense.eval.run --extractor "llm:$name" --data $REAL \
      | grep -E "exact_match|latency" | sed "s/^/$name /" | tee -a $OUT
  kill $pid; wait $pid 2>/dev/null
done
echo "wrote $OUT"
