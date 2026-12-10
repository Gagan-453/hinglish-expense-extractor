#!/usr/bin/env bash
# Download L3Cube-HingCorpus (CC BY-NC-SA 4.0) from Google Drive in 100 MB byte ranges.
# Each chunk is retried until it has exactly the expected size; then chunks are joined.
# Usage: scripts/fetch_hingcorpus.sh data/external/hingcorpus
set -euo pipefail
OUT=${1:-data/external/hingcorpus}
URL="https://drive.usercontent.google.com/download?id=1s_6eHO9zDhxQ-xVN1TyNguszV1meZkl9&export=download&confirm=t"
TOTAL=2494133522
CHUNK=100000000
mkdir -p "$OUT/parts"
fetch() {
  local i=$1 start=$(( $1 * CHUNK )) end=$(( ($1 + 1) * CHUNK - 1 ))
  (( end >= TOTAL )) && end=$(( TOTAL - 1 ))
  local want=$(( end - start + 1 )) f="$OUT/parts/$(printf %03d "$i")"
  touch "$f"
  for attempt in $(seq 1 50); do
    local have; have=$(stat -f%z "$f")
    (( have == want )) && return 0
    (( have > want )) && : > "$f" && continue          # corrupted: start this chunk over
    # resume: request only the bytes still missing and append them
    curl -s --max-time 300 -r "$(( start + have ))-$end" "$URL" >> "$f" || true
  done
  echo "chunk $i failed" >&2; return 1
}
export -f fetch; export OUT URL TOTAL CHUNK
N=$(( (TOTAL + CHUNK - 1) / CHUNK ))
seq 0 $(( N - 1 )) | xargs -P 4 -I{} bash -c 'fetch {}'
cat "$OUT"/parts/* > "$OUT/L3Cube-HingCorpus_roman.tar.gz"
[[ $(stat -f%z "$OUT/L3Cube-HingCorpus_roman.tar.gz") -eq $TOTAL ]] && rm -r "$OUT/parts" && echo "done: $TOTAL bytes"
