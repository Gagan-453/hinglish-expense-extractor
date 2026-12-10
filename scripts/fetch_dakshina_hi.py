"""Stream Google's Dakshina tar and keep only the Hindi romanization lexicons.

Dakshina (CC BY-SA 4.0): each lexicon line is  <devanagari> TAB <roman> TAB <count>,
where count = how many annotators chose that romanization. The tar is
uncompressed, so we read it as a stream and stop once the Hindi files are done.

    curl -sL https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar \
      | uv run python -I scripts/fetch_dakshina_hi.py data/external/dakshina
"""

import sys
import tarfile
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
seen_hi = False
with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as tar:
    for m in tar:
        is_hi = "/hi/lexicons/" in m.name
        if is_hi and m.isfile():
            seen_hi = True
            data = tar.extractfile(m).read()
            (out / Path(m.name).name).write_bytes(data)
            print("kept", Path(m.name).name, len(data), flush=True)
        elif seen_hi and "/hi/" not in m.name:
            break  # past the Hindi directory: stop downloading
