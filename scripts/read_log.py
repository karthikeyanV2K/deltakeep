"""Read a Kaggle kernel log (JSON lines) and print it cleanly."""
import json
import sys
from pathlib import Path

p = Path(sys.argv[1])
text = p.read_text(encoding="utf-8", errors="replace")
records = []
# the file is a JSON array OR json lines - handle both
try:
    j = json.loads(text)
    if isinstance(j, list):
        records = j
except json.JSONDecodeError:
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            records.append({"data": line})

for r in records:
    d = (r.get("data") or "").rstrip()
    if d:
        print(d)
