"""Print the tail of a Kaggle kernel log, de-JSONified.

The Kaggle CLI's `kernels logs` output is a stream of JSON-ish lines with a
"data" field. This extracts the plain text so it can be read.

Read-only.
"""
import json
import pathlib
import sys

src = pathlib.Path(sys.argv[1])
t = src.read_text(encoding="utf-8", errors="replace")
chunks = []
for line in t.splitlines():
    s = line.strip()
    # The Kaggle CLI prints a JSON ARRAY: the first line starts with "[{"
    # and every later line starts with ",". The first line therefore holds
    # the EARLIEST chunk - which is exactly where the startup gates print
    # (G0k, G0d). A parser that only strips "," silently drops the first
    # chunk, and with it the first gate's verdict.
    if s.startswith("["):
        s = s[1:]
    s = s.lstrip(",")
    if not s.startswith("{"):
        continue
    try:
        o = json.loads(s)
    except Exception:
        continue
    d = o.get("data")
    if isinstance(d, str):
        chunks.append(d)
text = "".join(chunks)

needle = sys.argv[2] if len(sys.argv) > 2 else "DATASET_CREATE"
i = text.find(needle)
if i < 0:
    print(f"needle {needle!r} not found; tail follows:")
    print(text[-4000:])
else:
    back = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    print(text[max(0, i - back):i + 2500])
