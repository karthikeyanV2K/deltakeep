import json
import sys
from pathlib import Path

m = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for s in m.get("sources", []):
    name = s.get("source", "?")
    tok = s.get("tokens", 0)
    docs = s.get("docs", 0)
    sub = s.get("subsources", "-")
    print(f"{name:16s} tokens={tok:>12,}  docs={docs:>8,}  subsources={sub}")
    if isinstance(sub, dict):
        for k, v in sorted(sub.items()):
            print(f"                 {k}: {v:,}")
