"""How many instruction pairs are EXACT duplicates, and how many tokens does
the dedup cost?  (measurement only - touches nothing)"""
import hashlib
import json
from collections import Counter
from pathlib import Path

cands = [Path("data/v3/instruction_pairs.jsonl"),
         Path("data/v3/instruction_pairs.v3new.jsonl")]
p = next((c for c in cands if c.exists()), None)
if p is None:
    raise SystemExit("no pairs file")
print("pairs file:", p, f"{p.stat().st_size:,} B")

seen: Counter = Counter()
lens: Counter = Counter()
tot = 0
with open(p, encoding="utf-8") as fh:
    for line in fh:
        try:
            rec = json.loads(line)
        except Exception:
            continue
        x = rec.get("x", "")
        tot += 1
        h = hashlib.md5(x.encode("utf-8")).hexdigest()
        seen[h] += 1
        lens[h] += len(x)

uniq = len(seen)
dup_rows = tot - uniq
# tokens lost by exact dedup, in characters (a proxy: the token count is
# proportional, and the builder's own numbers give the exact ratio later)
chars_total = sum(lens.values())
chars_unique = sum(v for v in lens.values())
print(f"total pairs       : {tot:,}")
print(f"unique pairs      : {uniq:,}")
print(f"duplicate rows    : {dup_rows:,} ({dup_rows / max(1, tot):.2%})")
print(f"chars total       : {chars_total:,}")
print(f"chars if deduped  : {chars_unique:,} "
      f"({chars_unique / max(1, chars_total):.2%} kept)")
print("top repeat counts :", seen.most_common(5))
