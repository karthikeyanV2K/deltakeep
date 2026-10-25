import sys, time, os, gc
sys.path.insert(0, "X:/Ai/data")
from build_real import stories_iter, TOK_PATH, SEQ
from tokenizers import Tokenizer
import hashlib

tok = Tokenizer.from_file(str(TOK_PATH))
proc = None
try:
    import psutil
    proc = psutil.Process()
except Exception:
    pass

def rss():
    if proc:
        return f"{proc.memory_info().rss/1e6:,.0f}MB"
    return f"{sum(x.LINE for x in [1]):.0f}"  # no psutil fallback

print("== PHASE A: story stream + tok.encode only, 90s, dedup list grows like seen ==")
seen = set()
n = 0
t0 = time.time()
while time.time() - t0 < 90:
    for txt in stories_iter(max_stories=200000):
        ids = tok.encode(txt).ids
        h = hashlib.blake2b(txt.encode("utf-8", "ignore")[:2000], digest_size=8).digest()
        seen.add(h)
        buf = ids[:SEQ]
        n += 1
        if n % 50000 == 0:
            print(f"  story {n} rss {rss()} seen {len(seen)}", flush=True)
    if n < 200000:
        print("  exhausted small stream", flush=True)
        break
print(f"A done: {n} stories, rss {rss()}, seen {len(seen)}", flush=True)
