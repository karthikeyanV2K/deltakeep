"""Localise the deltakeep pretrain DIVERGENCE.

The three pretrain arms all report `COMPLETE` but their loss rises from
~10.3 (random-init for a 32,768-token vocabulary: ln(32768) = 10.398) to
41-56 nats and never recovers. `COMPLETE` means the kernel ran the step
schedule, not that training succeeded.

This prints the loss trajectory in detail so the divergence can be pinned to
a step range, and prints the first divergence-adjacent log lines (which
usually carry the real error).

Read-only.
"""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
KAG = ROOT / "kaggle"


def log_text(path):
    t = path.read_text(encoding="utf-8", errors="replace")
    chunks = []
    for line in t.splitlines():
        s = line.strip().lstrip(",")
        if not s.startswith("{"):
            continue
        try:
            o = json.loads(s)
        except Exception:
            continue
        d = o.get("data")
        if isinstance(d, str):
            chunks.append(d)
    return "".join(chunks)


for arm in ("pretrain-s13", "pretrain-s7331", "pretrain-seat"):
    p = KAG / f"_log_{arm}.json"
    if not p.exists():
        continue
    t = log_text(p)
    losses = [(int(s), float(v)) for s, v in
              re.findall(r"step (\d+)/\d+ loss ([\d.]+)", t)]
    print("=" * 76)
    print(f"{arm}: {len(losses)} loss lines")
    print("=" * 76)
    # the first 20
    print("  first 20 logged steps:")
    for s, v in losses[:20]:
        bar = "#" * min(60, int(max(0, v)))
        print(f"    step {s:>5d} loss {v:8.3f} {bar}")
    # the first step where the running loss exceeds random + 2 nats
    thr = 12.4
    first_bad = next((i for i, (s, v) in enumerate(losses) if v > thr), None)
    if first_bad is not None:
        print(f"\n  first logged loss above {thr}: index {first_bad} "
              f"(step {losses[first_bad][0]})")
        lo = max(0, first_bad - 6)
        print("  the 7 lines around it:")
        for s, v in losses[lo:first_bad + 3]:
            print(f"    step {s:>5d} loss {v:8.3f}")
    # every 10th point, to see the shape
    print("\n  shape (every 40th logged line):")
    for s, v in losses[::40]:
        print(f"    step {s:>5d} loss {v:8.3f}")
    print()

print("=" * 76)
print("the log lines BEFORE the first loss print (setup, gates, corpus)")
print("=" * 76)
t = log_text(KAG / "_log_pretrain-s13.json")
i = t.find("step 10/")
print(t[:i][-3000:])
