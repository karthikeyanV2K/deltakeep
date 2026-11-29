"""Diagnose the deltakeep pretrain arms.

Three questions, all read-only:

  1. Did the checkpoint dataset upload fail in ALL THREE arms, and with the
     same error? (the runner waits for ARM1_CKPT, so one failure blocks the
     whole pipeline)
  2. What did the loss actually do? (the s13 log shows loss RISING from 6 to
     ~40 and settling near 25 - is that divergence, or is the reported
     number not a per-token cross-entropy?)
  3. How does the CORPUS kernel create its dataset? (the six corpus datasets
     exist, so that kernel's create call WORKS - its pattern is the one to
     copy)

Read-only: only reads logs and local sources.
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


print("=" * 76)
print("1. the checkpoint upload in each arm")
print("=" * 76)
for arm in ("pretrain-s13", "pretrain-s7331", "pretrain-seat"):
    p = KAG / f"_log_{arm}.json"
    if not p.exists():
        print(f"  {arm}: (log not downloaded yet)")
        continue
    t = log_text(p)
    m = re.search(r"DATASET_CREATE \(checkpoint\) rc (\d+)", t)
    stage = re.findall(r"staged latest\.pt ([\d.]+) MB", t)
    done = re.findall(r"\[pretrain\] done at step (\d+)", t)
    err = ""
    if m and m.group(1) != "0":
        j = t.find("DATASET_CREATE")
        err = t[j:j + 900]
    print(f"  {arm}: rc={m.group(1) if m else '?'}  staged={stage}  "
          f"done_step={done}")
    if err:
        key = [ln for ln in err.splitlines()
               if ("No module named" in ln or "kaggle" in ln.lower()
                   or "Error" in ln or "error" in ln)]
        for ln in key[:6]:
            print(f"      {ln.strip()[:150]}")

print()
print("=" * 76)
print("2. the loss trajectory (is it divergence?)")
print("=" * 76)
for arm in ("pretrain-s13", "pretrain-s7331", "pretrain-seat"):
    p = KAG / f"_log_{arm}.json"
    if not p.exists():
        continue
    t = log_text(p)
    losses = [(int(s), float(v)) for s, v in
              re.findall(r"step (\d+)/\d+ loss ([\d.]+)", t)]
    if not losses:
        print(f"  {arm}: no loss lines")
        continue
    first = losses[0]
    peak = max(losses, key=lambda x: x[1])
    last = losses[-1]
    print(f"  {arm}: first step {first[0]} loss {first[1]:.3f} | "
          f"peak step {peak[0]} loss {peak[1]:.3f} | "
          f"last step {last[0]} loss {last[1]:.3f}  ({len(losses)} lines)")

print()
print("=" * 76)
print("3. HOW DOES THE CORPUS KERNEL CREATE ITS DATASET? (the working pattern)")
print("=" * 76)
for f in sorted(KAG.glob("v3-*/kernel.py")):
    t = f.read_text(encoding="utf-8", errors="replace")
    print(f"  --- {f.parent.name} ---")
    for m in re.finditer(r"[^\n]*datasets[^\n]*create[^\n]*", t):
        print(f"      {m.group(0).strip()[:160]}")
    for m in re.finditer(r"[^\n]*kaggle[^\n]*(datasets|api)[^\n]*", t):
        s = m.group(0).strip()
        if "create" not in s and "import" not in s:
            print(f"      {s[:160]}")
    break

print()
print("  the PRETRAIN kernel's call (the failing one):")
t = (KAG / "dk-pretrain-s13" / "kernel.py").read_text(encoding="utf-8",
                                                       errors="replace")
for m in re.finditer(r"[^\n]*-m[^\n]*kaggle[^\n]*", t):
    print(f"      {m.group(0).strip()[:160]}")
for m in re.finditer(r"[^\n]*KAGGLE_API_TOKEN[^\n]*", t):
    print(f"      {m.group(0).strip()[:160]}")
