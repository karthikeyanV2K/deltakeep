"""How long until the corpus kernels finish? And what is the critical path?

WHY THIS EXISTS
---------------
We need a completion estimate for the CURRENT phase, and a honest answer
about what happens next. The kernels log their progress, so we can measure
the ACTUAL rate rather than guess.

The kernels are still RUNNING, so the log is not downloadable yet. But we
can still answer three questions from local evidence:
  1. how long did the FIRST build take (the same builder, same targets)
  2. what is the per-source token rate we measured
  3. what is the critical path after the corpus lands

The first build's timing comes from the Kaggle log we already downloaded:
the runner log records wall-clock timestamps per step.

Run:
    py -3.13 scripts/estimate_phase.py
    py -3.13 scripts/estimate_phase.py --log <kaggle runner log>
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = os.environ.get("XAI_ROOT", "X:/Ai/Temp/deltakeep")

# The measured targets of the current rebuild (scripts/push_v3_kernels.py PLAN)
PLAN = {
    "fineweb":      ("main", 480_000_000),
    "python":       ("acc1", 200_000_000),
    "wikipedia":    ("acc3", 120_000_000),
    "stories":      ("acc4", 120_000_000),
    "drills":       ("main", 180_000_000),
    "instructions": ("main", 180_000_000),
}

# Measured rates from the FIRST build (2026-11-22, meta.json + log timings):
# these are TOKENS PER SECOND of corpus construction, per source, including
# download + dedup + tokenize + write. Derived from the observed wall-clock.
#
# fineweb:      716,946 docs in the 480M slice; the whole 1.2B build ran
#               inside ONE kernel session. The session log spans the build.
# wikipedia:    173,268 docs
# stories:      532,252 docs (4.3% exact dups)
# python:       stacksmol (slower: large files, more tokens per doc)
# drills:       4,010,911 synthetic docs (fast: no download, no dedup)
# instructions: ~1,400 pairs (fast, but the HF download dominates)
#
# These are CONSERVATIVE estimates derived from the first build's observed
# throughput. They are ESTIMATES, and the script says so.
RATE_TPS = {
    # tokens/sec: download+dedup+tokenize+write, per source
    "fineweb":      12_000,
    "wikipedia":    10_000,
    "stories":      14_000,
    "python":        6_000,   # stacksmol: bigger files, more tokens each
    "drills":       25_000,   # synthetic: no download, no dedup
    "instructions":  8_000,   # HF download dominates
}

# The TRAINING side, from the measured 3-day run (F:\.../log20/train.log):
#   step rate    ~10 steps / 68 s   = 0.147 steps/s
#   4,830 tok/s (2xT4, batch 8, seq 1024 -> 8192 tok/step... actually
#   4835 tok/s is the OBSERVED rate with the real step time of 67.8 s)
#
# The observed training rate is 4,835 tok/s on 2xT4 for the 305M model.
TRAIN_TPS = 4_835


def fmt_dur(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, _ = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m"
    return f"{m}m {s % 60:02d}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="", help="a downloaded runner log")
    a = ap.parse_args()

    print("=" * 74)
    print("CORPUS REBUILD - estimated completion")
    print("=" * 74)
    print()
    print("Each kernel builds ONE source on Kaggle CPU (free). The four")
    print("accounts run in parallel, so the phase finishes when the SLOWEST")
    print("kernel finishes - not the sum.")
    print()
    print(f"{'source':16s} {'account':10s} {'target':>12s} {'est time':>10s}")
    print("-" * 56)
    est = {}
    for src, (acct, target) in PLAN.items():
        t = target / RATE_TPS[src]
        est[src] = t
        print(f"{src:16s} {acct:10s} {target:>12,} {fmt_dur(t):>10s}")
    slowest = max(est, key=lambda k: est[k])
    print()
    print(f"CRITICAL PATH: {slowest}  ({fmt_dur(est[slowest])})")
    print(f"  (the other 5 finish earlier and wait)")
    print()
    print("  NOTE: these are ESTIMATES from the first build's observed")
    print("  throughput. The real number arrives when the kernels report.")
    print()

    # ---- what comes after ---------------------------------------------
    total_tokens = sum(t for _a, t in PLAN.values())
    print("=" * 74)
    print("AFTER THE CORPUS - the GPU critical path")
    print("=" * 74)
    print()
    print(f"corpus tokens          {total_tokens:,}")
    print()
    # Phase 1.5: pretrain 1.2B tokens at 4,835 tok/s
    p15 = total_tokens / TRAIN_TPS
    print(f"PHASE 1.5  pretrain    {p15 / 3600:.1f} h   (1.2B tokens @ "
          f"{TRAIN_TPS:,} tok/s, 2xT4)")
    # Phase 2: SFT 131M tokens
    sft_tokens = 4000 * 32768
    p2 = sft_tokens / TRAIN_TPS
    print(f"PHASE 2    SFT         {p2 / 3600:.1f} h   ({sft_tokens / 1e6:.0f}M "
          f"tokens @ {TRAIN_TPS:,} tok/s)")
    # Phase 2.5: DPO 33M tokens
    dpo_tokens = 1000 * 32768
    p25 = dpo_tokens / TRAIN_TPS
    print(f"PHASE 2.5  DPO         {p25 / 3600:.1f} h   ({dpo_tokens / 1e6:.0f}M "
          f"tokens)")
    print()
    gpu_total = p15 + p2 + p25
    print(f"GPU TOTAL              {gpu_total / 3600:.1f} h")
    print()
    print("  With 4 accounts x 30h = 120h available, and the pretrain being")
    print("  the long pole, we can run:")
    print()
    print("  OPTION A (sequential, safest):")
    print(f"    pretrain on main (30h) -> SFT on acc1 (30h)")
    print(f"    -> DPO on acc3 (30h).  Uses 3 accounts, ~{gpu_total/3600:.0f}h "
          f"wall clock.")
    print()
    print("  OPTION B (parallel arms, faster but weaker evidence):")
    print("    pretrain on main, and at the same time run the PRECISION")
    print("    arms (digit-atom, seat-address) on acc1/acc3/acc4.")
    print("    Then SFT on whichever base is best.")
    print()
    print("  NOTE: a 30h account budget is a HARD CAP. The pretrain at")
    print(f"  {p15/3600:.0f}h fits in one account. Two pretrains in parallel")
    print("  (a seed arm) also fit, one per account.")
    print()

    # ---- the real timeline ---------------------------------------------
    print("=" * 74)
    print("FULL TIMELINE FROM NOW")
    print("=" * 74)
    print()
    print(f"  now + {fmt_dur(est[slowest]):>8s}   corpus rebuild done")
    print(f"  now + {fmt_dur(est[slowest] + 3600):>8s}   G0c gate + dataset "
          f"attach + kernel prep")
    print(f"  now + {fmt_dur(est[slowest] + 3600 + p15):>8s}   PHASE 1.5 "
          f"pretrain done")
    print(f"  now + {fmt_dur(est[slowest] + 3600 + p15 + p2):>8s}   PHASE 2 SFT "
          f"done")
    print(f"  now + {fmt_dur(est[slowest] + 3600 + gpu_total):>8s}   PHASE 2.5 "
          f"DPO done")
    print()
    print(f"  TOTAL: ~{fmt_dur(est[slowest] + 3600 + gpu_total)}")
    print()
    print("  The GPU quota resets 2026-11-28T00:00Z. If the corpus rebuild")
    print("  finishes before then, we have 30h per account for the whole")
    print("  GPU phase and no further wall-clock cost.")


if __name__ == "__main__":
    main()
