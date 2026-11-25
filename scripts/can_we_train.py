"""WHAT CAN WE TRAIN ON RIGHT NOW? - the decision table.

WHY THIS FILE
-------------
It has been three days of fixing the corpus build. The GPU quota is
still 120h untouched. So the question is NOT "is the build perfect?" - it
is "what can we attach to the training kernels RIGHT NOW, and what does
waiting buy us?"

This compares, per source:
  - the tokens in the ALREADY-BUILT corpus (downloaded locally)
  - the tokens the CURRENTLY-RUNNING build will produce
and answers: can we train on what we have?

THE TRAINING REQUIREMENT
------------------------
Each arm trains on a MIX-PRESERVING 178M-token sample:
    fineweb 40% | python 10% | wikipedia 10%
    instructions 15% | stories 10% | drills 15%

train/budget.py redistributes any shortfall (capped at +25% relative),
so a corpus with less than 178M total still trains - the mix shifts a
little and the report says by how much.

The real question is the INSTRUCTIONS shard, because ARM 3 (the SFT) is
the unlock and it needs instruction data:
    ARM 3 needs ~26M instruction tokens (131M SFT tokens at 20%).

Run:
    py -3.13 scripts/can_we_train.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MIX = {
    "fineweb": 0.40, "python": 0.10, "wikipedia": 0.10,
    "instructions": 0.15, "stories": 0.10, "drills": 0.15,
}
BUDGET = 178_416_000
SFT_NEED = 26_000_000

DL = ROOT / "_corpus_dl"


def built_tokens(src: str) -> int:
    """The tokens in the downloaded shards for this source."""
    total = 0
    for p in DL.glob(f"{src}/**/shard_{src}_train_u16.bin"):
        total += p.stat().st_size // 2
    for p in DL.glob(f"{src}/**/shard_{src}_eval_u16.bin"):
        total += p.stat().st_size // 2
    return total


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    print("=" * 76)
    print("WHAT CAN WE TRAIN ON RIGHT NOW?")
    print("=" * 76)
    print()

    have = {}
    for src in MIX:
        t = built_tokens(src)
        have[src] = t
    total = sum(have.values())

    print(f"  {'source':16s} {'tokens':>14s} {'spec':>6s} {'share':>8s} "
          f"{'status'}")
    print("  " + "-" * 66)
    for src in sorted(have, key=lambda s: -have[s]):
        t = have[src]
        share = t / total if total else 0
        spec = MIX[src]
        ratio = share / spec if spec else 0
        ok = ratio >= 0.75
        print(f"  {src:16s} {t:>14,} {spec:>5.0%} {share:>7.1%} "
              f"{ratio:>7.2f}x  {'OK' if ok else 'SHORT'}")
    print("  " + "-" * 66)
    print(f"  {'TOTAL':16s} {total:>14,}")
    print()

    # ---- can the budget be met? -----------------------------------------
    print("  THE MIX-PRESERVING BUDGET")
    print("  " + "-" * 66)
    if total >= BUDGET:
        print(f"    {total:,} >= {BUDGET:,}  -> the budget IS met.")
        # what mix do we get?
        seqs = BUDGET // 1024
        alloc = {}
        for src, share in MIX.items():
            alloc[src] = min(int(seqs * share),
                             have[src] // 1024)
        leftover = seqs - sum(alloc.values())
        # redistribute, capped
        cap = {s: int(seqs * MIX[s] * 1.25) for s in MIX}
        for _ in range(12):
            if leftover <= 0:
                break
            elig = {s for s in MIX
                    if have[s] // 1024 - alloc[s] > 0
                    and cap[s] - alloc[s] > 0}
            if not elig:
                break
            ws = sum(MIX[s] for s in elig)
            placed = 0
            give = {}
            for s in elig:
                take = min(int(leftover * MIX[s] / ws),
                           have[s] // 1024 - alloc[s],
                           cap[s] - alloc[s])
                give[s] = take
                placed += take
            if placed == 0:
                break
            for s, take in give.items():
                alloc[s] += take
            leftover -= placed
        got_total = sum(alloc.values())
        print(f"    placed {got_total * 1024:,} of {BUDGET:,} tokens")
        print(f"    {'source':16s} {'spec':>6s} {'got':>8s} {'ratio':>8s}")
        for src in MIX:
            got = alloc[src] * 1024
            spec_t = int(BUDGET * MIX[src])
            r = (got / spec_t) if spec_t else 0
            flag = "" if 0.75 <= r <= 1.25 else "  <-- OFF SPEC"
            print(f"    {src:16s} {MIX[src]:>5.0%} "
                  f"{got/BUDGET if BUDGET else 0:>7.1%} {r:>7.2f}x{flag}")
    else:
        print(f"    {total:,} < {BUDGET:,}  -> SHORT by "
              f"{BUDGET - total:,}")
        print(f"    The budget would be scaled down to {total:,}.")
    print()

    # ---- the SFT question ------------------------------------------------
    print("  THE SFT QUESTION (ARM 3 - the unlock)")
    print("  " + "-" * 66)
    instr = have.get("instructions", 0)
    print(f"    instructions available: {instr:,}")
    print(f"    ARM 3 wants:             {SFT_NEED:,}")
    if instr >= SFT_NEED:
        print(f"    -> ENOUGH. ARM 3 can run now.")
    elif instr > 0:
        print(f"    -> {instr/SFT_NEED:.0%} of what ARM 3 wants.")
        print(f"       ARM 3 could run on {instr:,} tokens (a smaller SFT),")
        print(f"       or we wait for the rebuild.")
    else:
        print(f"    -> NONE. ARM 3 must wait.")
    print()

    # ---- the verdict ------------------------------------------------------
    print("  THE VERDICT")
    print("  " + "-" * 66)
    if total >= BUDGET and instr > 0:
        print("    WE CAN TRAIN NOW.")
        print()
        print("    ARMS 1, 2, 4 (pretrain): attach what we have.")
        print(f"      {total:,} tokens across 6 sources.")
        print("    ARM 3 (SFT): attach the instructions shard we have.")
        print(f"      {instr:,} tokens.")
        print()
        print("    The rebuild continues in the background and we can")
        print("    REPLACE the datasets when it lands - the training")
        print("    kernels read the shards at startup, so a later run")
        print("    gets the better corpus.")
    else:
        print("    NOT YET. We need the corpus to land.")
    print()


if __name__ == "__main__":
    main()
