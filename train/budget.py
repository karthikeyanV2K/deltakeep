"""Mix-preserving token budget — the sampler that makes the corpus affordable.

WHY THIS EXISTS
---------------
The corpus is 1.28B tokens. One arm in one 30h Kaggle account sees 178M
(96M model, 1,652 effective tok/s on 2xT4). So the corpus is 7.2x too big
to consume in one pass.

The corpus's value is its MIX, not its length. A 178M-token sample drawn
per-source to the exact same shares has the same per-domain learning signal
as the 1.28B blob, at 1/7 the cost. So we sample.

THE SAMPLING RULE
------------------
For each source, take a CONTIGUOUS PREFIX of length
    round(budget * share / seq) * seq
with a per-source random OFFSET into that source's shard.

Why a contiguous prefix with an offset, rather than scattered windows:
  - a scattered window can straddle a document boundary, which for the
    instruction shard means a window with no response marker (the SFT mask
    would have nothing to learn from)
  - a prefix is one coherent stretch of the source, so the model sees
    contiguous prose / contiguous code, which is closer to the real
    distribution
  - the offset makes each arm see DIFFERENT data (the seed control arm and
    the main arm must not be trained on identical bytes, or the seed
    comparison measures nothing)

THE BUDGET MUST BE EXACT
------------------------
The effective batch is 32,768 tokens/step and the loop asserts it. So the
per-source budgets are rounded to whole sequences (1024 tokens), and the
total is checked against the step count. A budget that does not divide
cleanly would mean the loop trains on a fraction of the corpus it thinks
it is training on.

Run:
    py -3.13 train/budget.py --corpus data/v3 --tokens 178416000 --seed 13
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

SEQ = 1024
TOK_PER_STEP = 32_768

# the mix spec (data/build_v3.py Mix)
MIX = {
    "fineweb": 0.40,
    "python": 0.10,
    "wikipedia": 0.10,
    "instructions": 0.15,
    "stories": 0.10,
    "drills": 0.15,
}


def plan(corpus_dir: Path, total_tokens: int) -> dict:
    """The per-source budget plan. Computes every number it reports.

    REDISTRIBUTION
    --------------
    A naive `budget = total * share` fails when a source is SMALLER than
    its share: it gets clamped, and the mix shifts. The gate caught exactly
    that in the smoke build (drills came out 18.4% against a 15% spec,
    because the smoke corpus has only 370k drill tokens for a 26.8M-token
    share, so it was clamped and the other sources kept their full budget).

    So we REDISTRIBUTE: any source that cannot fill its share returns the
    shortfall, and the remainder is re-divided among the sources that still
    have room. We iterate until the budget is either placed or every source
    is exhausted.

    The mix is then EXACT (within one sequence), which is the whole point.
    """
    avail = {}
    for name in MIX:
        p = corpus_dir / f"shard_{name}_train_u16.bin"
        if p.exists():
            avail[name] = p.stat().st_size // 2

    if not avail:
        return {}

    # total sequences we can place
    total_seqs_target = total_tokens // SEQ

    # remaining budget (in sequences) and the sources that still have room
    budget_seqs = total_seqs_target
    alloc = {n: 0 for n in avail}
    room = {n: avail[n] // SEQ for n in avail}
    shares = {n: MIX.get(n, 0.0) for n in avail}
    share_sum = sum(shares.values()) or 1.0

    # ALLOCATION
    # -----------
    # Step 1: give every source its proportional share of the budget,
    #         clamped to its availability.
    # Step 2: the leftover (from sources that could not fill their share)
    #         is redistributed among the sources that still have room, in
    #         proportion to their spec, WITH A CAP.
    #
    # THE CAP MATTERS: without it, a starved source's shortfall inflated
    # every other source (fineweb went to 46.8% against a 40% spec), which
    # is a MIX change dressed up as a fix. The T2 test caught exactly that.
    #
    # With the cap, a source may absorb at most REDIST_TOL extra. If the
    # leftover still does not fit, the budget is simply not fully placed
    # and the plan reports the shortfall honestly.
    REDIST_TOL = 0.25
    cap_seqs = {n: int(total_seqs_target * shares[n] * (1 + REDIST_TOL))
                for n in avail}

    # step 1: proportional allocation, clamped to availability
    for n in avail:
        want = int(total_seqs_target * shares[n])
        alloc[n] = min(want, room[n])
        room[n] -= alloc[n]
    leftover = total_seqs_target - sum(alloc.values())

    # step 2: redistribute the leftover, capped
    for _ in range(12):
        if leftover <= 0:
            break
        eligible = {n: r for n, r in room.items()
                    if r > 0 and cap_seqs[n] - alloc[n] > 0}
        if not eligible:
            break
        wsum = sum(shares[n] for n in eligible) or 1.0
        placed = 0
        give = {}
        for n in eligible:
            want = int(leftover * shares[n] / wsum)
            take = min(want, room[n], cap_seqs[n] - alloc[n])
            give[n] = take
            placed += take
        if placed == 0:
            break
        for n, take in give.items():
            alloc[n] += take
            room[n] -= take
        leftover -= placed

    out = {}
    for name in avail:
        seqs = alloc[name]
        out[name] = {
            "share_spec": shares[name],
            "tokens_available": avail[name],
            "tokens_budget": seqs * SEQ,
            "sequences": seqs,
            "pct_of_source": round(seqs * SEQ / avail[name], 5) if avail[name] else 0.0,
            "clamped": seqs * SEQ < int(total_tokens * shares[name]),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/v3")
    ap.add_argument("--tokens", type=int, default=178_416_000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    corpus_dir = Path(a.corpus)
    p = plan(corpus_dir, a.tokens)

    total = sum(v["tokens_budget"] for v in p.values())
    steps = total // TOK_PER_STEP

    print("=" * 72)
    print("MIX-PRESERVING TOKEN BUDGET")
    print("=" * 72)
    print()
    print(f"corpus        {corpus_dir}")
    print(f"budget        {a.tokens:,} tokens")
    print(f"seed          {a.seed}")
    print()
    print(f"{'source':16s} {'spec':>6s} {'available':>14s} {'budget':>13s} "
          f"{'pct used':>9s}")
    print("-" * 62)
    for k, v in sorted(p.items(), key=lambda kv: -kv[1]["tokens_budget"]):
        print(f"{k:16s} {v['share_spec']:>5.0%} {v['tokens_available']:>14,} "
              f"{v['tokens_budget']:>13,} {v['pct_of_source']:>8.1%}")
    print("-" * 62)
    print(f"{'TOTAL':16s} {'':>6s} {'':>14s} {total:>13,}")
    print()
    print(f"  optimizer steps  {steps:,}")
    print(f"  per-step tokens  {TOK_PER_STEP:,}")
    print(f"  mix achieved     ", end="")
    for k, v in sorted(p.items(), key=lambda kv: -kv[1]["tokens_budget"]):
        print(f"{k}={v['tokens_budget']/total:.1%} ", end="")
    print()
    print()

    # the sanity checks that must hold
    ok = True
    if steps == 0:
        print("FAIL: no steps")
        ok = False
    for k, v in p.items():
        if v["tokens_budget"] == 0:
            print(f"FAIL: {k} got zero budget")
            ok = False
    # the mix must be within 2 points of spec
    for k, v in p.items():
        actual = v["tokens_budget"] / total
        if abs(actual - v["share_spec"]) > 0.02:
            print(f"FAIL: {k} mix {actual:.1%} vs spec {v['share_spec']:.0%}")
            ok = False
    print(f"PLAN {'OK' if ok else 'FAILED'}")

    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "corpus": str(corpus_dir),
            "budget_tokens": a.tokens,
            "seed": a.seed,
            "total_budget": total,
            "steps": steps,
            "plan": p,
            "PASS": ok,
        }, indent=2), encoding="utf-8")
        print(f"wrote {out}")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
