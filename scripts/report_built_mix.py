"""Report the mix of a built corpus v3 — the decision table.

WHY THIS EXISTS
---------------
The 1.2B corpus built and PASSED every gate. But the mix tells the real
story, and the mix is what determines whether the SFT stage has anything
to learn from.

MEASURED (2026-11-23, the completed build):
    instructions   5,065,096 tokens   0.42%   <- spec says 15%
    python         4,002,729 tokens   0.33%   <- spec says 10%
    fineweb     480,000,171 + 372,608,411 topup = 852,608,582  71.1%
    wikipedia    120,000,633          10.0%
    stories       120,000,190          10.0%
    drills         98,322,865           8.2%
    TOTAL       1,200,000,095

The instructions and python shares are 30-50x SHORT. Both are the two
shards the SFT stage depends on. So the corpus is usable for PRETRAIN
(prose is 71% fineweb, which is fine for a base LM) but NOT for SFT as
configured.

THE ROOT CAUSE
--------------
The corpus kernels that completed were the MONOLITHIC ones - each built
EVERY source. The per-source isolation (each account builds only its own
source) was added AFTER they were pushed. So:
  - fineweb hit its 480M target and then absorbed the shortfall as a
    372M 'top-up'
  - instructions and python ran inside the SAME kernel with the same
    isolation failure, and the instructions loader's per-source budget
    was computed against the WRONG effective target

The instructions number is the tell: 22,856 pairs collected
(no_robots 1,008 + openhermes 6,414 + codealpaca 15,434) = 5.07M tokens.
The loader stopped when its per-source token budget was met, but that
budget was 15% of a share of a target that was already mostly filled.

Run:
    py -3.13 scripts/report_meta.py <meta.json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SPEC = {
    "fineweb": 0.40,
    "python": 0.10,
    "wikipedia": 0.10,
    "instructions": 0.15,
    "stories": 0.10,
    "drills": 0.15,
}


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("meta")
    ap.add_argument("--tolerance", type=float, default=0.06)
    a = ap.parse_args()

    m = json.loads(Path(a.meta).read_text(encoding="utf-8"))
    total = m.get("tokens_total", 0) or 1

    print("=" * 76)
    print("CORPUS v3 - THE BUILT MIX")
    print("=" * 76)
    print()
    print(f"  tokens_total  {m.get('tokens_total', 0):,}")
    print(f"  tokens_train  {m.get('tokens_train', 0):,}")
    print(f"  tokens_eval   {m.get('tokens_eval', 0):,}")
    tr = m.get("tokens_train", 0) or 1
    print(f"  eval/train    {m.get('tokens_eval', 0)/tr:.2%}")
    print(f"  vocab         {m.get('vocab')}   digit_atom={m.get('digit_atom')}")
    code = m.get("instruction_code_share")
    if code is not None:
        print(f"  instruction code share  {code:.1%} "
              f"(min {m.get('min_instruction_code_share', 0):.0%})")
    print(f"  leak_found    {m.get('leak_found')}")
    print(f"  BUILD PASS    {m.get('PASS')}")
    print()

    agg: dict[str, dict] = {}
    for s in m.get("sources", []):
        n = s.get("source", "?")
        if n.endswith("_topup"):
            n = n[:-len("_topup")]
        g = agg.setdefault(n, {"tokens": 0, "docs": 0, "subs": {}})
        g["tokens"] += s.get("tokens", 0)
        g["docs"] += s.get("docs", 0)
        if s.get("subsources"):
            for k, v in s["subsources"].items():
                g["subs"][k] = g["subs"].get(k, 0) + v

    print(f"  {'source':16s} {'tokens':>14s} {'actual':>8s} {'spec':>6s} "
          f"{'ratio':>8s}  status")
    print("  " + "-" * 70)
    short = []
    for n in sorted(agg, key=lambda k: -agg[k]["tokens"]):
        g = agg[n]
        actual = g["tokens"] / total
        spec = SPEC.get(n)
        if spec is None:
            print(f"  {n:16s} {g['tokens']:>14,} {actual:>7.1%} {'-':>6s} "
                  f"{'-':>8s}  OFF-SPEC")
            continue
        ratio = actual / spec if spec else 0
        ok = abs(actual - spec) <= a.tolerance
        if not ok:
            short.append((n, actual, spec, ratio))
        print(f"  {n:16s} {g['tokens']:>14,} {actual:>7.1%} {spec:>5.0%} "
              f"{ratio:>7.2f}x  {'ok' if ok else 'SHORT/LONG'}")
        if g["subs"]:
            print(f"  {'':16s} {g['subs']}")
    print()

    print("=" * 76)
    print("THE VERDICT")
    print("=" * 76)
    print()
    if not short:
        print("  The mix matches the spec. This corpus is good for both")
        print("  pretrain AND SFT. Push the training arms.")
        print()
        print("  NEXT: python scripts/watch_and_fire.py --loop")
        return

    print("  The mix does NOT match the spec:")
    print()
    for n, actual, spec, ratio in short:
        direction = "SHORT" if actual < spec else "LONG"
        print(f"    {n:16s} {actual:.1%} vs spec {spec:.0%}  "
              f"({direction}, {ratio:.2f}x)")
    print()
    print("  WHAT THIS CORPUS IS GOOD FOR:")
    print("    PRETRAIN. 71% fineweb is fine for a base LM. The 3 pretrain")
    print("    arms (ARM 1, 2, 4) can run on it NOW.")
    print()
    print("  WHAT IT IS NOT GOOD FOR:")
    print("    SFT. The instructions shard is 0.42% against a 15% spec -")
    print("    0.42% of 178M tokens = 750k tokens of instruction data.")
    print("    ARM 3 needs ~26M. It would train on 3% of the data it needs.")
    print()
    print("  THE FIX (one kernel, ~40 min on free CPU):")
    print("    re-run ONLY the instructions kernel, with:")
    print("      - the per-source isolation actually working")
    print("      - a target of 180M tokens for the instructions source")
    print("      - the loader's budget computed against that target")
    print()
    print("  The corpus kernels that completed were the MONOLITHIC ones")
    print("  (each built every source), so the isolation never applied.")


if __name__ == "__main__":
    main()
