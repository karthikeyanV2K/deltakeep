"""Analyse a built corpus v3 meta.json — the mix report.

WHY THIS EXISTS
---------------
`meta.json` is the manifest the builder writes. It is the raw record of what
was actually built, and reading it by hand misses things. This script turns
it into the report we actually make decisions from:

  - the REAL mix vs the SPEC mix (per source, with the delta)
  - which sources are over/under target
  - the duplicate ratios per source (and whether any source breaks its gate)
  - the eval/train ratio
  - the PASS/FAIL and WHY

Run:
    py -3.13 scripts/report_meta.py _logs/data/v3/meta.json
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

    print(f"corpus: {a.meta}")
    print(f"  tokens_total  {m.get('tokens_total', 0):,}")
    print(f"  tokens_train  {m.get('tokens_train', 0):,}")
    print(f"  tokens_eval   {m.get('tokens_eval', 0):,}")
    tr = m.get("tokens_train", 0) or 1
    ev = m.get("tokens_eval", 0) or 1
    print(f"  eval/train    {ev/tr:.2%}")
    print(f"  vocab         {m.get('vocab')}   digit_atom={m.get('digit_atom')}")
    code = m.get("instruction_code_share")
    if code is not None:
        print(f"  instruction code share  {code:.1%} "
              f"(min {m.get('min_instruction_code_share', 0):.0%})")

    print()
    print("MIX (actual vs spec)")
    print(f"  {'source':22s} {'tokens':>14s} {'actual':>8s} {'spec':>7s} "
          f"{'delta':>8s}  status")
    print("  " + "-" * 72)
    # group the fineweb family (fineweb + fineweb_topup are the same source)
    agg: dict[str, dict] = {}
    for s in m.get("sources", []):
        n = s.get("source", "?")
        if n.endswith("_topup"):
            n = n[:-len("_topup")]
        g = agg.setdefault(n, {"tokens": 0, "docs": 0, "subsources": {}})
        g["tokens"] += s.get("tokens", 0)
        g["docs"] += s.get("docs", 0)
        if s.get("subsources"):
            for k, v in s["subsources"].items():
                g["subsources"][k] = g["subsources"].get(k, 0) + v
    off_spec = []
    for n in sorted(agg, key=lambda k: -agg[k]["tokens"]):
        g = agg[n]
        actual = g["tokens"] / total
        spec = SPEC.get(n)
        if spec is None:
            print(f"  {n:22s} {g['tokens']:>14,} {actual:>7.1%} {'-':>7s} "
                  f"{'-':>8s}  OFF-SPEC")
            off_spec.append(n)
            continue
        delta = actual - spec
        ok = abs(delta) <= a.tolerance
        print(f"  {n:22s} {g['tokens']:>14,} {actual:>7.1%} {spec:>6.0%} "
              f"{delta:>+7.1%}  {'ok' if ok else 'OFF'}")
        if not ok:
            off_spec.append(n)
        if g["subsources"]:
            print(f"  {'':22s} subsources: {g['subsources']}")

    print()
    print("DUPLICATES (per source)")
    for n, d in sorted(m.get("dedup", {}).items()):
        ex = d.get("exact_ratio", 0)
        nr = d.get("near_ratio", 0)
        flag = ""
        if ex > m.get("max_exact_ratio_allowed", 0.01):
            flag += " EXACT-OVER"
        if nr > m.get("max_near_ratio_allowed", 0.08):
            flag += " NEAR-OVER"
        print(f"  {n:22s} exact {ex:.5f}  near {nr:.5f}  "
              f"docs {d.get('docs_seen', 0):,}{flag}")

    print()
    print(f"leak_found        {m.get('leak_found')}"
          f"  ({m.get('leak_source', '')})")
    print(f"worst_exact_ratio {m.get('worst_exact_ratio')} "
          f"(max {m.get('max_exact_ratio_allowed')})")
    print(f"worst_near_ratio  {m.get('worst_near_ratio')} "
          f"(max {m.get('max_near_ratio_allowed')})")
    print(f"BUILD PASS        {m.get('PASS')}")
    if not m.get("PASS"):
        print()
        print("WHY IT FAILED")
        if m.get("leak_found"):
            print(f"  - eval tail appears in train (source {m.get('leak_source')})")
        if m.get("worst_exact_ratio", 0) > m.get("max_exact_ratio_allowed", 0.01):
            print(f"  - exact-dup ratio {m.get('worst_exact_ratio')} over the gate")
        if m.get("worst_near_ratio", 0) > m.get("max_near_ratio_allowed", 0.08):
            print(f"  - near-dup ratio {m.get('worst_near_ratio')} over the gate")
        if code is not None and code < m.get("min_instruction_code_share", 0.35):
            print(f"  - instruction code share {code:.1%} under the gate")
        if off_spec:
            print(f"  - mix off spec for: {', '.join(off_spec)}")


if __name__ == "__main__":
    main()
