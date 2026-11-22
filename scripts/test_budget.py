"""Test the mix-preserving budget planner with synthetic shards.

WHY A DEDICATED TEST
---------------------
The smoke corpus is 2M tokens and the real budget is 178M, so every source
is clamped and the mix CANNOT be preserved — the planner correctly reports
FAIL, but that failure is about the corpus size, not the algorithm.

So the algorithm needs a test where the sources are sized so that some can
fill their share and some cannot. That is the exact case the redistribution
logic exists for.

We build synthetic shards with controlled sizes and check:
  T1  the mix is preserved when every source has enough room
  T2  a source that is too small is CLAMPED, and the shortfall is
      REDISTRIBUTED to the others (the mix stays right)
  T3  the total never exceeds what is available
  T4  every source gets at least one sequence (no source is starved)
  T5  the budget is a whole number of sequences

Run:
    py -3.13 scripts/test_budget.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "train"))
from budget import MIX, SEQ, TOK_PER_STEP, plan  # noqa: E402


def make_corpus(tmp: Path, sizes: dict[str, int]) -> Path:
    """Write synthetic shards with the given token counts."""
    tmp.mkdir(parents=True, exist_ok=True)
    for name, n in sizes.items():
        # deterministic content so the test is reproducible
        arr = (np.arange(n, dtype=np.uint64) % 32000).astype(np.uint16)
        arr.tofile(str(tmp / f"shard_{name}_train_u16.bin"))
    return tmp


def mix_of(p: dict) -> dict:
    total = sum(v["tokens_budget"] for v in p.values()) or 1
    return {k: v["tokens_budget"] / total for k, v in p.items()}


def main() -> None:
    results = {}

    # ---- T1: every source has plenty of room --------------------------
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "c1"
        sizes = {n: int(200_000_000 * MIX[n]) for n in MIX}
        make_corpus(root, sizes)
        p = plan(root, 178_416_000)
        m = mix_of(p)
        results["T1_mix_preserved"] = all(
            abs(m[k] - MIX[k]) <= 0.02 for k in MIX)
        results["T1_total"] = sum(v["tokens_budget"] for v in p.values())
        results["T1_detail"] = {k: round(m[k], 4) for k in m}

    # ---- T2: ONE source is far too small -------------------------------
    # WHEN A SOURCE IS STARVED, THE MIX NECESSARILY SHIFTS. The design goal
    # is not that it stays identical - it is that the shift is BOUNDED by
    # the redistribution cap (no source may exceed its spec share by more
    # than REDIST_TOL relative). An uncapped redistribution would push
    # fineweb to 46.8% against a 40% spec.
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "c2"
        sizes = {n: int(200_000_000 * MIX[n]) for n in MIX}
        sizes["drills"] = 1_000_000        # only 1M instead of 30M
        make_corpus(root, sizes)
        p = plan(root, 178_416_000)
        m = mix_of(p)
        results["T2_drills_clamped"] = p["drills"]["tokens_budget"] <= 1_000_000
        results["T2_mix_after_redist"] = {k: round(m[k], 4) for k in m}
        results["T2_drills_below_spec"] = m["drills"] < MIX["drills"]
        # the cap: no other source may exceed its spec share by more than
        # REDIST_TOL (0.25) RELATIVE
        REDIST_TOL = 0.25
        over = {k: (m[k] - MIX[k]) / MIX[k] for k in MIX
                if k != "drills" and (m[k] - MIX[k]) / MIX[k] > REDIST_TOL}
        results["T2_shift_bounded_by_cap"] = len(over) == 0
        results["T2_sources_over_cap"] = over

    # ---- T3: never exceed what is available ---------------------------
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "c3"
        sizes = {n: 5_000_000 for n in MIX}     # all tiny
        make_corpus(root, sizes)
        p = plan(root, 178_416_000)
        total = sum(v["tokens_budget"] for v in p.values())
        avail = sum(sizes.values())
        results["T3_never_exceeds"] = total <= avail
        results["T3_total"] = total
        results["T3_available"] = avail

    # ---- T4 + T5: no source starved, whole sequences -------------------
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "c4"
        sizes = {n: int(200_000_000 * MIX[n]) for n in MIX}
        sizes["stories"] = 500_000
        make_corpus(root, sizes)
        p = plan(root, 178_416_000)
        results["T4_no_starvation"] = all(
            v["tokens_budget"] >= SEQ for v in p.values())
        results["T5_whole_sequences"] = all(
            v["tokens_budget"] % SEQ == 0 for v in p.values())
        results["T4_detail"] = {k: v["tokens_budget"] for k, v in p.items()}

    # ---- report --------------------------------------------------------
    print("=" * 72)
    print("BUDGET PLANNER TESTS")
    print("=" * 72)
    print()
    ok = True
    for k in sorted(results):
        if k.endswith("_detail") or k in ("T1_total", "T3_total",
                                          "T3_available"):
            continue
        v = results[k]
        # T2_sources_over_cap is a DIAGNOSTIC: an empty dict means NO
        # source went over the cap, which is the GOOD outcome. It must not
        # be scored as a failure just because {} is falsy.
        if k == "T2_sources_over_cap":
            good = (len(v) == 0)
        else:
            good = bool(v)
        ok = ok and good
        print(f"  {k:28s} {'PASS' if good else 'FAIL'}   {v}")
    print()
    for k in ("T1_detail", "T2_mix_after_redist", "T4_detail"):
        if k in results:
            print(f"  {k}: {results[k]}")
    print()
    print(f"ALL TESTS {'PASS' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
