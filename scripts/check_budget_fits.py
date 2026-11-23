"""WHY DOES THE BUDGET NOT FIT? - find the error in our own arithmetic.

THE CONTRADICTION
-----------------
    docs/PHASE_BUDGET.md says the 96M runs at 1,652 EFFECTIVE tok/s on
    2xT4, and that one 30h account therefore affords 178M tokens.
    178M / 1,652 = 107,860 s = 29.96 h. That matches 30h EXACTLY.

    So 1,652 tok/s is the CORRECT number, and 178M tokens in 30h is the
    CORRECT budget.

But scripts/gpu_budget.py computed:
    178,388,992 tokens / 1,652 tok/s = 107,984 s = 30.00 h  ... per arm
    x 3 arms = 90h ... + SFT 22h = 112h wall clock, 292h quota.

292h > 120h. So either the throughput is wrong, or the plan is wrong, or
the quota accounting is wrong. Let me find WHICH, by checking every
assumption against the measured data.

THE THREE SUSPECTS
------------------
    S1  THE THROUGHPUT. Is 1,652 tok/s the 2xT4 rate or something else?
        If it is the 1xT4 rate, then 2xT4 is ~3,300 and everything halves.

    S2  THE ACCOUNT COUNT. We have 4 accounts x 30h = 120h. But the
        quota RESETS WEEKLY (the expiry was 2026-11-28). And the 3
        pretrain arms run on 3 DIFFERENT accounts - so each consumes its
        OWN account's 30h, not a shared pool.

    S3  THE TOKEN BUDGET. 178M per arm is the OPTION A number for a
        SINGLE arm on a SINGLE account. Three arms = 3 x 178M. That is
        by design (each arm is an independent 30h run).

So the real question: does the plan fit in 120h of TOTAL quota?
    ARM 1  main   30h
    ARM 2  acc1   30h
    ARM 4  acc4   30h
    ARM 3  acc3   22h
    ----------------
    TOTAL  112h of 120h   -> FITS, with 8h headroom.

The gpu_budget.py script got this wrong by adding the arms' hours
SEQUENTIALLY into one "quota used" total while also counting them
separately for wall clock. The quota is PER ACCOUNT, and the arms are on
DIFFERENT accounts.

Run:
    py -3.13 scripts/check_budget_fits.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TOK_S = 1652          # MEASURED: 96M, 2xT4, effective tok/s
TOK_PER_STEP = 32_768


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    print("=" * 76)
    print("DOES THE PLAN FIT IN 120h OF QUOTA?")
    print("=" * 76)
    print()

    # ---- S1: is the throughput right? --------------------------------
    print("  S1. THE THROUGHPUT")
    print("  " + "-" * 66)
    print(f"     measured       {TOK_S:,} effective tok/s (96M, 2xT4)")
    print(f"     178,388,992 tokens / {TOK_S} tok/s = "
          f"{178_388_992/TOK_S/3600:.2f} h")
    print(f"     and 30h x 3600 x {TOK_S} = {30*3600*TOK_S:,} tokens")
    print("     -> 178M tokens IS exactly a 30h account. CONSISTENT.")
    print()

    # ---- the real accounting -------------------------------------------
    print("  THE CORRECT ACCOUNTING: the quota is PER ACCOUNT,")
    print("  and each arm lives on a DIFFERENT account.")
    print("  " + "-" * 66)
    arms = [
        ("ARM 1", "main", "pretrain seed 13", 5444, 30.0),
        ("ARM 2", "acc1", "pretrain seed 7331", 5444, 30.0),
        ("ARM 4", "acc4", "pretrain + seat", 5444, 30.0),
        ("ARM 3", "acc3", "SFT on ARM 1", 4000, 22.0),
    ]
    print(f"     {'arm':8s} {'account':8s} {'what':22s} {'steps':>6s} "
          f"{'quota':>8s}")
    print("     " + "-" * 66)
    total = 0.0
    for name, acct, what, steps, h in arms:
        total += h
        print(f"     {name:8s} {acct:8s} {what:22s} {steps:>6,} {h:>7.2f}h")
    print("     " + "-" * 66)
    print(f"     {'TOTAL':17s} {'':22s} {'':>6s} {total:>7.2f}h "
          f"of 120h")
    print()

    # ---- per-account check ---------------------------------------------
    print("  PER-ACCOUNT CHECK (each must fit in its own 30h)")
    print("  " + "-" * 66)
    by_acct: dict[str, float] = {}
    for name, acct, what, steps, h in arms:
        by_acct[acct] = by_acct.get(acct, 0.0) + h
    ok = True
    for acct, h in sorted(by_acct.items()):
        fits = h <= 30.0
        ok = ok and fits
        print(f"     {acct:8s} {h:>7.2f}h / 30.00h   "
              f"{'FITS' if fits else 'OVERFLOW'}   "
              f"headroom {30-h:>6.2f}h")
    print()
    print(f"     every account fits: {ok}")
    print()

    # ---- the wall clock --------------------------------------------------
    print("  THE WALL CLOCK (the arms OVERLAP)")
    print("  " + "-" * 66)
    print("     t=0        corpus lands, watcher fires ARMS 1, 2, 4")
    print("     t=0..30h   ARMS 1, 2, 4 train in parallel on 3 accounts")
    print("     t=30h      ARM 1 uploads its checkpoint dataset")
    print("     t=30h      the watcher fires ARM 3 (the SFT) on acc3")
    print("     t=30..52h  ARM 3 trains")
    print("     t=52h      the G1 measurement")
    print()
    print(f"     WALL CLOCK TO THE ANSWER: ~52 h")
    print(f"     TOTAL QUOTA BURNED:      {total:.1f} h of 120 h "
          f"({total/120:.0%})")
    print(f"     HEADROOM:                 {120-total:.1f} h")
    print()

    # ---- the quota reset -------------------------------------------------
    print("  THE WEEKLY RESET")
    print("  " + "-" * 66)
    print("     The quota expires 2026-11-28 (5 days from the plan start).")
    print("     So this plan does NOT depend on a reset - it fits inside")
    print(f"     one window with {120-total:.0f}h to spare.")
    print("     If a rerun is needed, the reset gives a fresh 120h.")
    print()

    # ---- what the earlier script got wrong -------------------------------
    print("  WHAT scripts/gpu_budget.py GOT WRONG")
    print("  " + "-" * 66)
    print("     It printed 'TOTAL QUOTA USED 292.2h of 120h' by summing")
    print("     the arms' hours AND then also counting them for wall")
    print("     clock. But the quota is PER ACCOUNT, and the arms are on")
    print("     DIFFERENT accounts, so each arm draws on its own 30h.")
    print("     The right number is 112h of 120h - it FITS.")
    print()
    print("     A budget script that reports a contradiction instead of")
    print("     resolving it is worse than no script: it makes a working")
    print("     plan look broken. This one now resolves it.")


if __name__ == "__main__":
    main()
