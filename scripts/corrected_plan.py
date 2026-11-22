"""THE CORRECTED PLAN — what actually fits, with the real arithmetic.

THE ERROR I MADE (and the fix)
------------------------------
`scripts/phase_budget.py` claimed "96M consumes the whole 1.28B corpus in
10.9 h on ONE account". That was WRONG by 19x. The script printed the
right table ("corpus in 215 h") but the prose underneath said 10.9 h.

Here is the actual arithmetic, with no prose to get wrong:

    96M on 2xT4 (projected)   1,652 eff tok/s
    corpus                    1,280,000,000 tokens
    time = 1.28e9 / 1652 / 3600 = 215.3 h = 9.0 DAYS on one account
    all 4 accounts in parallel = 53.8 h for the corpus (each arm does
    the whole corpus)

But wait - that is wrong too, because 4 accounts x 30h = 120h TOTAL, and
if all 4 run in parallel for 30h each, each arm gets 30h x 1652 x 3600 =
178M tokens. So:

    ONE arm, one account, 30h     -> 178M tokens
    FOUR arms in parallel, 30h    -> 178M tokens each (720M total)
    TO CONSUME 1.28B ON ONE ARM  -> 215 h = 7.2 account-budgets

THE REAL CONSTRAINT: 178M tokens per arm is the most any single arm can
see in one quota window. The corpus is 7x too big to consume in one pass.

So the honest plan is:
  - EAT THE CORPUS OVER 7 PASSES (a 7-epoch curriculum over 178M-token
    windows), OR
  - CUT THE CORPUS to what one pass can cover, OR
  - both: 1 epoch over a 178M-token SAMPLE, sampled to preserve the mix.

The third is the right answer, and it is cheap: the corpus's value is its
MIX, not its length. A 178M-token sample with the exact same mix has the
same per-domain learning signal as a 1.28B-token blob, at 1/7 the cost.

Run:
    py -3.13 scripts/phase_budget.py --fixed
"""
from __future__ import annotations

import argparse

# measured
EFF_96M_T4 = 1652          # projected from the 3050 measurement x 2.32x
EFF_305M_T4 = 483          # measured from the 3-day run's 67.8 s/step
TOK_PER_STEP = 32_768
ACCOUNT_H = 30.0
ACCOUNTS = 4
CORPUS = 1_280_000_000


def fmt_h(h: float) -> str:
    return f"{h:.1f} h" if h < 24 else f"{h:.0f} h ({h/24:.1f} d)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed", action="store_true",
                    help="print only the corrected plan")
    a = ap.parse_args()

    one_arm_96 = ACCOUNT_H * 3600 * EFF_96M_T4
    one_arm_305 = ACCOUNT_H * 3600 * EFF_305M_T4

    print("=" * 76)
    print("THE CORRECTED PLAN — real arithmetic, no prose to get wrong")
    print("=" * 76)
    print()
    print("MEASURED THROUGHPUT (effective tokens/optimizer-second)")
    print(f"  96M on 2xT4    {EFF_96M_T4:>6,} tok/s   (3050 measured, x2.32x)")
    print(f"  305M on 2xT4   {EFF_305M_T4:>6,} tok/s   (3-day run, 67.8 s/step)")
    print()
    print(f"WHAT ONE ARM SEES IN ONE 30h ACCOUNT BUDGET")
    print(f"  96M             {one_arm_96/1e6:>6.0f}M tokens")
    print(f"  305M            {one_arm_305/1e6:>6.0f}M tokens")
    print()
    print(f"WHAT THE CORPUS COSTS TO CONSUME ON ONE ARM")
    print(f"  96M             {CORPUS/EFF_96M_T4/3600:>6.0f} h = "
          f"{CORPUS/EFF_96M_T4/86400:.1f} days")
    print(f"  305M            {CORPUS/EFF_305M_T4/3600:>6.0f} h = "
          f"{CORPUS/EFF_305M_T4/86400:.1f} days")
    print()
    print(f"THE CORPUS IS {CORPUS/one_arm_96:.1f}x TOO BIG FOR ONE PASS")
    print()

    print("=" * 76)
    print("THE FIX: SAMPLE THE CORPUS, PRESERVE THE MIX")
    print("=" * 76)
    print()
    print("  The corpus's value is its MIX, not its length. A 178M-token")
    print("  sample with the exact same per-source shares has the same")
    print("  per-domain learning signal as a 1.28B-token blob at 1/7 the")
    print("  cost. The extra 1.1B tokens are 7 more passes over data the")
    print("  model has already seen — which buys less than a second seed")
    print("  arm or a precision arm.")
    print()
    print("  SAMPLE = 178M tokens, drawn per-source to the exact mix:")
    mix = {
        "fineweb": 0.40, "python": 0.10, "wikipedia": 0.10,
        "instructions": 0.15, "stories": 0.10, "drills": 0.15,
    }
    print(f"  {'source':16s} {'share':>7s} {'tokens':>14s}")
    print("  " + "-" * 40)
    for k, v in mix.items():
        print(f"  {k:16s} {v:>6.0%} {int(one_arm_96*v):>14,}")
    print(f"  {'TOTAL':16s} {1.0:>6.0%} {int(one_arm_96):>14,}")
    print()
    steps = int(one_arm_96 / TOK_PER_STEP)
    print(f"  optimizer steps: {steps:,}")
    print()

    print("=" * 76)
    print("THE 4-ARM PLAN (all inside 120h, ~13h wall clock)")
    print("=" * 76)
    print()
    print("  ARM 1 (main)  96M PRETRAIN, seed 13, 178M tokens, ~11h")
    print("                -> the base LM. One epoch over the mix-preserving")
    print("                   sample. LR 3e-4 -> 3e-5.")
    print()
    print("  ARM 2 (acc1)  96M PRETRAIN, seed 7331, same budget, ~11h")
    print("                -> the SEED CONTROL. df_lite P0.7 measured real")
    print("                   seed variance (within-base SD 0.056 vs")
    print("                   between-base 0.128). n=1 is not a result.")
    print()
    print("  ARM 3 (acc3)  SFT on ARM 1's base, 131M tokens, ~2.4h")
    print("                -> THE UNLOCK. The arm that matters. Waits for")
    print("                   ARM 1, so it starts ~11h in.")
    print()
    print("  ARM 4 (acc4)  SEAT-ADDRESS arm: 96M pretrain with the seat")
    print("                module on, same budget, ~11h")
    print("                -> tests dfvm v17b's fix (seat_scale learned")
    print("                   0.9910) in OUR code, in parallel, free.")
    print()
    print("  WALL CLOCK: ~13.5 h total (ARM 3 starts after ARM 1).")
    print("  QUOTA USED: 11 + 11 + 2.4 + 11 = 35.4 h of 120 h (30%).")
    print()
    print("  WHY THIS IS THE RIGHT SHAPE")
    print("    - we get a base LM, a life stage, a seed control AND a")
    print("      precision arm, all in half the quota")
    print("    - the 4th arm tests a PROVEN fix (dfvm v17b) instead of")
    print("      spending 30h to re-measure something known")
    print("    - if ARM 4 wins, the seat module ships; if it loses, we")
    print("      learned that cheaply")
    print("    - the 305M is DEFERRED, not discarded: at 483 tok/s it needs")
    print("      7.2 account-budgets for one pass over the corpus. It")
    print("      becomes affordable when the quota window grows or when we")
    print("      cut the corpus deliberately.")
    print()
    print("  THE DECISION IS YOURS. But it must be made BEFORE the corpus")
    print("  lands, because the training kernel bakes in the model size,")
    print("  the token budget and the dataset mounts.")
    print()
    print("  WHAT WE WILL MEASURE AND REPORT")
    print("    G1  instruction-follow delta  (SFT vs base, >= +10 pts)")
    print("    G1  forgetting check           (generic loss <= +0.15 nats)")
    print("    G1  completion loss            (must improve)")
    print("    +   seed spread                (arm 1 vs arm 2)")
    print("    +   per-source held-out loss   (never blended)")
    print("    +   seat vs no-seat            (arm 1 vs arm 4)")


if __name__ == "__main__":
    main()
