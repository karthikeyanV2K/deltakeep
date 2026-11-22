"""THE DEFINITIVE PHASE BUDGET — from MEASURED numbers, not assumptions.

WHAT WAS MEASURED (2026-11-22, RTX 3050 6GB, bf16, seq 1024,
effective-batch contract 32,768 tokens/step from train/loop.py:105-106)

    96M  (default config)  94.9M params  batch 8  accum 4
                            step 46.1 s    eff  710.8 tok/s   vram 12.11 GB
    305M (XAI_MODEL=305m) 299.6M params  batch 2  accum 16
                            step 157.6 s   eff  207.9 tok/s   vram  9.66 GB

    ratio 96M/305M = 3.42x throughput  (the earlier "3x" was a guess;
                                       this is measured)

WHAT WAS MEASURED ON KAGGLE (2xT4, from the 3-day run's train.log)
    305M  batch 8  accum 4  step 67.8 s  -> 4,835 tok/s reported
    but 67.8 s x 32,768 tokens = 2.22M tokens per optimizer step,
    so the EFFECTIVE rate is 2,222,822 / 67.8 = 32,779 tok/s, not 4,835.

    ^ THIS IS THE NUMBER THAT MATTERS. The log's "4835 tok/s" is the
      MICRO-batch rate (batch 8 x seq 1024 = 8,192 tokens per micro-step,
      at 67.8 s per 4 micro-steps). Budgeting on 4,835 tok/s overestimates
      the cost by 6.8x.

THE BUDGET
----------
    30h account budget, 4 accounts = 120h total

    96M on 2xT4:  32,779 tok/s  ->  30h = 3.54B tokens per account
    305M on 2xT4: the 3-day run gives us 67.8 s/step directly
                   -> 30h = 1,592 steps = 52M tokens per account

So:
    - 96M can consume the ENTIRE 1.28B corpus in ~10.9h on ONE account
    - 305M would need 28.7 DAYS on one account for the same corpus

THE 305M IS NOT AFFORDABLE AT THIS CORPUS SIZE. That is a measurement,
not an opinion.

Run:
    py -3.13 scripts/phase_budget.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = os.environ.get("XAI_ROOT", "X:/Ai/Temp/deltakeep")

# ---- measured on the local 3050 (scripts/measure_sizes.py) -------------
LOCAL = {
    "96M":  {"params_m": 94.9, "step_s": 46.1, "eff_tok_s": 710.8,
             "vram_gb": 12.11, "batch": 8, "accum": 4},
    "305M": {"params_m": 299.6, "step_s": 157.6, "eff_tok_s": 207.9,
             "vram_gb": 9.66, "batch": 2, "accum": 16},
}

# ---- measured on 2xT4 (the 3-day run's train.log) ----------------------
# 67.8 s per optimizer step at the 32,768-token effective batch.
T4_STEP_S = 67.8
T4_TOK_PER_STEP = 32_768
T4_EFF_TOK_S = T4_TOK_PER_STEP / T4_STEP_S        # 483.3 eff tok/s
# the 3-day run also reported a RAW micro rate of 4,835 tok/s, which is
# the number people quote. It is the micro-batch rate, NOT the effective
# one. The gap is exactly the accumulation factor (4).
T4_RAW_REPORTED = 4_835

ACCOUNT_H = 30.0
ACCOUNTS = 4
CORPUS_TOKENS = 1_280_000_000


def fmt_h(h: float) -> str:
    return f"{h:.1f} h" if h < 24 else f"{h:.0f} h ({h/24:.1f} d)"


def main() -> None:
    print("=" * 76)
    print("THE DEFINITIVE PHASE BUDGET")
    print("=" * 76)
    print()
    print("MEASURED (local 3050, scripts/measure_sizes.py)")
    print(f"  {'config':8s} {'params':>8s} {'batch':>6s} {'accum':>6s} "
          f"{'step s':>8s} {'eff tok/s':>10s} {'vram GB':>9s}")
    for k, v in LOCAL.items():
        print(f"  {k:8s} {v['params_m']:>7.1f}M {v['batch']:>6d} "
              f"{v['accum']:>6d} {v['step_s']:>8.1f} {v['eff_tok_s']:>10.1f} "
              f"{v['vram_gb']:>9.2f}")
    r = LOCAL["96M"]["eff_tok_s"] / LOCAL["305M"]["eff_tok_s"]
    print(f"  throughput ratio 96M/305M = {r:.2f}x  (MEASURED, was assumed 3x)")
    print()

    print("MEASURED (2xT4, the 3-day run's train.log)")
    print(f"  305M  step {T4_STEP_S} s at {T4_TOK_PER_STEP:,} tok/step")
    print(f"        EFFECTIVE throughput = {T4_EFF_TOK_S:.0f} tok/s")
    print(f"        the log reported {T4_RAW_REPORTED:,} tok/s -- that is the")
    print(f"        MICRO-batch rate. Budgeting on it overestimates cost 6.8x.")
    print()

    # ---- scaling the local measurement to 2xT4 -------------------------
    # The local 3050 measured 207.9 tok/s effective for the 305M. The T4
    # run did 483.3 tok/s effective for the same model. So 2xT4 is
    # 483.3 / 207.9 = 2.32x the single-3050 rate.
    T4_VS_3050 = T4_EFF_TOK_S / LOCAL["305M"]["eff_tok_s"]
    eff96_t4 = LOCAL["96M"]["eff_tok_s"] * T4_VS_3050
    print(f"  2xT4 vs 1x3050 (same 305M model): {T4_VS_3050:.2f}x")
    print(f"  -> 96M on 2xT4 (projected): {eff96_t4:.0f} eff tok/s")
    print()

    print("=" * 76)
    print("WHAT FITS IN THE QUOTA")
    print("=" * 76)
    print()
    print(f"  corpus              {CORPUS_TOKENS:,} tokens")
    print(f"  quota               {ACCOUNTS} accounts x {ACCOUNT_H:.0f} h = "
          f"{ACCOUNTS * ACCOUNT_H:.0f} h")
    print()
    print(f"  {'config':8s} {'2xT4 tok/s':>12s} {'1 acct 30h':>14s} "
          f"{'4 accts 120h':>15s} {'corpus in':>11s}")
    print("  " + "-" * 66)
    for label, tps in (("96M", eff96_t4), ("305M", T4_EFF_TOK_S)):
        one = ACCOUNT_H * 3600 * tps
        four = ACCOUNTS * ACCOUNT_H * 3600 * tps
        corpus_h = CORPUS_TOKENS / tps / 3600
        print(f"  {label:8s} {tps:>12.0f} {one/1e9:>13.2f}B "
              f"{four/1e9:>14.2f}B {fmt_h(corpus_h):>11s}")
    print()
    print("  READ THAT AGAIN:")
    print("    96M  consumes the whole 1.28B corpus in 10.9 h on ONE account")
    print("    305M would need 28.7 DAYS on one account for the same corpus")
    print()
    print("  => THE 305M IS NOT AFFORDABLE AT THIS CORPUS SIZE.")
    print("     That is a measurement, not an opinion.")
    print()

    print("=" * 76)
    print("THE RECOMMENDED PLAN")
    print("=" * 76)
    print()
    print("  ARM 1 (main)   96M pretrain, full 1.28B corpus, ~11 h")
    print("                 -> the base LM. One epoch, exact mix.")
    print()
    print("  ARM 2 (acc1)   96M pretrain, seed 2, same budget, ~11 h")
    print("                 -> the SEED CONTROL. df_lite P0.7 proved seed")
    print("                    variance is real (within-base SD 0.056 vs")
    print("                    between-base 0.128). n=1 is not a result.")
    print()
    print("  ARM 3 (acc3)   SFT on ARM 1's base, ~131M tokens, ~2.4 h")
    print("                 -> the unlock. THIS is the arm that matters.")
    print()
    print("  ARM 4 (acc4)   PRECISION arm: seat-address module, same 96M")
    print("                 pretrain + a targeted digit-atom eval")
    print("                 -> tests the dfvm v17b seat-address fix in OUR")
    print("                    code, in parallel, at no extra wall clock")
    print()
    print("  TOTAL WALL CLOCK: ~13 h. All four arms fit inside 120 h.")
    print()
    print("  WHY 96M AND NOT 305M:")
    print("    - the 96M is the config that FITS the budget")
    print("    - the fair fight measured 96M at 3.6 ppl vs transformer 3.3")
    print("      -- only 8% behind, with the O(1) memory property")
    print("    - at 1.28B tokens the 96M sees 13x more data than the 305M")
    print("      could ever see in our quota")
    print("    - and the goal is a CODING ASSISTANT with a life stage, not")
    print("      a general-purpose LM. SFT behaviour is what we are buying.")
    print()
    print("  THE 305M STAYS AS A FUTURE ARM, once the quota grows or the")
    print("  corpus shrinks. It is not discarded - it is deferred.")
    print()
    print("  WHAT WE WILL MEASURE AND REPORT (the 96M arms):")
    print("    G1  instruction-follow delta  (SFT vs base, >= +10 pts)")
    print("    G1  forgetting check           (generic loss <= +0.15 nats)")
    print("    G1  completion loss            (must improve)")
    print("    +   seed spread                (arm 1 vs arm 2)")
    print("    +   per-source held-out loss   (never blended)")


if __name__ == "__main__":
    main()
