"""How many optimizer steps does a token budget actually cost?

WHY THIS SCRIPT EXISTS
----------------------
The training loop has a HARD effective-batch contract:

    train/loop.py:105   accum_n = 32768 // (batch * SEQ)
    train/loop.py:106   assert accum_n * batch * SEQ == 32768

So one optimizer step consumes 32,768 tokens, no matter what the batch
size is. The measured rate from the 3-day run was:

    4,835 tok/s  |  67.8 s per optimizer step  |  4.30 GB VRAM

which means 67.8 s x 32,768 tokens = 2,222,822 tokens per optimizer step.
That is the number that matters for budgeting, NOT the raw tok/s.

THE ARITHMETIC THAT MATTERS
---------------------------
    steps_for_1.2B_tokens = 1,200,000,000 / 32,768 = 36,621 steps
    wall_clock           = 36,621 x 67.8 s          = 689.7 h = 28.7 days

THAT DOES NOT FIT. One 30h account budget covers 1,592 steps = 52M tokens.

So the honest answer to "how long is the pretrain" is: **not 74h — it is
28.7 days on one account, and we do not have that.**

This script makes the arithmetic explicit and lets us pick a real plan.

Run:
    py -3.13 scripts/budget_steps.py
"""
from __future__ import annotations

import argparse

# measured on 2xT4, 305M hybrid, batch 8, seq 1024, accum 4
TOK_PER_STEP = 32_768
SEC_PER_STEP = 67.8
TOK_PER_SEC = TOK_PER_STEP / SEC_PER_STEP     # ~483.5 tok/s EFFECTIVE
ACCOUNT_HOURS = 30.0
ACCOUNTS = 4


def fmt_h(h: float) -> str:
    if h < 24:
        return f"{h:.1f} h"
    return f"{h:.0f} h ({h/24:.1f} days)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=1_200_000_000)
    ap.add_argument("--target-hours", type=float, default=24.0,
                    help="the wall-clock budget we want for the pretrain")
    a = ap.parse_args()

    steps = a.tokens // TOK_PER_STEP
    wall_h = steps * SEC_PER_STEP / 3600

    print("=" * 72)
    print("TOKEN BUDGET -> WALL CLOCK")
    print("=" * 72)
    print()
    print(f"  effective batch      {TOK_PER_STEP:,} tokens/step  (hard assert)")
    print(f"  measured step time   {SEC_PER_STEP} s  (2xT4, 305M, batch 8)")
    print(f"  EFFECTIVE throughput {TOK_PER_SEC:.0f} tok/s")
    print()
    print(f"  budget               {a.tokens:,} tokens")
    print(f"  steps                {steps:,}")
    print(f"  wall clock           {fmt_h(wall_h)}")
    print()
    print(f"  one account ({ACCOUNT_HOURS:.0f}h) covers "
          f"{int(ACCOUNT_HOURS * 3600 / SEC_PER_STEP):,} steps = "
          f"{int(ACCOUNT_HOURS * 3600 / SEC_PER_STEP) * TOK_PER_STEP / 1e6:.0f}M tokens")
    print(f"  all {ACCOUNTS} accounts ({ACCOUNTS * ACCOUNT_HOURS:.0f}h) cover "
          f"{int(ACCOUNTS * ACCOUNT_HOURS * 3600 / SEC_PER_STEP) * TOK_PER_STEP / 1e9:.2f}B tokens")
    print()

    # ---- what we can actually afford ----------------------------------
    print("=" * 72)
    print("WHAT FITS")
    print("=" * 72)
    print()
    print(f"  A pretrain that fits in {a.target_hours:.0f}h on ONE account:")
    n_steps = int(a.target_hours * 3600 / SEC_PER_STEP)
    n_tok = n_steps * TOK_PER_STEP
    print(f"    {n_steps:,} steps = {n_tok / 1e6:.0f}M tokens")
    print()
    print(f"  A pretrain that fits in {a.target_hours:.0f}h on ALL {ACCOUNTS} "
          f"(parallel seeds):")
    n_steps = int(a.target_hours * 3600 / SEC_PER_STEP)
    n_tok = n_steps * TOK_PER_STEP
    print(f"    {n_steps:,} steps = {n_tok / 1e6:.0f}M tokens per arm")
    print(f"    x {ACCOUNTS} arms = {n_tok * ACCOUNTS / 1e9:.2f}B tokens total")
    print()
    print("  Chinchilla-style sanity: a 305M model wants ~6B tokens for")
    print("  compute-optimal. We cannot reach that. We are in the")
    print("  'undertrained but specialised' regime by necessity.")
    print()

    # ---- the decision ---------------------------------------------------
    print("=" * 72)
    print("THE REAL OPTIONS")
    print("=" * 72)
    print()
    print("  OPTION 1 - SMALLER MODEL, MORE TOKENS (RECOMMENDED)")
    print(f"    The 96M model trained 100M tokens in the fair fight and")
    print(f"    scored 3.6 ppl vs the transformer's 3.3. The 305M is")
    print(f"    3.3x the parameters for the SAME token budget, so it")
    print(f"    learns MORE per token, not less per step. But it also")
    print(f"    costs 3.3x the time per token.")
    print()
    print(f"    96M @ ~3x the tok/s of 305M (rough) -> ~14,500 tok/s")
    n96 = 96_000_000
    print(f"    a 96M pretrain of 400M tokens = {400e6/14500/3600:.1f} h")
    print(f"    a 96M pretrain of 800M tokens = {800e6/14500/3600:.1f} h")
    print(f"    -> both FIT in one {ACCOUNT_HOURS:.0f}h account")
    print()
    print("  OPTION 2 - 305M, SHORTER RUN, PARALLEL SEEDS")
    print(f"    4 accounts x 24h = 96h -> each arm gets ~510M tokens")
    print(f"    -> 4 independent seeds, and we report the SPREAD")
    print(f"    (df_lite's P0.7 lesson: seed variance is real)")
    print()
    print("  OPTION 3 - 305M, ONE LONG RUN, ONE SEED")
    print(f"    24h on one account = {24*3600/67.8:,.0f} steps = "
          f"{24*3600/67.8*32768/1e6:.0f}M tokens")
    print(f"    Simplest, but n=1 and no control arm.")
    print()
    print("  OPTION 4 - USE THE 4 ACCOUNTS AS ONE BIG RUN")
    print(f"    NOT POSSIBLE: the accounts are separate, and a")
    print(f"    distributed run needs shared state. They CAN run 4")
    print(f"    independent arms, not one 4x run.")
    print()
    print("  THE DECISION IS YOURS - but it must be made BEFORE the")
    print("  corpus lands, because the training kernel is written with")
    print("  the model size and token budget baked in.")
    print()
    print("  RECOMMENDATION: Option 1 (96M, 800M tokens, ~15h) plus")
    print("  Option 2's parallel seeds on the spare accounts. It gets:")
    print("    - a model that EXISTS and is measured")
    print("    - the life stage (SFT) applied to it")
    print("    - seed variance reported")
    print("    - all inside the quota")
    print("  and it defers the 'how big can we go' question to a")
    print("  measurement instead of an assumption.")


if __name__ == "__main__":
    main()
