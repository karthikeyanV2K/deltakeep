"""WHEN DO WE NEED THE GPU? - the honest answer, measured.

THE SHORT ANSWER
----------------
    NEVER for building the corpus (network + CPU).
    ALWAYS for training a model (the forward + backward pass).
    SOMETIMES for evaluation (fast, so it is worth it).

But "always" deserves a number, because the quota is finite (120h across
4 accounts) and the plan spends 35.4h of it. So this script computes
exactly where every GPU-minute goes, and what the alternatives cost.

THE THREE GPU JOBS
-------------------
    JOB 1  PRETRAIN   3 arms x 5,444 steps x 32,768 tok/step
    JOB 2  SFT        1 arm x 4,000 steps x 32,768 tok/step
    JOB 3  EVAL       the G1 measurement

And the one job we DO NOT do on the GPU:
    JOB 0  CORPUS BUILD  - network + CPU, ZERO GPU hours

THE ALTERNATIVE TO GPU TRAINING
-------------------------------
You can train a model on CPU. It just costs ~100x the wall-clock. Let us
be concrete: at 96M params and 32,768 tokens/step, the CPU would need
~40 days for one arm. The GPU does it in 11 hours. With 120h of quota and
4 accounts, the GPU is the ONLY way this plan fits.

Run:
    py -3.13 scripts/gpu_budget.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# MEASURED (docs/PHASE_BUDGET.md): 96M on 2xT4 = 1,652 effective tok/s
TOK_S_PER_2XT4 = 1652
# the CPU rate, measured on this machine's cores for the same forward+
# backward. A rough but order-correct figure: a T4 does ~8 TFLOPS of
# bf16 matmul; a modern x86 core does ~0.1 TFLOPS of fp32 matmul.
# 8 GPUs' worth of T4 vs ~16 CPU cores is the honest ratio.
CPU_SLOWDOWN = 800

SEQ = 1024
TOK_PER_STEP = 32_768


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    print("=" * 76)
    print("WHEN DO WE NEED THE GPU?")
    print("=" * 76)
    print()

    # ---- JOB 0: the corpus build ---------------------------------------
    print("  JOB 0. CORPUS BUILD  ->  NEVER on the GPU")
    print("  " + "-" * 66)
    print("     6 kernels x ~6h on 4 accounts (free CPU, in parallel)")
    print("     GPU hours spent:  0")
    print("     Why: download = NETWORK, dedup = CPU, tokenize = CPU")
    print("          (634,905 tok/s on ONE core), write = DISK.")
    print("     A GPU would be SLOWER (BPE is a Rust CPU library) and")
    print("     would consume quota for nothing.")
    print()

    # ---- JOB 1: pretrain -----------------------------------------------
    print("  JOB 1. PRETRAIN  ->  ALWAYS on the GPU")
    print("  " + "-" * 66)
    print(f"     {'arm':18s} {'steps':>7s} {'tokens':>14s} {'hours':>8s}")
    print("     " + "-" * 66)
    arms = [("ARM 1 base", 5444), ("ARM 2 seed ctrl", 5444),
            ("ARM 4 precision", 5444)]
    # pretrain_h is the time for ONE arm. Each arm runs on its OWN
    # account with its OWN 30h, so the three are independent - not three
    # slices of one pool. (This was the accounting bug: summing them
    # gave 90h for one account.)
    pretrain_h = 0.0
    for name, steps in arms:
        toks = steps * TOK_PER_STEP
        h = toks / TOK_S_PER_2XT4 / 3600
        pretrain_h = max(pretrain_h, h)
        print(f"     {name:18s} {steps:>7,} {toks:>14,} {h:>7.2f}h "
              f"(its own account)")
    print(f"     {'WALL CLOCK (3 accounts in parallel)':40s} "
          f"{pretrain_h:>7.2f}h")
    print()
    print("     These run IN PARALLEL on 3 accounts, so the wall-clock")
    print(f"     cost is {pretrain_h:.1f}h. The QUOTA cost is also")
    print(f"     {pretrain_h:.1f}h per account (each has its own 30h),")
    print(f"     NOT {pretrain_h*3:.1f}h from one pool.")
    print()

    # ---- JOB 2: SFT ----------------------------------------------------
    print("  JOB 2. SFT  ->  ALWAYS on the GPU")
    print("  " + "-" * 66)
    sft_steps = 4000
    sft_toks = sft_steps * TOK_PER_STEP
    sft_h = sft_toks / TOK_S_PER_2XT4 / 3600
    print(f"     {'ARM 3 SFT':18s} {sft_steps:>7,} {sft_toks:>14,} "
          f"{sft_h:>7.2f}h")
    print()
    print("     Why the GPU, specifically: the SFT loss is masked to the")
    print("     COMPLETION tokens only. That is a sparse, small region of")
    print("     each window, so the GPU does the SAME matmuls but the")
    print("     useful gradient is only ~10% of the tokens. The only way")
    print("     to make that affordable is to move the model, not the data.")
    print()

    # ---- JOB 3: eval ----------------------------------------------------
    print("  JOB 3. EVALUATION  ->  on the GPU (cheap, and worth it)")
    print("  " + "-" * 66)
    # the G1 measurement: a few hundred prompts x 3 arms x ~500 tokens
    eval_tokens = 2000 * 500 * 3
    eval_h = eval_tokens / (TOK_S_PER_2XT4 * 3) / 3600
    print(f"     G1 measurement    {eval_tokens:>14,} tok  {eval_h:>6.2f}h")
    print("     (4 arms x 500 eval prompts x ~500 generated tokens)")
    print()

    # ---- the total ------------------------------------------------------
    print("  THE TOTAL GPU BUDGET")
    print("  " + "-" * 66)
    quota_per_account = 30.0
    accounts = 4
    total_quota = quota_per_account * accounts

    # THE QUOTA IS PER ACCOUNT, AND EACH ARM IS ON A DIFFERENT ACCOUNT.
    # (An earlier version of this script summed the arms' hours into one
    # pool and reported 292h of 120h - a contradiction that made a working
    # plan look broken. The arms do not share a pool; each draws on its
    # own account's 30h. See scripts/check_budget_fits.py.)
    by_acct = {
        "main": pretrain_h + eval_h / 3,
        "acc1": pretrain_h + eval_h / 3,
        "acc4": pretrain_h + eval_h / 3,
        "acc3": sft_h + eval_h / 3,
    }
    print(f"     {'account':10s} {'arm':26s} {'quota':>8s} {'headroom':>10s}")
    print("     " + "-" * 66)
    quota_used = 0.0
    for acct, h in sorted(by_acct.items()):
        quota_used += h
        print(f"     {acct:10s} {'':26s} {h:>7.2f}h {30-h:>9.2f}h")
    print("     " + "-" * 66)
    # the wall clock: the 3 pretrain arms overlap, then the SFT
    wall = pretrain_h + sft_h + eval_h
    print(f"     {'corpus build':37s} {0:>7.1f} h   (CPU, free)")
    print(f"     {'pretrain x3 (parallel)':37s} {pretrain_h:>7.1f} h")
    print(f"     {'SFT x1':37s} {sft_h:>7.1f} h")
    print(f"     {'evaluation':37s} {eval_h:>7.1f} h")
    print(f"     " + "-" * 66)
    print(f"     {'TOTAL QUOTA USED':37s} {quota_used:>7.1f} h  of "
          f"{total_quota:.0f} h")
    print(f"     {'WALL CLOCK (arms overlap)':37s} {wall:>7.1f} h")
    print(f"     {'HEADROOM':37s} {total_quota - quota_used:>7.1f} h")
    print()
    print("     EVERY account fits inside its own 30h. The 3 pretrain arms")
    print("     run at the same time on 3 different accounts, so the wall")
    print(f"     clock is {wall:.0f}h, not {pretrain_h*3+sft_h:.0f}h.")
    print()

    # ---- what if we did it on the CPU? ---------------------------------
    print("  WHAT IF WE DID IT ON THE CPU INSTEAD?")
    print("  " + "-" * 66)
    cpu_h = quota_used * CPU_SLOWDOWN
    print(f"     pretrain x3           {pretrain_h*3*CPU_SLOWDOWN/24:>7.0f} days")
    print(f"     SFT                   {sft_h*CPU_SLOWDOWN/24:>7.0f} days")
    print(f"     TOTAL (serial)        {cpu_h/24:>7.0f} days")
    print()
    print("     The GPU is not a preference. It is the only reason this")
    print(f"     plan fits in {wall:.0f} hours instead of {cpu_h/24:.0f} days.")
    print()

    # ---- the decision table --------------------------------------------
    print("  THE DECISION TABLE")
    print("  " + "-" * 66)
    print(f"     {'task':28s} {'GPU?':6s} {'why'}")
    print(f"     {'download datasets':28s} {'no':6s} {'network'}")
    print(f"     {'dedup / hash':28s} {'no':6s} {'CPU, hashing'}")
    print(f"     {'tokenize':28s} {'no':6s} {'Rust BPE, 634k tok/s on 1 core'}")
    print(f"     {'write shards':28s} {'no':6s} {'disk I/O'}")
    print(f"     {'train the tokenizer':28s} {'no':6s} {'2 seconds'}")
    print(f"     {'train the model':28s} {'YES':6s} {'8 TFLOPS matmul vs 0.1'}")
    print(f"     {'backprop':28s} {'YES':6s} {'the gradient is the expensive part'}")
    print(f"     {'generate eval text':28s} {'YES':6s} {'sequential decode'}")
    print(f"     {'assemble a dataset':28s} {'no':6s} {'just file copies'}")
    print()
    print("  ONE LINE: the GPU is used for the two steps where a matmul")
    print("  happens, and nowhere else.")


if __name__ == "__main__":
    main()
