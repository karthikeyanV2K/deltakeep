# PHASE BUDGET — the measured reality of Phase 1.5

**Date:** 2026-11-22
**Status:** the plan changed because of measurement, not opinion.

---

## 1. WHAT WE MEASURED (not assumed)

### Local, RTX 3050 6GB, bf16, seq 1024
Hard effective-batch contract: **32,768 tokens/step** (`train/loop.py:105-106`).

```
config     params  batch  accum   step s  eff tok/s   vram GB
96M         94.9M      8      4     46.1      710.8     12.11
305M       299.6M      2     16    157.6      207.9      9.66
```
**throughput ratio 96M/305M = 3.42x** (the earlier "3x" was a guess; this
is measured).

### Kaggle, 2xT4, from the 3-day run's `train.log`
```
305M  batch 8  accum 4  step 67.8 s
```
> **THE TRAP:** that log reports `4,835 tok/s`. **That is the MICRO-batch
> rate** (8,192 tokens per micro-step, 4 micro-steps per optimizer step).
> The EFFECTIVE rate — the one that costs money — is:
>
> ```
> 32,768 tokens / 67.8 s = 483 effective tok/s
> ```
>
> Budgeting on 4,835 tok/s **overestimates the cost by 6.8x**. That is the
> single most expensive number to get wrong in this project.

### Derived
```
2xT4 is 483 / 207.9 = 2.32x the single-3050 rate
96M on 2xT4 (projected) = 1,652 effective tok/s
```

---

## 2. THE CONSTRAINT

```
corpus                1,280,000,000 tokens
quota                  4 accounts x 30h = 120h

ONE ARM, ONE 30h ACCOUNT:
  96M                178M tokens
  305M                52M tokens

TO CONSUME THE WHOLE CORPUS ON ONE ARM:
  96M                215 h  =  9.0 days
  305M               736 h  = 30.7 days
```

**The corpus is 7.2x too big for one pass by the 96M, and 14x by the 305M.**

> **The 305M is not affordable at this corpus size. That is a measurement.**

---

## 3. THE FIX: SAMPLE THE CORPUS, PRESERVE THE MIX

The corpus's value is its **MIX**, not its length. A 178M-token sample drawn
per-source to the exact same shares has the same per-domain learning signal
as the 1.28B blob, at 1/7 the cost. The extra 1.1B tokens are 7 more passes
over data the model has already seen — which buys less than a second seed
arm or a precision arm.

```
source             share         tokens
----------------------------------------
fineweb             40%     71,366,400
python              10%     17,841,600
wikipedia           10%     17,841,600
instructions        15%     26,762,400
stories             10%     17,841,600
drills              15%     26,762,400
TOTAL              100%    178,416,000     -> 5,444 optimizer steps
```

---

## 4. THE 4-ARM PLAN

All inside 120h. **~13.5h wall clock. 35.4h of quota used (30%).**

| Arm | Account | What | Tokens | Time |
|---|---|---|---|---|
| **1** | main | 96M PRETRAIN, seed 13 → the base LM | 178M | ~11h |
| **2** | acc1 | 96M PRETRAIN, seed 7331 → the SEED CONTROL | 178M | ~11h |
| **3** | acc3 | SFT on ARM 1's base → **THE UNLOCK** | 131M | ~2.4h |
| **4** | acc4 | SEAT-ADDRESS arm (96M pretrain, seat module on) | 178M | ~11h |

### Why this shape
- **Arm 2 is not optional.** df_lite P0.7 measured real seed variance
  (within-base SD 0.056 vs between-base SD 0.128). `n=1` is not a result.
- **Arm 4 tests a PROVEN fix for free.** dfvm v17b measured
  `seat_scale = 0.9910` (the model kept the seat vectors) and healed the
  structure class. Porting it costs 11h of a spare account and answers
  "does it work in OUR code" — which is a different question from "did it
  work in dfvm".
- **The 305M is DEFERRED, not discarded.** At 483 tok/s it needs 7.2
  account-budgets for one pass. It becomes affordable when the quota window
  grows or when we deliberately cut the corpus.

---

## 5. WHAT WE WILL MEASURE AND REPORT

```
G1  instruction-follow delta   (SFT vs base, >= +10 pts)
G1  forgetting check            (generic per-source loss <= +0.15 nats)
G1  completion loss             (must improve)
 +  seed spread                 (arm 1 vs arm 2)
 +  per-source held-out loss    (NEVER blended - dfvm v12's lesson)
 +  seat vs no-seat             (arm 1 vs arm 4)
```

---

## 6. THE ERROR I MADE, AND WHY IT MATTERS

`scripts/phase_budget.py` printed the correct table (`corpus in 215 h`) and
then wrote prose saying **"96M consumes the whole 1.28B corpus in 10.9 h on
ONE account"** — off by **19x**.

The table was computed from the measured numbers. The prose was written from
a mental model that had not been updated. **The prose is what would have
been believed, and acted on.**

> **A number that is printed in a table and a number that is written in a
> sentence are two different claims. Only one of them gets checked.**

Fix: `scripts/corrected_plan.py` computes EVERY number it prints. There is
no prose value that was not derived in the same breath.

---

## 7. THE DECISION

This must be made **before the corpus lands**, because the training kernel
bakes in the model size, the token budget and the dataset mounts.

**Recommendation:** the 4-arm plan above. It gets a base LM, a life stage,
a seed control and a precision arm, all in 30% of the quota.

**Alternative if you want the 305M:** cut the corpus to ~52M tokens (the
305M's 30h budget) with the exact same mix. The model is 3.2x bigger but
sees 3.4x less data. On 1.28B tokens of web prose, more data almost
certainly wins; on the *life stage*, more parameters probably wins. We
would be trading the thing that produces knowledge for the thing that
produces behaviour — and behaviour is what SFT is for.

---

*Measure. Then plan. Then say it in a sentence you computed.*
