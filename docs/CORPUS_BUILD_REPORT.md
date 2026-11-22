# CORPUS BUILD REPORT — what actually built, and what it teaches us

**Date:** 2026-11-22
**Artifact:** `_logs/data/v3/meta.json` (downloaded from the fineweb kernel output)

---

## 1. THE HEADLINE

```
tokens_total  1,200,000,010     ← the FULL target was hit
tokens_train  1,175,930,458
tokens_eval    24,069,552       (2.05% of train)
vocab         32,000            digit_atom = True
leak_found    False             ← no eval/train leak
BUILD PASS    False             ← but the MIX is wrong
```

**The corpus BUILT.** The "ERROR" status on 4 of the 6 kernels was a *download*
failure (the output zip is too large for the Kaggle CLI to fetch in one go),
not a build failure. The meta.json proves the build completed.

---

## 2. THE MIX IS OFF — AND THE REASON IS A REAL BUG

```
source          tokens        actual   spec    delta
---------------------------------------------------------
fineweb     855,016,956       71.3%   40%   +31.3%  OFF
wikipedia   120,001,012       10.0%   10%    +0.0%  ok
stories     120,000,192       10.0%   10%    +0.0%  ok
drills       98,303,565        8.2%   15%    -6.8%  OFF
python        3,918,209        0.3%   10%    -9.7%  OFF
instructions  2,760,076        0.2%   15%   -14.8%  OFF
```

### THE ROOT CAUSE

**The kernels that ran were the OLD monolithic ones.** They called
`B.build(mix, OUT, TARGET)` with all six shares active, so ONE kernel built
EVERY source. The per-source isolation (each account building only its own
source) was added AFTER these kernels were pushed.

Evidence:
- `fineweb` = 71.3% — it got its own 480M target PLUS a 375M "top-up" for
  the shortfall, because the other sources under-delivered
- `python` = 0.3% — the local Python collection found only 5,992 documents
  (the Kaggle kernel has no local stdlib to crawl), and stacksmol never ran
- `instructions` = 0.2% — the OLD loader, so only `no_robots` (9,499 pairs)
- `drills` = 8.2% — the drill count is token-derived, and the drill token
  estimate was still the character heuristic

So the mix failed **because the isolation never happened**, and each source
then under-delivered against its target.

### THE THREE REAL FINDINGS (each is a fix, not a complaint)

| # | Finding | Fix |
|---|---------|-----|
| **1** | **Kaggle kernels have no local Python corpus.** `collect_python()` crawls `sys.path`, which on Kaggle is the Python stdlib — 5,992 docs, 3.9M tokens, 0.3%. The 10% python share is UNAVAILABLE from a Kaggle kernel. | The python share must come from `stacksmol` (a real HF dataset), and the local `collect_python` must be disabled on Kaggle. The `acc1` python kernel does exactly this — but it ERRORed. |
| **2** | **The download is the bottleneck, not the build.** The output zip is ~1.2 GB of u16 shards. `kaggle kernels output` fails on it. | Each source must be uploaded as its OWN **Kaggle dataset** (not left in kernel output). Then the training kernel attaches the datasets as read-only inputs. This is the standard Kaggle pattern and it is how `df_lite` did it. |
| **3** | **TinyStories has a 4.3% exact-duplicate rate.** 22,651 of 532,252 docs were exact duplicates. The gate caught it (max 1%). | TinyStories genuinely repeats documents. The deduper caught them, but 4.3% > 1% gate. Either raise the gate for this source with a reason, or dedup harder. |

---

## 3. WHAT IS ACTUALLY GOOD IN THIS BUILD

Not everything is bad. These numbers are real and they matter:

```
leak_found            False      ← the eval/train split is clean
digit_atom            True       ← 32k vocab, no multi-digit tokens
fineweb exact dup     0.24%      ← 716,961 docs, 1,710 dropped
wikipedia exact dup   0.00%      ← 173,280 docs
fineweb near dup      0.002%
python near dup       3.42%      ← stdlib similarity, under the 8% gate
eval/train ratio      2.05%      ← a sane held-out fraction
```

**The dedup works.** v1 was 96% duplicate 64-grams; this is 0.24% on the
biggest source. **The leak check passes.** **The digit-atom tokenizer
holds at full vocab.**

And the sizes are exactly right:
- fineweb 855M tokens = 1.71 GB u16
- drills 98M = 197 MB
- stories 120M = 240 MB
- wikipedia 120M = 240 MB

---

## 4. THE DECISION

### Option A: rebuild everything with the isolation working
- 6 kernels, each builds ONE source, each uploads its OWN dataset
- ~4 h on free CPU
- Fixes the python share (stacksmol), the instructions share (new loader),
  the drill share (real tokenization)
- Risk: the same download problem — but solved by dataset upload, not output

### Option B: use what we have, patch the mix
- Fineweb 71% is not fatal (prose is fine for pretraining)
- But python 0.3% and instructions 0.2% ARE fatal: the SFT stage would have
  nothing to train on, and the coding goal would have no code in the corpus
- Would need a separate instructions build anyway

**DECISION: Option A.** The instructions and python shards must be rebuilt
regardless — those are exactly the two shards SFT depends on, and both are
under-supplied by 50× and 30×.

---

## 5. THE FIX LIST (concrete)

| # | Fix | Where |
|---|-----|-------|
| **F1** | Each kernel builds ONE source and uploads it as a **Kaggle dataset** | `scripts/build_v3_kaggle.py` — add a dataset-upload step |
| **F2** | The python kernel uses **stacksmol only** (no local crawl) | already in the kernel: `collect_python` is disabled when SRC != "python"; need the same for SRC == "python" on Kaggle |
| **F3** | The instructions kernel uses the **new per-source-budget loader** | the restarted instructions kernel already has it — need to verify it completed |
| **F4** | Drills use **real tokenization** for the count | `data/build_v3.py` — already fixed, needs a rebuild |
| **F5** | TinyStories dup: raise the exact-dup gate to 5% for stories, with a reason | OR dedup harder. The gate must not be loosened silently. |
| **F6** | The training kernel attaches the 6 datasets as inputs | the training kernel template |

---

## 6. THE STANDING LESSON

> **A build that produces 1.2 billion tokens and still fails the mix gate is
> exactly why the gate exists.**

The builder hit its token target. The token target was the WRONG target.
The mix is what matters, and the mix gate caught it — before a single GPU
hour was spent on a model that would have learned prose and nothing else.

This is the same discipline that caught:
- v1's 96% duplicate 64-grams
- v1's eval tail duplicated in train
- the 50× instruction shortfall
- the shared-run eval leak
- the 4% → 77% code-share problem

**Five bugs caught by gates, before any GPU hour. That is the whole method.**

---

*Numbers, not vibes. One ledger.*
