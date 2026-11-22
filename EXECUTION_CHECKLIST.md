# EXECUTION CHECKLIST — DELTAKEEP OMEGA

**Status as of 2026-11-22**

---

## ✅ VERIFIED READY

| Component | Status | Evidence |
|---|---|---|
| 7-gate numerical validator | **GO TRAIN** | `model/check_real.py` — 7/7 PASS |
| Digit-atom tokenizer | **PASS** | `data/tokenizer_digit.py --verify` → 0 offenders, perfect roundtrip |
| **Corpus v3 builder** | **PASS (9/9 gates)** | `data/build_v3.py --smoke` + `scripts/check_corpus.py` |
| **Corpus v3 kernels** | **6 RUNNING** | `scripts/push_v3_kernels.py --status` |
| Kaggle wrapper (4 accounts) | **WORKS** | `scripts/kag.py accounts` / `quota` / per-account commands |
| Append-only ledger | **WORKS** | `scripts/ledger.py` |
| MASTER_PLAN.md | **WRITTEN** | 11 phases, pre-registered gates |
| LEDGER.md | **WRITTEN** | honest verdicts with 4 states |
| All 4 repos | **ARCHIVED** | in `parked/`, base is `deltakeep` |

---

## 🔥 RUNNING RIGHT NOW

**6 corpus v3 build kernels, free CPU, 4 accounts in parallel:**

| Account | Kernel | Target |
|---|---|---|
| main | `karthikeyanv2k/corpus-v3-fineweb` | 480M tok |
| acc1 | `family-acc1/corpus-v3-python` | 120M tok |
| acc3 | `family-acc3/corpus-v3-wikipedia` | 120M tok |
| acc4 | `family-acc4/corpus-v3-stories` | 120M tok |
| main | `karthikeyanv2k/corpus-v3-drills` | 180M tok |
| main | `karthikeyanv2k/corpus-v3-instructions` | 180M tok |

```bash
# watch them
cd X:\Ai\Temp\deltakeep
python scripts/push_v3_kernels.py --status

# pull a log when one finishes
python scripts/kag.py main kernels output karthikeyanv2k/corpus-v3-fineweb
```

**GPU quota is untouched (120h still fresh).** These are CPU builds.

---

## 🎯 NEXT: WHILE THE CORPUS BUILDS

### 1. WRITE `train/sft.py` (2-3 h local) — **THE UNLOCK**

No model in this project has ever had SFT. `HARD_TRUTHS.md` STONE 2 calls it
"the single biggest missing life stage". Everything else is downstream.

```
LOSS:    CE over COMPLETION tokens only (prompt masked to -100)
DATA:    the instructions shard (### Instruction:\n...### Response:\n...)
REPLAY:  10% generic pretrain stream (anti-forgetting — proven in domain/dapt.py)
LR:      1e-4 (10x lower than pretrain 3e-4), cosine, warmup 100
STEPS:   ~4,000  =  ~131M SFT tokens
MASK:    assert >=60% of non-masked tokens are completion tokens
BAR:     instruction-follow +10 pts, generic held-out loss <= +0.15 nats
```

**Why we write our own instead of using `trl`:** `trl` is not guaranteed on
Kaggle's image and its version churn has burned Kaggle sessions before. ~120
lines on top of the existing `train/loop.py` gives exact control over masking,
replay, and gates.

### 2. WRITE `train/dataset.py` v3 mode (1 h local)

The corpus is now PER-SOURCE SHARDS. The loader must:
- open every `shard_*_train_u16.bin`
- sample a window from a source with probability = that source's share
- mmap (O(1) memory, no full load)
- keep the eval shards separate

### 3. WRITE `eval/v3_instruct.py` (1 h local) — **THE MEASUREMENT**

If you cannot measure it, you do not know it worked. This is the Phase 2 gate
(G1). It must report:
- instruction-follow pass rate (vs the base model)
- generic held-out loss delta (the forgetting check)
- per-domain losses (not blended — dfvm v12 proved blended metrics hide truth)

### 4. JOIN THE SHARDS (once the 6 kernels finish)

Each kernel writes `/kaggle/working/v3/shard_<source>_train_u16.bin`. Upload
each as a Kaggle dataset, attach all 6 to the training kernel, and run the
G0c gate on the joined set before ANY training.

---

## 📋 THE GATE LADDER

```bash
# G0  7-gate validator          model/check_real.py              (7/7 PASS)
# G0b O(1) parity               eval/o1_parity.py                (must stay green)
# G0c Corpus v3 gate            scripts/check_corpus.py <dir>    (9/9 PASS)
# G0d Digit-atom assertion      data/tokenizer_digit.py --verify (PASS)
# G0e Seat-address parity       (not yet ported)                 (5 min local)
# G1  SFT improves instruction  +10 pts, generic <= +0.15 nats    (1 session)
# G2  DPO improves over SFT     +5 pts, generic <= +0.05 nats     (1 session)
# G3  Number precision          call_exact >=85%, add3 >=5/7, transposition <5%
# G4  NIAH memory               itp >=1.0 @ 4k, >=0.5 @ 16k
# G5  Behaviour bench           7/7 answerable, 5/5 traps refused
# G6  Tool loop live            call_exact >=85% with interception
# G7  Rust parity               logits within envelope
# G8  Rust throughput           200+ tok/s q4, <=2 GB VRAM
```

---

## 🔑 KEY NUMBERS

| Number | Meaning |
|---|---|
| **120 h** | GPU quota, all 4 accounts, untouched by the CPU builds |
| **0.48/digit** | The measured precision wall (compounds to ~5% per 4-digit number) |
| **31.1% → 53.1%** | Digit identity gain from atomization (dfvm v17a, verified here) |
| **seat_scale = 0.9910** | Seat-address learned and kept (dfvm v17b) |
| **17 → 25/42** | Drills-as-data lever (dfvm A2 — biggest single win) |
| **0.625 fresh routing** | DFVM pointer at real dims, 2,400× chance |
| **0.102 nats @ 900 tok** | Current NIAH itp — target >1.0 @ 4k (Phase 4) |
| **GAMMA_HI 0.999 → 0.9999** | 10× retention half-life (one line change) |
| **0.08 KB/tok flat** | O(1) state at 1M tokens (already proven) |
| **0 hallucinations** | AFOT-Ai benchmark (consensus + refusal) |
| **0.003 exact dup** | Corpus v3 duplicate rate (v1 was 0.96) |

---

## 🚫 ANTI-GOALS

- ❌ Train a bigger model (120 h ≠ 0.6B clean run)
- ❌ Scratchpad/CoT math data (dfvm v13: 1/42 → 1/42)
- ❌ Digit-SPLIT-with-spaces (dfvm v14A: 0/42, worse)
- ❌ DFVM pointer in mainline (A2 control matched it)
- ❌ Q2 quantisation (Q4 floor — Q2 kills small models)
- ❌ New gates to explain failures
- ❌ Deleting code (archive in `parked/`, don't delete)
- ❌ Copying the 3-day checkpoint (we go from scratch on corpus v3)

---

## 🔎 THE CHAIN STATE (resolved)

The 3-day run's checkpoint (step 11500, 332M params, loss 0.988) was found
on the USB drive `F:` (DriveType 2 = Removable) at
`F:\deltakeep\kaggle-logs\log19\ai\train\ckpts\`. It is INTACT.

**But we are NOT using it.** The corpus is being rebuilt because the old one
had a verbatim eval leak, 96% duplicate 64-grams, 87% TinyStories, and no
instructions. Warm-starting on a model trained with a leaked eval set would
give a false baseline.

**Note for the record:** copies of that 3.6 GB file from USB produced
CORRUPT output twice (465 bytes long, then 11 MB long) on both X: and D:.
`scripts/copy_verify.py` and `scripts/check_pt_tail.py` exist because of
that. The USB drive reads at ~2 MB/s.

---

**One brain. O(1) memory. Verified tools. Honest refusals. No ceremony.**

*While the corpus builds: write `train/sft.py`. That is the unlock.*
