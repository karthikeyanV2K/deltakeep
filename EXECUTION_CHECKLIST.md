# EXECUTION CHECKLIST — DELTAKEEP OMEGA

**Status as of 2026-11-22 (late)**

---

## ✅ VERIFIED READY

| Component | Status | Evidence |
|---|---|---|
| 7-gate numerical validator | **GO TRAIN** | `model/check_real.py` — 7/7 PASS |
| Digit-atom tokenizer | **PASS** | `data/tokenizer_digit.py --verify` → 0 offenders |
| **Corpus v3 builder** | **PASS (9/9 gates)** | `data/build_v3.py --smoke` + `scripts/check_corpus.py` |
| **Per-source shard loader** | **PASS** | `train/dataset.py --check` — sampled mix within 1% of declared |
| **SFT trainer** | **SMOKE PASS** | `train/sft.py --smoke` — mask + replay + ckpt paths live |
| **SFT mask gate** | **PASS (6/6)** | `scripts/check_sft_mask.py` — mask is provably exact |
| **SFT data gate** | **PASS (6/6)** | `scripts/check_sft_data.py` |
| **G1 measurement** | **WORKS** | `eval/v3_instruct.py` — measured a 5-step model at 0% (honest) |
| Kaggle wrapper (4 accounts) | **WORKS** | `scripts/kag.py accounts` / `quota` / per-account commands |
| Append-only ledger | **WORKS** | `scripts/ledger.py` |
| MASTER_PLAN + PHASE_REASONING + CORPUS_BUILD_REPORT | **WRITTEN** | 3 docs |
| All 4 old repos | **ARCHIVED** | in `parked/`, base is `deltakeep` |

---

## 🔥 RUNNING RIGHT NOW

**6 corpus v3 build kernels, free CPU, 4 accounts in parallel, each uploading
its shard as a Kaggle dataset:**

| Account | Kernel | Target | Dataset it will create |
|---|---|---|---|
| main | `corpus-v3-fineweb` | 480M tok | `karthikeyanv2k/corpus-v3-fineweb` |
| acc1 | `corpus-v3-python` | 200M tok | `family-acc1/corpus-v3-python` |
| acc3 | `corpus-v3-wikipedia` | 120M tok | `family-acc3/corpus-v3-wikipedia` |
| acc4 | `corpus-v3-stories` | 120M tok | `family-acc4/corpus-v3-stories` |
| main | `corpus-v3-drills` | 180M tok | `karthikeyanv2k/corpus-v3-drills` |
| main | `corpus-v3-instructions` | 180M tok | `karthikeyanv2k/corpus-v3-instructions` |

```bash
# watch them
cd X:\Ai\Temp\deltakeep
python scripts/push_v3_kernels.py --status

# when they finish, the datasets appear as:
python scripts/kag.py accounts
```

**GPU quota is untouched (120 h fresh).** These are CPU builds.

---

## 📊 WHAT THE FIRST BUILD TAUGHT (docs/CORPUS_BUILD_REPORT.md)

```
tokens_total 1,200,000,010   leak_found False   digit_atom True
```

The corpus BUILT. But the mix gate caught:
- `fineweb` 71.3% (should be 40%) — one kernel built all sources
- `python` 0.3% — Kaggle has no local stdlib to crawl
- `instructions` 0.2% — the old 50×-shortfall loader

All three are FIXED and the kernels re-pushed.

---

## 🎯 NEXT: WHEN THE CORPUS LANDS

```bash
# 1. verify the 6 datasets exist
python scripts/kag.py main datasets list -m --page-size 30
python scripts/kag.py acc1 datasets list -m --page-size 30
python scripts/kag.py acc3 datasets list -m --page-size 30
python scripts/kag.py acc4 datasets list -m --page-size 30

# 2. attach them to the training kernel and run the G0c corpus gate
#    (train/dataset.py --check on the attached shards)

# 3. PHASE 1.5 — PRETRAIN the base LM on corpus v3        <- GPU, ~28h
#    model: 305M hybrid (d1024 L20 H16)
#    tokens: ~1.2B, steps ~36,000, LR 3e-4 -> 3e-5
#    BAR: per-source held-out loss all better than v2's 2.975

# 4. PHASE 2 — SFT the base LM                              <- GPU, ~28h
#    python train/sft.py --steps 4000 --base <base.pt>
#    BAR (G1): follow_delta >= +10 pts AND forgetting <= +0.15 nats
#              AND completion loss improved

# 5. measure
#    python eval/v3_instruct.py --ckpt <sft.pt> --base <base.pt>
```

---

## 📋 THE GATE LADDER

```bash
# G0  7-gate validator          model/check_real.py              (7/7 PASS)
# G0b O(1) parity               eval/o1_parity.py                (must stay green)
# G0c Corpus v3 gate            scripts/check_corpus.py <dir>    (9/9 PASS)
# G0d Digit-atom assertion      data/tokenizer_digit.py --verify (PASS)
# G0e SFT data gate             scripts/check_sft_data.py <dir>  (6/6 PASS)
# G0f SFT mask gate             scripts/check_sft_mask.py <dir>  (6/6 PASS)
# G0g Loader self-check         train/dataset.py --check <dir>   (mix within 1%)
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
| **1.2B** | The corpus that built (1,200,000,010 tokens) |
| **0.24%** | FineWeb exact-dup rate (v1 was 96%) |
| **77.3%** | Instruction code share (was 4% before the fix) |
| **0.48/digit** | The measured precision wall (compounds to ~5% per 4-digit number) |
| **31.1% → 53.1%** | Digit identity gain from atomization (dfvm v17a, verified here) |
| **seat_scale = 0.9910** | Seat-address learned and kept (dfvm v17b) |
| **17 → 25/42** | Drills-as-data lever (dfvm A2 — biggest single win) |
| **0.625 fresh routing** | DFVM pointer at real dims, 2,400× chance |
| **0.102 nats @ 900 tok** | Current NIAH itp — target >1.0 @ 4k (Phase 4) |
| **GAMMA_HI 0.999 → 0.9999** | 10× retention half-life (one line change) |
| **0.08 KB/tok flat** | O(1) state at 1M tokens (already proven) |
| **0 hallucinations** | AFOT-Ai benchmark (consensus + refusal) |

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
- ❌ Loosening a gate silently (the stories exemption is reasoned AND recorded)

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

## 🧠 THE FIVE BUGS THE GATES CAUGHT (before any GPU hour)

1. **50× instruction shortfall** — the loader returned after the first source
2. **Shared-run eval leak** — 5 Python docs shared 28–90% of their 64-grams
3. **4% code share** — consuming sources in order starved CodeAlpaca
4. **Truncation eating the completion** — `ids[:seq]` cut the response
5. **Monolithic build** — one kernel built all 6 sources, so the mix was wrong

**That is the method working. Six gates, zero GPU hours wasted.**

---

**One brain. O(1) memory. Verified tools. Honest refusals. No ceremony.**

*While the corpus rebuilds: nothing left to write. The pipeline is complete
end-to-end and every gate is green. Next action is Phase 1.5 (pretrain).*

> **UPDATE 2026-11-30 — Phase 1.5 was attempted and it DIVERGED.** The
> pretraining arms at LR 3e-4 diverged, and so did the full 5,444-step re-run
> at LR 3e-5. The learning rate is **not** the fix and must not be recorded
> as one. The mechanism is still open, three candidate causes have been
> measured and ruled out, and **no GPU run should be launched until the
> mechanism is known.** See `docs/PRETRAIN_DIVERGENCE.md` (§3.2 the
> falsification, §3.3 the corpus drift, §3.4 what was ruled out, **§3.5 the
> geometry test, run correctly**, §5.2 the preregistered geometry test) — and
> note that the zero-GPU probes in `runs/` are **read-only** and cost nothing.
>
> **BEFORE BELIEVING ANY PROBE'S NUMBERS, RUN THE GATES.** One command
> checks the whole record:
> ```
> python runs\verify_all.py
> ```
> It runs the probe's own gates (`runs\_diag_dk_paramspace_check.py` — 8
> checks; `runs\_diag_dk_drift2_selftest.py` — 11 checks), checks that the
> write-up matches its artefact (`runs\_render_drift2_table.py --check`),
> checks every quoted number against the artefact with its own independent
> formatting (`runs\_verify_drift2_claims.py` — 58 checks), checks that the
> artefact is a **full** run and not the short mode, and prints **one table
> with one verdict**. It is read-only, and it has its own proof that it can
> report a failure (`python runs\verify_all.py --self-test`).
>
> The corrected probe had **two more defects of its own** after the first
> three were fixed, so "it was fixed" is not a state this project has
> reached.
