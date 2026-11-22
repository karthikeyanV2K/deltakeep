# PHASE REASONING — why the order is what it is

**Written:** 2026-11-22, after the corpus kernels were fired.

This file records the dependency reasoning, because the ORDER is a decision,
not an obvious sequence. It also records two corrections to the plan that
this reasoning produced.

---

## 1. THE DEPENDENCY GRAPH (ground truth)

```
                    ┌──────────────────────────────────────┐
                    │  PHASE 1: corpus v3 build            │
                    │  (6 kernels, 4 accounts, free CPU)   │
                    │  RUNNING NOW                         │
                    └───────────────┬──────────────────────┘
                                    │
                                    ▼
                    ┌──────────────────────────────────────┐
                    │  PHASE 1.5: PRETRAIN base LM  ◀── NEW│
                    │  (needs corpus v3 + GPU)             │
                    └───────────────┬──────────────────────┘
                                    │
                                    ▼
                    ┌──────────────────────────────────────┐
                    │  PHASE 2: SFT (completion-only CE)   │
                    │  THE UNLOCK                          │
                    └───────────────┬──────────────────────┘
                                    │
                                    ▼
                    ┌──────────────────────────────────────┐
                    │  PHASE 2.5: DPO                      │
                    └──────────────────────────────────────┘
```

### THE CORRECTION: MASTER_PLAN.md was missing Phase 1.5

The original plan went straight from Phase 1 (corpus) to Phase 2 (SFT).
**That is impossible.** SFT instruction-tunes a model; it cannot create
language understanding from nothing. You cannot instruction-tune a model
that has never learned language.

`HARD_TRUTHS.md` STONE 2 says SFT is "the single biggest missing life
stage" — and it is, but it is a stage that sits ON TOP of a base LM. The
base LM has to exist first.

**Phase 1.5 is now in the plan.** It is the same `train/loop.py` we already
have, pointed at the new corpus shards.

---

## 2. WHY THE LOCAL WORK COMES FIRST

Everything below can be done while the corpus builds, because it does not
depend on the corpus being finished.

| Step | Depends on corpus? | Why now |
|------|--------------------|---------|
| **A. Fix the instruction loader** | ❌ no | **TIME-CRITICAL** — the running instructions kernel had a 50× shortfall. Restarting it needed the fix. |
| **B. `train/dataset.py` v3 mode** | ❌ no | The loader must know the per-source shard layout before SFT can read it. |
| **C. `train/sft.py`** | ❌ no | Pure code. Needs B's interface, not B's output. |
| **D. `eval/v3_instruct.py`** | ❌ no | The G1 measurement. Needs C's metric definition, not C's run. |
| **E. Pretrain base LM** | ✅ yes | Phase 1.5. The first thing that needs the corpus. |
| **F. SFT** | ✅ yes + E | The unlock. |

### Why A → B → C → D (and not C first)

- **A is time-critical.** The instructions kernel was RUNNING with a loader
  that returned after the first dataset that yielded. Measured: `no_robots`
  = 9,499 pairs = 3.6M tokens for a 180M-token share. A **50× shortfall**.
  Every minute of delay was a minute of a wrong build.
- **B before C.** SFT reads shards. Writing SFT against the wrong data
  interface means rewriting it. B defines the interface.
- **D after C.** The eval must measure exactly what SFT optimises
  (completion-only CE) and produce the G1 number (instruction-follow +
  generic-loss delta). You cannot write the ruler before you know what you
  are measuring.

---

## 3. WHAT REASONING FOUND (bugs caught before they cost GPU hours)

### 3.1 The 50× instruction shortfall — **FIXED, KERNEL RESTARTED**

```
MEASURED   no_robots     9,499 pairs = 3,624,403 tokens
SPEC       instructions  180,000,000 tokens (15% of a 1.2B build)
SHORTFALL  50x
SYMPTOM    the corpus would ship 0.3% instructions, not 15%
           the SFT stage would have had almost nothing to learn from
ROOT CAUSE iter_dataset returned after the FIRST source that yielded
FIX        use ALL THREE sources (no_robots, OpenHermes, CodeAlpaca)
           and keep going until the token target is met
STATUS     instructions kernel RESTARTED with the fix
```

All three datasets were verified reachable. **CodeAlpaca matters** — our
target is a *coding* assistant, so the mix must be code-heavy, and the old
loader never reached it.

### 3.2 The truncation bug — **FIXED**

```
MEASURED   token length  mean 381  p50 302  p90 722  p99 1800  max 7990
           over 1024     342 pairs (3.6%)
SYMPTOM    the naive ids[:seq] truncation cuts the END of the pair
           — which is the RESPONSE, the only thing SFT learns from
           a pair with no completion is not a training example, it is noise
FIX        fit_pair(): trim the PROMPT from the front, keep the marker
           and the WHOLE completion; drop the pair if the completion
           alone cannot fit in the window
STATUS     smoke build reports "dropped-too-long 4" — the fix is live
```

### 3.3 The measurement bug in my own gate — **FIXED**

The first SFT data gate probed random 1024-token windows and took the LAST
marker in each. It reported "12 of 499 windows have an incomplete
completion".

**That was measuring the wrong thing.** A random window that cuts across a
pair boundary leaves a sliver after the final marker. That is a property of
random windows, not of the data.

The honest measurement segments the shard by marker — which is exactly what
the trainer will do — so the gate and the trainer agree on what a
"completion" is.

```
AFTER FIX  segments            767
            completion tokens   min 29  p50 288  p90 707  max 1731  mean 348
            mean fraction      0.3404 of a 1024 window
            examples/window    2.94
            ALL 5 GATES PASS
```

### 3.4 A plan gap — **Phase 1.5 added**

See §1. The original plan had no pretraining step between the corpus and
SFT.

---

## 4. THE ORDER, FINAL

```
RIGHT NOW (local, corpus is building):
  A ✅  instruction loader uses all 3 sources        DONE
  A ✅  fit_pair preserves the completion             DONE
  A ✅  instructions kernel restarted with the fix    DONE
  B ⬜  train/dataset.py v3 mode (per-source shards)
  C ⬜  train/sft.py (completion-only CE + replay)
  D ⬜  eval/v3_instruct.py (the G1 measurement)

WHEN THE CORPUS LANDS:
  E ⬜  G0c corpus gate on the joined shards
  E ⬜  G0/G0b re-run (7-gate validator + O(1) parity)
  E ⬜  PHASE 1.5 pretrain the base LM on corpus v3   ← GPU, ~28h
  F ⬜  PHASE 2 SFT the base LM                      ← GPU, ~28h
  F ⬜  G1 measure: instruction-follow +10 pts, generic <= +0.15 nats
```

---

## 5. THE MEASUREMENT DISCIPLINE (why there are this many gates)

Every gate in this project exists because a real failure slipped past a
weaker check:

| Gate | The failure it catches |
|------|------------------------|
| 7-gate validator | retention math drift, state blowup, dead gradients |
| O(1) parity | the O(1) claim becoming approximate |
| corpus gate C2 | multi-digit BPE tokens (the `'556'`/`'565'` reverse-order wall) |
| corpus gate C3 | eval tail duplicated in train (v1's leak) |
| corpus gate C4 | 96% duplicate 64-grams (v1's pass-weaving) |
| corpus gate C9 | 87% TinyStories (v1's mix) |
| SFT data gate M2/M3 | pairs with no completion (the truncation bug) |
| SFT data gate M4 | adjacent markers (empty completions) |
| append-only ledger | a verdict written from a sparse log tail (dfvm's false 0.000) |
| behaviour bench | code-valid ≠ behaviour-valid (pre-bit's deleted engine) |

**A gate is preregistered or it isn't a gate.** dfvm's standing rule, kept.

---

## 6. WHAT IS STILL UNKNOWN

Stated plainly, because the plan's whole value is honesty:

| Unknown | When we learn it |
|---|---|
| Does the 305M fit in 6GB/16GB with the corpus v3 shards? | Phase 1.5, first step |
| Is 1.2B tokens enough for the 305M? | Phase 1.5 val curve |
| Does instruction-follow actually move +10 pts? | G1 |
| Does the generic loss stay within +0.15 nats? | G1 |
| Will the per-source mix hold up in training, or will the loader's sampling drift? | Phase 1.5 val-per-source |
| Does 4 parallel Kaggle accounts actually give 4× throughput, or does the shared network serialise them? | Phase 1.5 wall-clock |

The last one is worth watching: 4 accounts × 30 h is only useful if they
run CONCURRENTLY. If Kaggle serialises the queue, the plan needs
re-planning. **The corpus builds are the free test of that assumption** —
6 kernels, 4 accounts, all RUNNING at once. If they finish in roughly the
time one would, parallelism works. If they take 4× as long, it does not.

---

*Reason first. Then code. Then measure. Then believe.*
