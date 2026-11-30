# MASTER_PLAN — DELTAKEEP OMEGA

**One system. Four repos consolidated. One base: `deltakeep`.**

> **Written:** 2026-11-21
> **Base repo:** `deltakeep` (this repo) — the only one with a proven, trained, parity-gated model.
> **Kaggle:** 4 accounts × 30 h = **120 h fresh** (verified 2026-11-21, resets 2026-11-28T00:00Z).
> **Local:** RTX 3050 6 GB, Python 3.13, PyTorch, Rust nightly 1.99.

---

## 0. THE ONE-PARAGRAPH VERSION

We have four honestly-tested systems and one missing stage. `deltakeep` has the best
model core (O(1) state, parity-proven). `dfvm` has the best *tool contract* (the
`CAL(...)` grammar) and the best *diagnostics* (the number-precision wall). `AFOT-Ai`
has the best *memory architecture* (consensus-gated, refuses instead of hallucinating).
`pre-bit` has the best *design thinking* (episode memory, role binding, honest refusal).
None of them has **SFT + DPO** — the "life stage" — and none of them has been trained on
data that was designed for the job. This plan keeps `deltakeep` as the base, rebuilds
the corpus properly, injects life, fixes number precision, adds the memory layer, and
ships a Rust runtime. Every step is gated. Every gate has a pre-registered bar.
No arm fires without a green gate.

---

## 1. WHAT WE KEEP, WHAT WE DROP

### 1.1 KEEP — from `deltakeep` (the base)

| Asset | Path | Why it stays |
|---|---|---|
| Retention core | `model/retention.py` | fp32 state, fp16 intra-chunk, fp64 log-cumsum, mask-before-exp. Production-grade numerical hygiene. **Do not touch the math.** |
| Hybrid model | `model/model.py` | 9× gated delta-rule + 3× sliding-window-512 RoPE SDPA, tied head. O(1) inference. |
| 7-gate validator | `model/check_real.py` | G1 drift fp32, G2 drift bf16, G3 cross-window carry, G4 no-global-TxT, G5 state bound, G6 learn-gate, G7 throughput. **Runs before every training session.** |
| Parity harness | `eval/o1_parity.py` | chunked-prefill == full-forward. The O(1) claim is a *tested property*, not a slogan. |
| NIAH harness | `eval/niah.py` | Paired needle, teacher-forced. The honest measure of memory range. |
| Fair-fight harness | `eval/fight.py`, `eval/baseline.py` | Equal-tokens, equal-wall-clock, equal-recipe baseline. |
| Chain protocol | `kaggle/v2big-runner/runner.py` | Pinned paths, marker-guarded pulls, `XAI_MIN_RESUME` seatbelt, integrity probe after every copy. |
| DAPT recipe | `domain/dapt.py` | LoRA r16 + 5% replay → **zero catastrophic forgetting** (py 3.76→3.72, generic 1.74→1.66). Proven. |
| Self-loop | `domain/selfloop.py` | Sandboxed pytest gate, generate→verify→keep. 17% pass on trained tasks. |
| Quant policy | `quant/ship.py` | NF4 double-quant + **Q4 floor** (Q2 kills small models). |
| Thermal pacer | `train/thermal.py` | 0–3 s micro-idles, 74–83 °C band. Survives 3-day runs. |

### 1.2 KEEP — from `dfvm` (the tool + the diagnostics)

| Asset | Source | Why it stays |
|---|---|---|
| **Tool contract** | v15 `CAL(expr)` → harness computes → block closes | Learned byte-clean at 120M. `call_exact` 33% → 43% under relay. **The "no-copy" rule is proven: delete the A: copy step.** |
| **Drills-as-data** | A2 control recipe | 17/42 → **25/42** call_exact from drills as plain LM text (~15% of batches). No new machinery. *This was the single biggest win of the dfvm project.* |
| **Seat-address** | v17b | Learned `seat_scale = 0.9910` — the model *kept* the seat vectors. Fixes digit-RUN collapse. **One-variable, proven-positive.** |
| **Digit-atom tokenizer** | v17a | Digit identity 31.1% → **53.1%** (2×). Zero token contains 2+ digits. |
| **The wall diagnosis** | `RESULTS.md` deep-analysis | "Precision of number handling, not compute." Digit-exact 0.48 × 4 chained decisions × open-loop collapse = ~5%/number. **This is the single most valuable paragraph in the portfolio.** |
| **Pointer mechanism** | v18 `ptr_head` | Fresh class-anchor routing **0.625** top-1 at real dims (chance 0.00026). Starved, never scored, **parked not dead**. |

### 1.3 KEEP — from `AFOT-Ai` (the memory architecture)

| Asset | Source | Why it stays |
|---|---|---|
| **Consensus gate** | `src/consensus.rs` | A claim is emitted only if ≥2 independent sources agree. Kills the single-source hallucination class. |
| **Refusal as a mechanism** | `src/generator.rs` | Statements below threshold are **dropped, not softened**. 12/12 bench, 5/5 traps refused, 0 hallucinations. |
| **HAM error memory** | `src/ham.rs` | Wrong answer → correction → stops recurring. Human correction loop. |
| **Statement graph** | `src/sgmc.rs` | Multi-hop composition over *verified nodes only*. |
| **Bench harness** | `src/bench.rs` | Answerable-vs-trap cases, citation fidelity, refusal accuracy. **Copy this scoring function verbatim.** |
| **Zero-dep Rust** | `src/` + `Cargo.toml` | Pure std + optional `wgpu`. Target: RPi 4, <500 MB, <100 ms/query. |

### 1.4 KEEP — from `pre-bit` (the design thinking)

| Asset | Source | Why it stays |
|---|---|---|
| **Episode memory** | `src/episode.rs` | A remembered *happening*, not a vector: `{scene, speaker, polarity, ise, slots[8], roles[8]}`. The right unit for research notes. |
| **Role binding** | `src/lib.rs` | AGENT / ACT / PATIENT / PROP — "who did what to whom" without a POS tagger. |
| **Concept cells + sense splitting** | `src/concept.rs` | One spelling → multiple senses. Prevents `bank/thin/blink` smearing. |
| **Honest refusal** | `src/inference.rs` | `Answer::refuse()` when no episode matches. |
| **The deletion lesson** | `FAILURE.md` | "37/37 unit tests passing, and deleted anyway — the suite validated the CODE, not the BEHAVIOR." **Every gate in this plan must test behaviour, not shape.** |

### 1.5 DROP — and why

| Dropped | Reason |
|---|---|
| `dfvm` DFVM pointer head (mainline) | A2 control scored the same (25 vs 23 on n=42). The +6 was drill-data, not pointing. Parked in `parked/`, not in the mainline. |
| `dfvm` scratchpad math corpus | v13: format learned, computation not. 1/42 → 1/42. The scratchpad is not the fix; the tokenizer is. |
| `dfvm` digit-SPLIT-with-spaces | v14A: **0/42**, worse than baseline. Spaced digits alone break the tokenizer; atomization is what helps. |
| `pre-bit` v1/v2 engines | Deleted by the owner after honest evaluation. Only the design survives. |
| `pre-bit` valence-bleed propagation | `src/lib.rs`: valence spreads to *every* word in the sentence. Role system exists but is bypassed. **Never resurrect this.** |
| `pre-bit` substring matching | `src/inference.rs`: `"car"` matches `"carpet"/"art"/"scar"`. Use token-boundary match or the AFOT cosine path. |
| `AFOT-Ai` Stage 8 (skills) | `[ ]` unchecked — `sandbox.rs`, `skills.rs`, procedural charts never written. **Re-implement on Rust candle, not wasmtime** — see §6. |
| `deltakeep` corpus v1 | 87% TinyStories, 96% duplicate 64-grams, **eval tail verbatim-duplicated in train**. Replaced wholesale. |

---

## 2. THE THREE ROOT CAUSES (why nothing worked yet)

| # | Root cause | Evidence | Cure in this plan |
|---|---|---|---|
| **1** | **No life stage.** No SFT, no DPO, no rejection sampling on ANY model. Every eval measured a base LM trying to do an assistant's job. | `HARD_TRUTHS.md` STONE 2 — *"breakable; this is the single biggest missing life stage"* | **Phase 2** — SFT + DPO, own implementation (§4) |
| **2** | **Number precision.** 2-digit numbers are 100% atomic BPE ids; 3-digit ~16% atomic and splits are **not place-consistent**. `'556'` and `'565'` tokenize to the same two tokens **in reverse order**. | `dfvm/RESULTS.md` deep-analysis §1, §6 | **Phase 3** — digit-atom tokenizer + seat-address + balanced corpus |
| **3** | **Eval protocol gaps.** dfvm's in-kernel probe had **no live LOAD interception** → pointer declared "0.000". `addr_top1` logged only on drill steps (21/22 events were corpus steps) → false flat line, corrected only by teacher-forced audit. deltakeep's blended NLL hid domain truth. | `dfvm/RESULTS.md` Part 7 + correction; `ARCHITECTURE.md` §4 | **Phase 1** — per-domain eval stack + teacher-forced batteries, written BEFORE the runs |

---

## 3. THE TARGET SYSTEM

```
┌──────────────────────────────────────────────────────────────────────────┐
│ L5  SKILL CORE        deltakeep 305M (d1024 L20 H16)                     │
│                       + SFT + DPO  (Phase 2)                             │
│                       + digit-atom tokenizer (Phase 3)                   │
│                       + seat-address module (Phase 3)                    │
├──────────────────────────────────────────────────────────────────────────┤
│ L4  TOOL LOOP         CAL(expr) contract (dfvm v15, proven)              │
│                       + pytest/sandbox gate (deltakeep selfloop, proven) │
│                       + AFOT verification: drop-if-unverified            │
├──────────────────────────────────────────────────────────────────────────┤
│ L3  EPISODIC MEMORY   O(1) retention state (parity PROVEN)               │
│                       + sleep consolidation → persistent store (FLAGSHIP)│
│                       + AFOT consensus gate on writes                    │
├──────────────────────────────────────────────────────────────────────────┤
│ L2  KNOWLEDGE STORE   pre-bit episode memory (who did what to whom)      │
│                       + AFOT statement graph (verified nodes only)      │
│                       + HAM error memory (corrections stick)            │
├──────────────────────────────────────────────────────────────────────────┤
│ L1  RUNTIME           Rust candle engine, q4-at-load, 200+ tok/s          │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 4. PHASES

### PHASE 0 — FREEZE & INVENTORY (0.5 h, local, no GPU)

**Goal:** a truthful ledger of what exists, so no phase plans against a ghost.

| # | Action | Output |
|---|---|---|
| 0.1 | `git tag` all 4 repos at current HEAD; verify `git log origin/..HEAD` is empty | Recovery anchors |
| 0.2 | Inventory Kaggle: kernels + datasets per account (script `scripts/kaggle_inventory.py`) | `INVENTORY.md` |
| 0.3 | **Resolve the chain-state question** (§4.0.1 below) — it gates everything | `CHAIN_STATE.md` |
| 0.4 | Write `docs/LEDGER.md` — the single honest verdict file for the whole project | Ledger skeleton |

#### 4.0.1 ⚠️ THE CHAIN-STATE PROBLEM (read this first)

**Verified 2026-11-21:** the dataset `family-acc1/deltakeep-chain-v18` — which holds the
1.2B-token corpus, the canonical tokenizer, the held-out eval, and the **step-5680
checkpoint** — returns **HTTP 403 Forbidden from all four accounts**, including
`family-acc1` which owns it.

```
$ kaggle datasets files -d family-acc1/deltakeep-chain-v18
403 Client Error: Forbidden ... You don't have access to this resource.
```

Consequence: **the 3-day run's checkpoint is not reachable from Kaggle right now.**
Three possible worlds, and the plan branches on which is true:

| Case | Diagnosis | Action |
|---|---|---|
| **A** | Dataset was deleted / renamed / made non-collaboratable | Rebuild corpus + tokenizer on Kaggle CPU (~4 h, free). **Restart pretraining from scratch.** Cost: 1 extra session. |
| **B** | Dataset exists but a collaborator permission was revoked | Re-add `karthikeyanv2k` as collaborator, or re-upload from the owner's session. Cost: minutes. |
| **C** | The chain state is only in the **kernel output** of a finished session | Pull the kernel output zip; the checkpoint is in `/kaggle/working/ai/train/ckpts/`. Cost: one `kaggle kernels output`. |

**Phase 0.3 must resolve A/B/C before Phase 1 spends a single GPU-hour.**
If the answer is A, then Phase 1 starts from zero — and that is fine, because the
corpus is being rebuilt anyway (Phase 1). It only changes the *starting step* of Phase 2.

> **Decision rule:** the corpus and the checkpoint are **independent**. We rebuild the
> corpus regardless (v1 is dead). The checkpoint only matters for Phase 2's warm start.
> **If the checkpoint is unreachable, Phase 2 trains from scratch on a smaller budget —
> we do not stall.**

---

### PHASE 1 — CORPUS v3 + EVAL STACK (2 days, Kaggle CPU only — **FREE**)

> **Why CPU:** the corpus build is I/O + tokenization bound. Kaggle CPU is free and
> the local NVMe is documented as untrusted for large writes (2026-11-01 incident).

#### 1.1 Corpus v3 spec (the fix for "87% TinyStories, 96% dup, no instructions")

> **IMPLEMENTATION CHANGE (2026-11-22):** the corpus is built as **PER-SOURCE
> SHARDS**, not one blob. Each source gets its own `shard_<name>_train_u16.bin`
> + `shard_<name>_eval_u16.bin`, and the training loader samples windows across
> shards with a per-source probability. This makes the mix EXACT (you cannot
> accidentally ship 87% TinyStories when each source has a known token count),
> lets a source be re-weighted without rebuilding the others, and means one bad
> source cannot poison the others. See `docs/PHASE_REASONING.md`.

| Source | Share | Purpose |
|---|---|---|
| FineWeb-Edu (sample-10BT shard subset) | 40% | Real prose, GPT-4-quality |
| **Stack-smol / real Python** | 10% | Code skill — currently near-zero |
| Wikipedia | 10% | Factual grounding |
| **Instruction pairs** (code-heavy) | 15% | The life stage's training substrate |
| TinyStories | 10% | Keep the "small nets speak" property (it is GPT-4-distilled teacher text — that is why it works) |
| **Drill blocks** (dfvm A2 recipe) | 15% | The proven 17→25 lever |

**The shares sum to 1.0.** The corpus gate (`scripts/check_corpus.py`) enforces
this with a ±6-point tolerance per source — that gate is the v1 87% guard.

**Instruction sources** (all three, code-heavy): `no_robots` (9,499 human-written),
`OpenHermes-2.5` (1M), `CodeAlpaca-20k` (20k, code-focused).

**Hard rules (all inherited from the hard-truths file):**
1. **MinHash LSH** on 128-token shingles → dedup. **No pass weaving** (v1's 96% dup came from weaving pass1+pass2).
2. **Per-source held-out carved BEFORE shuffle.** Leak checker must pass or the build fails.
3. **Balanced arithmetic blocks**: ~40–60k blocks balanced on (digit × carry), because unbalanced blocks are a published cause of the precision wall.
4. **Digit-atom tokenizer**: no vocabulary token may contain 2+ digit characters. Verified by an assertion at build time, not by eyeball.
5. Corpus is **shuffled** (seeded) — v2-SHUFFLE showed ordered data flatters the fixed-state model by 8% vs 15%.
6. `train_u16.bin` and `eval_u16.bin` are **disjoint by construction**, with a written manifest.

#### 1.2 Eval stack (written BEFORE any training — this is the root-cause-3 cure)

| Eval | Script | Guards against |
|---|---|---|
| **Per-domain held-out loss** | `eval/v3_domains.py` | Blended NLL hiding domain truth (dfvm v12: blended 0.518 looked great; books were 3.82) |
| **Teacher-forced digit battery** | `eval/v3_digits.py` | The 0.48/digit wall. Reports exact / ±1 / non-digit, per position. |
| **Transposition rate** | `eval/v3_digits.py` | `'556'→'565'`. Must be <5%. |
| **Tool-call exam** | `eval/v3_toolcall.py` | The 42-probe, same seed, same grading as dfvm (comparable across arms) |
| **Instruction follow** | `eval/v3_instruct.py` | Does it answer, hold a topic, refuse? The life-stage metric. |
| **NIAH (paired)** | `eval/niah.py` (exists) | Memory range. `itp` must rise from 0.102 → >1.0 nats @ 4k. |
| **Parity** | `eval/o1_parity.py` (exists) | The O(1) property. Must stay green forever. |
| **Behaviour gates** | `eval/v3_behaviour.py` | The pre-bit lesson: test *behaviour*, not shape. |

**Rule:** every eval writes a JSON row to `runs/ledger.jsonl`. Every arm appends. There
is one ledger, append-only, and it is the only place a verdict is written down.

---

### PHASE 1.5 — PRETRAIN THE BASE LM (added 2026-11-22) — 2 sessions, ~28 h GPU

> **This phase was MISSING from the original plan.** The plan went straight
> from Phase 1 (corpus) to Phase 2 (SFT). That is impossible: SFT
> instruction-tunes a model, it cannot create language understanding from
> nothing. You cannot instruction-tune a model that has never learned
> language. `HARD_TRUTHS.md` STONE 2 calls SFT "the single biggest missing
> life stage" — and it is, but it sits ON TOP of a base LM. The base LM has
> to exist first.
>
> See `docs/PHASE_REASONING.md` §1.

**What it is:** the existing `train/loop.py`, pointed at the new corpus v3
shards, using the per-source loader (`train/dataset.py` v3 mode).

```
MODEL:    305M hybrid (d1024 L20 H16, 9 retention + 3 local-attn, tied head)
TOKENS:   ~1.2B (the corpus v3 build)
STEPS:    ~36,000 at eff 32,768 tok/step  = 1.18B tokens
LR:       3e-4 -> 3e-5 cosine, warmup 500 (the existing S1 fix)
          ^^ **WITHDRAWN 2026-11-30. The learning rate is NOT the fix.**
          The full 5,444-step re-run at 3e-5 DIVERGED (G0l fired at step
          1530). Lowering the LR DELAYED the onset (minimum at step 570
          instead of 130) and did not remove it. The optimizer's step size
          is ruled out by measurement, the corpus is exonerated, and the
          retention-state explosion is closed (max |S| 19.5 against a bound
          of 200). The mechanism is still OPEN.
          The geometry test was then run and it FALSIFIED the "flat
          direction" hypothesis by its own random-direction control
          (docs/PRETRAIN_DIVERGENCE.md section 3.5). The live lead is the
          momentum-vs-gradient direction gap.
          **Do not launch this phase until the mechanism is known** - see
          `docs/PRETRAIN_DIVERGENCE.md` sections 3.2-3.5 and 5.2. In
          particular, do NOT trust the two-point 3e-6 extrapolation.
AMP:      bf16 on Ampere, fp16+scaler on T4 (Turing has no bf16 tensor cores)
PRECISION: bf16 autocast, fp32 master weights (existing contract)
GRAD CKPT: on for the 305M (memory)
THERMAL:  74-83 C band, 0-3 s micro-idles (survives 3-day runs)
CHAIN:    path-pinned pulls, XAI_MIN_RESUME seatbelt, integrity probe
BAR:      generic held-out loss must be BELOW the v2 baseline (2.975 @ 11.5k
          on the leaked corpus) AND the per-domain losses must all improve
          (the mix changed, so a single blended number is not enough —
          dfvm v12 proved blended metrics hide domain truth)
```

**This is also the free test of the 4-account parallelism assumption.** If 4
accounts × 30 h really run CONCURRENTLY, the wall-clock time is ~1 session.
If Kaggle serialises the queue, it is 4× — and the plan needs re-planning.
The corpus builds are already testing that (6 kernels, 4 accounts, all
RUNNING at once).

---

### PHASE 2 — LIFE INJECTION: SFT + DPO (the unlock) — 3 sessions, ~22 h GPU

> This is the stage `HARD_TRUTHS.md` called "the single biggest missing life stage".
> Everything else in this plan is downstream of it.

#### 2.1 Why we implement SFT ourselves instead of using `trl`

`trl` is not guaranteed on Kaggle's image and its version churn has burned Kaggle
sessions before. **We write our own SFT loop** — it is ~120 lines on top of the existing
`train/loop.py`, and it gives us exactly the control we need (masking, replay, gates).

#### 2.2 SFT spec

```
LOSS:  CE over COMPLETION tokens only (prompt tokens masked to -100)
DATA:  instruction pairs, code-heavy
       prompt:   "<user request>\n"
       completion: "<assistant answer>\n"
REPLAY: 10% generic pretrain stream (anti-forgetting — proven in domain/dapt.py)
BATCH:  eff 32,768 tok/step (same as pretrain — no change to the effective-batch contract)
LR:     1e-4 (10× lower than pretrain 3e-4), cosine, warmup 100
STEPS:  ~4,000  ≈ 131M SFT tokens
MASK:   verify the mask: assert ≥60% of non-masked tokens are completion tokens
```

#### 2.3 DPO spec

```
PAIRS:  (chosen, rejected) from the SFT model's own samples, gated by tests
        where a test exists (deltakeep domain/selfloop.py) or by a
        rubric/LLM-judge where it does not
LOSS:   -log σ(β(Δlogp_chosen - Δlogp_rejected)),  β = 0.1
REPLAY: 5% generic (SFT replay is halved — DPO drifts harder)
LR:     5e-5, ~1,000 steps
BAR:    instruction-follow pass rate +10 pts over SFT-only, generic loss ≤ +0.05 nats
```

**Kill condition:** if SFT generic held-out loss rises > +0.15 nats, replay is
insufficient → raise replay to 25% and re-run. Never ship a model that traded
knowledge for behaviour.

---

### PHASE 3 — NUMBER PRECISION (2 sessions, ~14 h GPU)

> Targets the measured wall directly. Three independent changes, each isolated.

#### 3.1 Digit-atom tokenizer

**Change:** no vocabulary token contains 2+ digit characters. `'556'` → `[5,5,6]`.
**Why:** digit identity 31.1% → 53.1% measured (v17a). The place-consistency problem
disappears because there is no multi-digit token to be inconsistent.

**Implementation:** retrain the 32k ByteLevel BPE with a **digit-splitting
pre-tokenizer** that isolates runs of digits into single-character tokens before BPE
merges. Verify with an assertion:
```python
assert not any(tok_text.count(d) >= 2 for tok_text in vocab if only_digits(tok_text))
```

#### 3.2 Seat-address module

**Change:** every single-digit token gains a learned **seat vector** = its left-index
inside its contiguous number-run (0,1,2,…), added at embedding time. Visible in
training AND at emission. Learnable `seat_scale`, init 1.0.

**Why:** v17b learned `seat_scale = 0.9910` — it *kept* the seats. Seat-address
healed the **structure** class (0→1-2/42 from one variable, digit-run collapse gone,
non-digit emission 45%→10%→3.6%).

**Port:** this is a new module in `model/seat.py`, additive to `model/model.py`,
gated by a **LOAD-OFF-style parity check** (seat_scale=0 → logits bit-identical to
the pre-seat model). Same discipline as dfvm's `load_gate` kill-switch.

#### 3.3 Balanced arithmetic corpus

**Change:** ~40–60k arithmetic blocks, balanced on (operation × carry-class × digit-width).
**Why:** published threshold ≈2,500 samples/op; v1 had ~10³-ish and unbalanced.

#### 3.4 The pre-registered bar (from dfvm, unchanged — this is the point of preregistration)

```
PASS  call_exact ≥ 85%  AND  add3 ≥ 5/7  AND  transposition < 5%
WEAK  50–70%  → add place-value embeddings on top
FAIL  ≤ 40%  → the decay/copy route dominates; go deeper
```

---

### PHASE 4 — EPISODIC MEMORY: the flagship (2 sessions, ~14 h GPU)

> **The research contribution.** Working memory is O(1) and therefore *bounded*.
> Sleep consolidation makes effective memory *unbounded* while runtime state stays O(1).
> Nobody ships this as a product. It is publishable.

#### 4.1 The mechanism

```
WORKING MEMORY   deltakeep O(1) retention state (16 MB, exact, proven)
        │
        │  every N tokens (N = 8192), "sleep"
        ▼
CONSOLIDATION    distill the rolling state into discrete EVENTS
                 (who/what/when + the state delta) → append to episode log
        │
        │  on relevance, top-k readback
        ▼
EPISODIC STORE   persistent, unbounded, disk-backed (pre-bit Episode schema)
                 + AFOT consensus gate: an event needs 2 corroborating sources
                 + HAM error memory: corrections overwrite, don't accumulate
```

#### 4.2 Three fixes bundled here (all measured, all cheap)

| Fix | Change | Expected |
|---|---|---|
| **Gamma lift** | `GAMMA_HI 0.999 → 0.9999` | 10× half-life (700–1000 tok → ~7–10k tok). One line in `model/retention.py`. |
| **NIAH recall** | the above + consolidation | `itp` 0.102 → **>1.0 nats @ 4k tokens** |
| **Consolidation** | new module | effective memory unbounded, runtime state unchanged |

#### 4.3 The gate

```
G-M1  NIAH itp @ 4,096 tok   ≥ 1.0 nats     (baseline 0.102 @ 900)
G-M2  NIAH itp @ 16,384 tok  ≥ 0.5 nats     (baseline: no signal)
G-M3  runtime state stays O(1): mem slope < 50 KB/token (reuse G4)
G-M4  consolidation is lossless: re-reading a consolidated episode
      reproduces the original answer (byte-identical citation)
G-M5  corrections stick: correct a wrong fact → it stops recurring
      (AFOT HAM behaviour, measured)
```

---

### PHASE 5 — KNOWLEDGE STORE + TOOL LOOP (3 sessions, ~20 h GPU)

#### 5.1 Tool loop (dfvm's proven contract)

```
CONTRACT  model emits  CAL(expr)     →  harness computes  →  block closes
          NO A: copy step (deleted in v15 — proven byte-clean)
BAR       call_exact ≥ 85%
```

The harness intercepts live (dfvm's D1 lesson: the in-kernel exam had **no live
interception**, so a working pointer scored zero). The exam must measure the thing.

#### 5.2 Knowledge store

| Layer | Source | Behaviour |
|---|---|---|
| Episode memory | pre-bit `Episode` schema | who did what to whom, polarity, perspective |
| Statement graph | AFOT `sgmc.rs` | multi-hop over verified nodes only |
| Consensus gate | AFOT `consensus.rs` | ≥2 independent sources or drop |
| HAM corrections | AFOT `ham.rs` | a correction overwrites the wrong claim |
| **Codebase index** | new | the actual research substrate: the user's repos, indexed by symbol + path |

#### 5.3 The behaviour bench (copy AFOT's scoring function verbatim)

```
ANSWERABLE   7/7   answer precision
TRAPS        5/5   refusal (0 hallucination on out-of-corpus questions)
CITATIONS  20/20  every statement cites its source
CONSISTENCY 20/20  no contradiction with memory
```

Extend AFOT's 12 cases to 60+ with **code** cases (the real use case) and **research**
cases (paper reading, experiment design, result interpretation).

---

### PHASE 6 — RUNTIME (local, 2 weeks, no GPU)

#### 6.1 Rust engine

Port the model to **candle** (not wasmtime — that's for the *skill* sandbox):

```
PHASE 0  exporter: PyTorch → safetensors, one-time
PHASE 1  CPU engine: forward parity vs Python ≤ 1e-3
PHASE 2  CUDA engine: 200+ tok/s q4 on the 3050, ≤2 GB VRAM
PHASE 3  q4-at-load: NF4 → Q4 floor (no Q2 — kills small models)
```

**Parity gate before every phase:** logits must match the Python reference within the
documented envelope (fp16 quantisation ≤0.15, bf16 ≤0.35 — from `eval/o1_parity.py`).
Use `deltakeep/rust-engine/DESIGN.md` as the spec; it already has the phase plan.

#### 6.2 Skill sandbox

AFOT's Stage 8 was never built. Build it here, but on candle/GPU and with the
existing pytest-gated self-loop:

```
sandbox.rs   process-isolated + wall timeout + no network + temp-dir-only FS
skills.rs    skill templates (read file, run tests, format JSON, query index)
loop         generate → verify → store (only verified skills persist)
```

---

## 5. KAGGLE ACCOUNT ALLOCATION (120 h)

> **Verified 2026-11-21:** all four accounts show `0.00h used / 30.00h`, reset
> `2026-11-28T00:00Z`. The `kaggle_accounts.py` script in `df_lite/scripts/` is the
> authoritative probe (it uses `KAGGLE_API_TOKEN`, the only mechanism Kaggle CLI
> 2.2.5 honours — the old `KAGGLE_CONFIG_DIR` method silently used the default
> token and produced a **false "all four accounts are the same"** reading).

| Account | Owner | Phase | Budget | Kernel |
|---|---|---|---|---|
| `karthikeyanv2k` | main | **Phase 2A** — SFT (largest model, most hours) | 28 h | `karthikeyanv2k/dk-sft` |
| `family-acc1` | acc1 | **Phase 2B** — DPO + Phase 3A (digit-atom) | 28 h | `family-acc1/dk-dpo` |
| `family-acc3` | acc3 | **Phase 3B/3C** — seat-address + balanced corpus | 28 h | `family-acc3/dk-precision` |
| `family-acc4` | acc4 | **Phase 4** — episodic memory + NIAH | 28 h | `family-acc4/dk-memory` |

**Hard operational rules (learned the hard way):**
1. **One variable per arm.** Every phase above isolates its changes. No bundling.
2. **Control arm mandatory.** Every claimed win gets a matched-compute control in the
   same week. (dfvm A1 vs A2 — this is what demoted DFVM honestly.)
3. **Chain state pinned by path, never by basename.** `runner.py` already does this.
4. **`XAI_MIN_RESUME` seatbelt.** Resume below the floor → FATAL, never silent re-tread.
5. **Integrity probe after every copy.** A corrupt checkpoint dies in 2 min, loudly.
6. **Verify from the log, never from memory of the plan.**
7. **Per-account quotas are independent.** Do not assume one bucket.
8. **Account ownership.** These are separate people's accounts; usage for this project
   is their owners' decision, not ours to make silently. *(df_lite/KAGGLE_ACCOUNTS.md §3)*

---

## 6. GATE LADDER (pre-registered — run these BEFORE spending GPU)

| Gate | What | Bar | Cost |
|---|---|---|---|
| **G0** | 7-gate numerical validator | 7/7 PASS (`model/check_real.py`) | 5 min local |
| **G0b** | O(1) parity | all envelopes green (`eval/o1_parity.py`) | 10 min local |
| **G0c** | Corpus v3 leak check | 0 overlap, per-source held-out disjoint | 20 min CPU |
| **G0d** | Digit-atom assertion | 0 vocab tokens with 2+ digits | 1 s |
| **G0e** | Seat-address parity | seat_scale=0 → logits bit-identical | 5 min local |
| **G1** | SFT improves instruction-follow | +10 pts vs base, generic ≤ +0.15 nats | 1 session |
| **G2** | DPO improves over SFT | +5 pts, generic ≤ +0.05 nats | 1 session |
| **G3** | Number precision | call_exact ≥85%, add3 ≥5/7, transposition <5% | 1 session |
| **G4** | NIAH memory | itp ≥1.0 @ 4k, ≥0.5 @ 16k | 1 session |
| **G5** | Behaviour bench | 7/7 answerable, 5/5 traps refused, 20/20 cited | local |
| **G6** | Tool loop live | call_exact ≥85% with live interception | 1 session |
| **G7** | Rust parity | logits within envelope | local |
| **G8** | Rust throughput | 200+ tok/s q4, ≤2 GB VRAM | local |

**Rule: a failed gate is information, not a setback.** Log it in `runs/ledger.jsonl`
with the number and move on. Do not invent new gates to explain a failure
(dfvm's standing decision: *"no more gates invented"*).

---

## 7. WHAT WE WILL NOT DO (the anti-goals)

| Anti-goal | Why |
|---|---|
| ~~Train a bigger model~~ | 120 h = ~15 sessions. A 0.6B clean run is 10–20 weeks. Not affordable. |
| ~~Scratchpad / CoT math data~~ | dfvm v13: format learned, computation not. 1/42 → 1/42. |
| ~~Digit-SPLIT-with-spaces~~ | dfvm v14A: 0/42, **worse** than baseline. |
| ~~Byte-level or hybrid-core rewrites~~ | df_lite's rule: *"No scaling, no byte-level, no hybrid core, no code claims until the control passes."* |
| ~~DFVM pointer in the mainline~~ | A2 control matched it. Parked. |
| ~~Q2 quantisation~~ | `quant/ship.py`: Q2 kills small models. Q4 is the floor. |
| ~~New gates to explain failures~~ | dfvm's rule. A gate is preregistered or it isn't a gate. |
| ~~Deleting code to "clean up"~~ | pre-bit deleted two engines; the *design* survived, the *lesson* survived, the code didn't. **Archive, don't delete.** |

---

## 8. REPOSITORY LAYOUT AFTER THIS PLAN

```
deltakeep/                       ← THE BASE. Everything lives here.
├── model/
│   ├── retention.py              (unchanged - do not touch the math)
│   ├── model.py                  (+ seat-address hook)
│   ├── seat.py                   (NEW - learned seat vectors)
│   └── check_real.py             (7 gates, runs before every session)
├── train/
│   ├── loop.py                   (pretrain - unchanged)
│   ├── sft.py                    (NEW - Phase 2)
│   ├── dpo.py                    (NEW - Phase 2)
│   └── thermal.py                (unchanged)
├── data/
│   ├── build_v3.py               (NEW - Phase 1, Kaggle CPU)
│   ├── tokenizer_digit.py        (NEW - Phase 3.1)
│   └── ...
├── eval/
│   ├── o1_parity.py              (exists - keep green forever)
│   ├── niah.py                   (exists)
│   ├── v3_domains.py             (NEW)
│   ├── v3_digits.py              (NEW - teacher-forced digit battery)
│   ├── v3_toolcall.py            (NEW - 42-probe, dfvm-compatible)
│   ├── v3_instruct.py            (NEW - the life-stage metric)
│   └── v3_behaviour.py           (NEW - behaviour, not shape)
├── memory/                       (NEW - Phase 4, the flagship)
│   ├── consolidate.py            (sleep)
│   ├── episode.py                (pre-bit Episode schema, ported)
│   └── store.py                  (persistent, unbounded)
├── rust-engine/
│   └── DESIGN.md                 (exists - phases 0-3)
├── parked/                       (NEW - archived, not deleted)
│   ├── dfvm/                     (pointer head, scratchpad corpus)
│   └── prebit/                   (v1/v2 design notes)
├── docs/LEDGER.md                (THE single honest verdict file)
├── runs/ledger.jsonl             (append-only - every arm, every number)
└── MASTER_PLAN.md                (this file)
```

---

## 9. THE FIRST 48 HOURS

| # | Action | Machine | Time |
|---|---|---|---|
| 1 | Tag all 4 repos; push any stragglers | local | 10 min |
| 2 | Write `scripts/kaggle_inventory.py`; resolve the chain-state question (§4.0.1) | local | 30 min |
| 3 | Write `docs/LEDGER.md` skeleton + `runs/ledger.jsonl` | local | 15 min |
| 4 | Write `data/build_v3.py` (corpus v3) | local | 3 h |
| 5 | Write `data/tokenizer_digit.py` (digit-atom) | local | 1 h |
| 6 | Write the eval stack: `v3_domains`, `v3_digits`, `v3_toolcall`, `v3_instruct` | local | 4 h |
| 7 | Run G0/G0b locally on the current checkpoint | local 3050 | 30 min |
| 8 | **Kick off the corpus v3 build on Kaggle CPU** (4 accounts in parallel, one source each) | Kaggle | 4 h (free) |
| 9 | Write `train/sft.py` + `train/dpo.py` | local | 4 h |
| 10 | **Fire Phase 2A (SFT) on `karthikeyanv2k`** the moment the corpus lands | Kaggle | 28 h |

---

## 10. SUCCESS CRITERIA (one page)

```
THE MODEL
  ☐ holds a topic chain across 20 turns            (life)
  ☐ follows a code instruction and produces runnable code
  ☐ refuses an out-of-corpus question instead of guessing
  ☐ call_exact ≥ 85% on the 42-probe exam
  ☐ digit exactness ≥ 90%, transposition < 5%
  ☐ generic held-out loss ≤ base + 0.05 nats       (no forgetting)

THE MEMORY
  ☐ NIAH itp ≥ 1.0 nats @ 4k tokens
  ☐ runtime state stays O(1) (mem slope < 50 KB/token)
  ☐ 1M-token stream survives (already proven: 0.08 KB/tok flat)
  ☐ a consolidated episode reads back byte-identical

THE SYSTEM
  ☐ behaviour bench: 7/7 answerable, 5/5 traps refused, 20/20 cited
  ☐ Rust parity within envelope; 200+ tok/s q4 on the 3050
  ☐ a full research task end-to-end: read a paper → design an experiment
    → write the harness → run it → read the result → write the verdict
```

---

## 11. APPENDIX — THE EVIDENCE THIS PLAN IS BUILT ON

| Claim | Source | Number |
|---|---|---|
| O(1) state works, 19× longer reach | deltakeep README | 0.08 KB/tok flat @1M vs OOM @52,224 |
| O(1) parity is exact | `eval/o1_parity.py` | state diff 0, modules ~3e-6 |
| DAPT doesn't forget | `domain/dapt.py` | py 3.76→3.72, generic 1.74→1.66 |
| Self-loop machinery works | `domain/selfloop.py` | 17% pass on trained tasks |
| Compute is NOT the wall | dfvm ARM R | +3 pts from 2× compute (predicted ≤+10) |
| Digit atomization doubles digit identity | dfvm v17a | 31.1% → 53.1% |
| Seat-address heals structure | dfvm v17b | seat_scale learned 0.9910, non-digit 45%→3.6% |
| Seats ≠ correctness | dfvm v17b | 0.48⁴ ≈ 5% per number — compound wall |
| The tool contract is learnable | dfvm v15 | 33% → 43% under relay |
| Drills-as-data is the biggest lever | dfvm A2 | 17/42 → 25/42 |
| The pointer CAN learn | dfvm Part 7 | fresh routing 0.625 vs 0.00026 chance |
| Pointer ≠ mainline | dfvm A2 control | 23 vs 25 on n=42 — same league |
| Number precision is the wall | dfvm deep analysis | 2-digit 100% atomic; `'556'`/`'565'` reverse |
| Beating one number needs a surface fix | published | Claude-2.1 28.3% → 100% add, same weights |
| Consensus + refusal works | AFOT-Ai | 12/12 bench, 5/5 traps, 0 hallucination |
| Code-valid ≠ behaviour-valid | pre-bit FAILURE.md | 37/37 tests passing, engine deleted anyway |
| SFT/DPO is the missing life stage | deltakeep HARD_TRUTHS.md | STONE 2, "biggest missing life stage" |
| 4 accounts = 120 h | verified 2026-11-21 | 0.00h used each, resets 2026-11-28 |

---

*One brain. O(1) memory. Verified tools. Honest refusals. No ceremony.*
