# LEDGER — the single honest verdict file

> **Rule:** a verdict is written here and nowhere else. `runs/ledger.jsonl` holds the
> raw numbers; this file holds the *meaning*. Every entry states the number, the
> comparison, and whether the comparison was controlled.

**Last updated:** 2026-11-21

---

## HOW TO READ THIS FILE

Each verdict has one of four states:

| State | Meaning |
|---|---|
| **PROVEN** | Measured, with a matched control. Would survive a skeptical reviewer. |
| **SUPPORTED** | Measured, no control. Direction is trustworthy, magnitude is not. |
| **REFUTED** | Measured and falsified. The explanation is withdrawn. |
| **OPEN** | Not yet tested. No claim is made. |

A verdict may not be upgraded without a controlled comparison.
A verdict may not be silently dropped — it gets marked REFUTED with the number.

---

## PART A — WHAT WE ALREADY KNOW (inherited, not re-tested)

### A1. Architecture & numerics — **PROVEN**

| Claim | Number | Where |
|---|---|---|
| O(1) retention state is exact, not approximate | chunked-prefill == full-forward, state diff 0.0, modules ~3e-6 | `eval/o1_parity.py` |
| The memory is bounded and flat | 0.08 KB/token at 1M tokens; equal-size SDPA transformer OOMs at 52,224 (19× less reach) | `README.md` fair-fight |
| The retention math is numerically sound | fp32 state, fp16 intra-chunk, fp64 log-cumsum, mask-before-exp (avoids `inf*0=NaN`) | `model/retention.py` |
| Decode latency is at parity | 62.4 vs 64.3 tok/s (hybrid vs transformer) | fair-fight |
| DAPT does not cause catastrophic forgetting | py 3.76→3.72, generic 1.74→1.66 (LoRA r16 + 5% replay) | `domain/dapt.py` |
| Self-loop machinery functions | 17% pass on trained tasks, pytest-gated | `domain/selfloop.py` |

### A2. Number precision — **PROVEN (this is the wall)**

| Claim | Number | Where |
|---|---|---|
| Compute is NOT the bottleneck | ARM R: +2× compute → +3 pts (predicted ≤+10) | `dfvm/RESULTS.md` ARM R |
| Digit atomization doubles digit identity | 31.1% → 53.1% | `dfvm` v17a |
| Seat-address heals the structure class | `seat_scale` learned 0.9910; non-digit emission 45%→10%→3.6% | `dfvm` v17b |
| Seats give confidence, not correctness | digit-exact 0.48 × 4 chained decisions × open-loop collapse ≈ 5% per number | `dfvm` deep-analysis |
| The tokenizer is the mechanism | 2-digit numbers are 100% atomic BPE ids; 3-digit ~16% atomic and splits are **not place-consistent** — `'556'` and `'565'` tokenize to the same two tokens **in reverse order** | `dfvm` deep-analysis §1, §6 |
| Digit-split-with-spaces makes it worse | v14A: 0/42, below baseline | `dfvm` v14A |
| Scratchpad/CoT math data does not fix it | v13: 1/42 → 1/42 (format learned, computation not) | `dfvm` v13 |

### A3. Tools & drills — **PROVEN**

| Claim | Number | Where |
|---|---|---|
| The tool contract is learnable at 120M | `CAL(expr)` call_exact 33% → 43% under relay | `dfvm` v15 → ARM R |
| The "no-copy" rule is correct | removing the `A:` copy step gave a byte-clean, stable contract | `dfvm` v15 |
| **Drills-as-data is the single biggest lever** | 17/42 → **25/42** call_exact from drills as plain LM text (~15% of batches), no new machinery | `dfvm` A2 |
| The DFVM pointer is not dead | fresh class-anchor routing **0.625** top-1 at real dims (chance 0.00026 = 2,400× chance) | `dfvm` Part 7 correction |
| The DFVM pointer is not in the mainline | A1 23/42 vs A2 control 25/42 — same league on n=42 → the +6 was drill-data, not pointing | `dfvm` A2 verdict |

### A4. Memory architecture — **PROVEN (AFOT-Ai)**

| Claim | Number | Where |
|---|---|---|
| Consensus-gated recall + refusal works | 12/12 bench; 7/7 answerable; 5/5 traps refused; 20/20 cited; 20/20 consistent; **0 hallucinations** | `AFOT-Ai` `run-bench.stdout` |
| Refusal is structural, not a prompt | unverified statements are **dropped, not softened** | `src/generator.rs` |
| Corrections stick | HAM error memory: a corrected fact stops recurring | `src/ham.rs` |

### A5. Process lessons — **PROVEN**

| Claim | Evidence |
|---|---|
| Code-valid ≠ behaviour-valid | pre-bit: 37/37 unit tests passing, engine **deleted anyway** — the suite validated shape, not behaviour |
| Sparse logging creates false negatives | dfvm Part 7: `addr_top1 = 0.000` across 22 events, but 21 were off-domain; teacher-forced audit showed 0.625 |
| An exam must measure the thing it claims | dfvm's in-kernel probe had **no live LOAD interception**, so a working pointer scored zero |
| Blended metrics hide domain truth | dfvm v12: blended loss 0.518 looked great; books were 3.82 |
| A matched control is not optional | dfvm A1 vs A2 — the only reason DFVM was honestly demoted instead of oversold |
| Never invent gates to explain a failure | dfvm standing decision, carried forward here |

---

## PART B — THE MISSING STAGE

### B1. **No model has ever had a life stage** — **OPEN (the big one)**

No SFT. No DPO. No rejection sampling. No instruction-tuned checkpoint exists in
any of the four repos.

> `HARD_TRUTHS.md` STONE 2: *"base model has no assistant behavior ('coma' feeling)
> BREAK: SFT on instruction mix + DPO / rejection-sampling. VERDICT: breakable;
> **this is the single biggest missing life stage.**"*

**Status:** identified, never executed. **Phase 2 of MASTER_PLAN.md.**

### B2. Corpus v3 does not exist — **OPEN**

Corpus v1 = 87% TinyStories, 96% duplicate 64-grams, **eval tail verbatim-duplicated
in train**, no instructions, no real-world prose, almost no code.

**Status:** **Phase 1 of MASTER_PLAN.md.**

### B3. Episodic consolidation does not exist — **OPEN**

O(1) working memory is proven but **bounded** (NIAH `itp` 0.102 nats @ 900 tok;
retention half-life ~700–1000 tok at γ ≤ 0.999).

**Status:** **Phase 4 of MASTER_PLAN.md.** This is the flagship research contribution.

### B4. Seat-address is not ported — **OPEN**

Proven in dfvm (v17b), never moved into deltakeep.

**Status:** **Phase 3.2 of MASTER_PLAN.md.**

### B5. Digit-atom tokenizer is not built — **OPEN**

Proven in dfvm (v17a), never moved into deltakeep.

**Status:** **Phase 3.1 of MASTER_PLAN.md.**

### B6. Rust runtime is a design doc — **OPEN**

`rust-engine/DESIGN.md` (38 KB) exists. No exporter, no engine, no parity harness.
AFOT-Ai's Stage 8 (skills) was never written either.

**Status:** **Phase 6 of MASTER_PLAN.md.**

---

## PART C — OPEN QUESTIONS THE LEDGER WILL ANSWER

| # | Question | Gate | Answer |
|---|---|---|---|
| Q1 | Does SFT give the model assistant behaviour without costing generic knowledge? | G1 | |
| Q2 | Does DPO improve on SFT? | G2 | |
| Q3 | Does digit-atom + seat-address break the 0.48/digit wall? | G3 | |
| Q4 | Can retention hold a fact past 4k tokens with a γ lift? | G4 | |
| Q5 | Does consolidation make effective memory unbounded while runtime stays O(1)? | G-M1..M5 | |
| Q6 | Does the AFOT consensus gate survive the port to deltakeep? | G5 | |
| Q7 | Does the tool contract reach ≥85% with live interception? | G6 | |
| Q8 | Can the Rust engine hit parity and 200+ tok/s? | G7, G8 | |

---

## PART D — CORRECTIONS LOG

Append-only. Never delete an entry. A correction supersedes; it does not erase.

| Date | Claim retracted | Corrected to | Evidence |
|---|---|---|---|
| 2026-11-18 | "all four Kaggle tokens are the same account, one 30 h bucket" | 4 distinct accounts, 117.21 h visible, per-account quotas | `df_lite/KAGGLE_ACCOUNTS.md` — the old probe used `KAGGLE_CONFIG_DIR`, which CLI 2.2.5 ignores; it silently used the default token |
| 2026-11-21 | "the 3-day deltakeep run left a step-5680 checkpoint in the chain dataset" | chain dataset `family-acc1/deltakeep-chain-v18` returns **403 from all 4 accounts** — checkpoint not currently reachable | `scripts/kaggle_inventory.py --datasets deltakeep-chain-v18` |
| 2026-11-21 | "the DFVM pointer never learned" | the pointer learned **partially** — fresh routing 0.625 top-1; the in-run metric was off-domain for 21 of 22 events | `dfvm/RESULTS.md` Part 7 CORRECTION |

---

## PART E — CURRENT STATUS

```
Repos                all 4 pushed to GitHub, 0 unpushed commits, 0 real content diffs
Kaggle quota        4 accounts x 30h = 120h fresh (verified 2026-11-21)
Local               RTX 3050 6GB, Python 3.13, PyTorch, Rust nightly 1.99
Chain state         UNRESOLVED (see MASTER_PLAN.md 4.0.1) - does not block Phase 1
Next                Phase 0.3 resolve chain state -> Phase 1 corpus v3 (free, CPU)
```

*Numbers, not vibes. One ledger.*
