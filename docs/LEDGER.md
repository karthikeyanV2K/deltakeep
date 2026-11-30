# LEDGER — the single honest verdict file

> **Rule:** a verdict is written here and nowhere else. `runs/ledger.jsonl` holds the
> raw numbers; this file holds the *meaning*. Every entry states the number, the
> comparison, and whether the comparison was controlled.

**Last updated:** 2026-11-30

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
| **A mechanism hypothesis needs a control cell** | the "flat direction" hypothesis for the pretrain divergence was killed by the random-direction control it never had (`docs/PRETRAIN_DIVERGENCE.md` §3.5) |
| **"The corrected probe" is not a state a project reaches once** | the corrected probe had **two more defects of its own**, found only when it was run **in full** rather than in its short mode; and a **sixth** was found by the record's own verifier (§3.5) |
| **A gate that has never been seen to fail is unchecked** | the sign test was verified by **reintroducing the bug**; the self-test reported 4 FAILED and exited non-zero |
| **Name the objective of every number** | E8's three arms were read on two different functions; the table whose job was to reconcile two measurements was mixing them (§6.1 rule 20) |
| **A field you write is not a field you filled** | the artefact carried `"checkpoints": {}` — initialised, never populated, and readable as "no checkpoints were used" (§6.1 rule 24) |
| **A record that cannot be checked with one command is not a record** | `python runs\verify_all.py` — one table, one verdict, and its own proof that it can report a failure (§6.1 rule 26) |
| **A probe's memory footprint is part of its cost — measure it before you schedule it** | one 8-sequence forward+backward costs **18.0 GB of commit charge**; chunked to one sequence it costs **3.4 GB** and is 2% *faster* (`docs/MACHINE_LIMITS.md`, `runs/_bench_nextstep_cost.py`) |
| **Two heavy jobs will kill each other, and the symptom will not name the cause** | two probes died on 2026-11-30 with `0xC0000005` in `VCRUNTIME140.dll` — the cause was in the **Windows event log**, not in any log the probes wrote |
| **A 0-byte log is a crash symptom, not "no output"** | Python block-buffers stdout when redirected; a crashed probe left an empty log. Run probes with `python -u` |
| **A probe must not be able to erase an hour of work by being interrupted** | the next-step probe now writes its artefact **after every checkpoint** |
| **An artefact must not lose information when it is re-run — merge, do not overwrite** | the cost benchmark's `--only-b1` run had replaced the B=8 measurement it was meant to complement; it now merges, and keeps a history of every commit reading |
| **A defect shared by two probes cannot be found by either probe's own arithmetic** | Defect 8 — `Optimizer.load_state_dict` ALIASES the saved state tensors and `opt.step()` mutates them **in place**, so every arm that loaded the same checkpoint's optimiser state advanced a **shared** momentum. Every check inside each probe agreed with itself; only the **cross-artefact gate** saw it (`docs/PRETRAIN_DIVERGENCE.md` §3.6) |
| **A control that fires is worth more than a run that passes** | the next-step probe's V6 gate failed at all three checkpoints and cost an hour of CPU — and it was **free**, because the gate was registered in advance. Had the two probes agreed, the same defect would have shipped into a published number |

---

## PART B — THE MISSING STAGE

### B1. **No model has ever had a life stage** — **OPEN (the big one)**

No SFT. No DPO. No rejection sampling. No instruction-tuned checkpoint exists in
any of the four repos.

> `HARD_TRUTHS.md` STONE 2: *"base model has no assistant behavior ('coma' feeling)
> BREAK: SFT on instruction mix + DPO / rejection-sampling. VERDICT: breakable;
> **this is the single biggest missing life stage.**"*

**Status:** identified, never executed. **Phase 2 of MASTER_PLAN.md.**

### B2. Corpus v3 does not exist — **DONE (2026-11-29)**

Corpus v1 = 87% TinyStories, 96% duplicate 64-grams, **eval tail verbatim-duplicated
in train**, no instructions, no real-world prose, almost no code.

**Corpus v3 was built and PUBLISHED on 2026-11-29.** Six separate **public**
Kaggle datasets, `karthikeyanv2k/corpus-v3-{fineweb,wikipedia,stories,python,
drills,instructions}-data`, carrying **806,930,854** tokens in total:

| source | tokens |
|---|---|
| fineweb | 480,000,953 |
| wikipedia | 120,000,593 |
| stories | 120,000,085 |
| python | 50,000,997 |
| drills | 25,649,490 |
| instructions | 11,278,736 |

All six ship the **same** tokenizer (sha256 `73472b5c…`), all 40 leak-probe
windows are clean, and every dataset is **digit-atom** and **claim-matched**.
The 12 published shards are re-verified byte-for-byte against
`runs/corpus_real/manifest.json`.

> **A local rebuild is not the published artefact.** The local `data/v3` was
> rebuilt with a *different* tokenizer after publication and is **void for
> any diagnostic**. The only valid probe input is the published corpus. This
> was one of the five measurement defects in `docs/PRETRAIN_DIVERGENCE.md`
> §3.5, and it cost a whole round of wrong conclusions.

**Status:** **DONE.** Phase 1 of `MASTER_PLAN.md`. The consequence — Phase 1.5
diverged — is recorded in **Part F** below.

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
| 2026-11-29 | "the learning rate is the cause, and 3e-5 is the fix" — an 800-step probe appeared to settle it | **REFUTED.** The probe was ~1.9× too short to reach the failure it was meant to exclude; the full 5,444-step re-run at 3e-5 **diverged anyway** (G0l fired at step 1530). Lowering the LR **delays** the onset (minimum at step 130–140 at 3e-4, at step 570 at 3e-5) and does not remove it | `docs/PRETRAIN_DIVERGENCE.md` §3.1–§3.2; `runs/_diag_dk_onset.py` |
| 2026-11-30 | "the divergence is a flat direction — the model slides along a nearly-flat valley that curves upward, so the fix must be architectural" | **REFUTED by the control cell the preregistration required.** The drift direction raises the loss **several times more** than **random directions of the same length**, and the surface along it is **curved**. The measurement stands; the word "flat" and the inference that the fix must be architectural do not | `docs/PRETRAIN_DIVERGENCE.md` §3.5, §5.1, §5.2; `runs/dk_drift2.json` |
| 2026-11-30 | "the divergence is caused by the learning rate, the architecture, or both" (marked ANSWERED on 2026-11-29) | **REOPENED.** The mechanism is **OPEN**. Ruled out **by measurement**: the corpus (independently verified), NaN/OOM/hardware, the seed (3 seeds, same shape), the optimiser's step size, any single destructive step, the unbounded retention state, the flat-direction hypothesis, and the noise-dominated-gradient hypothesis | `docs/PRETRAIN_DIVERGENCE.md` §3.4, §3.5, Part F below |

---

## PART E — CURRENT STATUS

```
Repos                all pushed to GitHub; df_lite master clean and verified
                     (14/14 checks, scripts\verify_all.py --deep --online)
Kaggle quota        ONE account (the owner's own) carries the whole pipeline;
                      the family accounts' tokens are NOT needed for it.
                      CORRECTION 2026-11-30: those tokens were believed to be
                      REVOKED and are NOT - they are still live. The revoke
                      request was never sent (the CLI could not authenticate)
                      and the check that confirmed it used the same broken
                      authentication. Each owner must delete their token at
                      https://www.kaggle.com/settings/account. See
                      SECURITY.md §4b/§4c/§5 and df_lite/PAPER.md §7.1g.
Corpus              Phase 1 DONE - 6 public datasets, 806,930,854 tokens
Phase 1.5           the 94.9M pretrain DIVERGED at LR 3e-4 and at LR 3e-5.
                     The mechanism is OPEN. NO further pretraining arm may be
                     launched until it is known.
Diagnostics         all zero-GPU, read-only, and now checked by ONE command:
                     python runs\verify_all.py
Machine             MEASURED, not guessed: commit limit 41.16 GB, RAM
                     15.71 GB. One heavy probe at a time - two ran at once on
                     2026-11-30 and both died. Full detail:
                     docs/MACHINE_LIMITS.md
Next                isolate the mechanism (Part F), THEN re-run Phase 1.5
                     (the data policy is now EXONERATED - see F5; the next
                     question is whether the retention write/decay gate
                     imbalance or the MLP's parameter drift is the carrier,
                     and whether the momentum gap is the coupling)
```

*Numbers, not vibes. One ledger.*

---

## PART F — THE PRETRAIN DIVERGENCE (2026-11-30) — **OPEN**

**The full write-up, with every measurement, every falsified hypothesis and
every measurement defect in place: `docs/PRETRAIN_DIVERGENCE.md`.**
**The one-command check of this whole record: `python runs\verify_all.py`.**

### F1. The observed fact — **PROVEN**

| Claim | Number | Where |
|---|---|---|
| The trajectory's loss **rises** while every individual step still lowers it | held-out fineweb-EVAL 7.5253 → 7.8721 → 8.2287 across checkpoints 1000/1250/1500 | `runs/dk_census.json`, `runs/dk_drift2.json` |
| The optimiser's own update points **along** the drift; the current gradient is **orthogonal** to it | cos(update, chord) **+0.55 → +0.78**; cos(grad, chord) **+0.0025 → +0.0029** | `runs/dk_drift2.json` (E7) |
| The fresh gradient points **downhill**, the momentum points **uphill**, and the observed drift is their near-cancellation | E8a −0.039/−0.053/−0.063; E8b **+0.014/+0.022/+0.018**; E8c −0.050/−0.067/−0.071 (all on **fineweb-EVAL**) | `runs/dk_drift2.json` (E8) |

### F2. What is ruled out — **REFUTED** (each by a measurement, not an argument)

| Hypothesis | Verdict | The number that killed it |
|---|---|---|
| The corpus is wrong | **REFUTED** | 12 published shards re-fetched and re-hashed; 0 mismatches; 40 leak probes clean; digit-atom and claim-matched |
| NaN / OOM / hardware | **REFUTED** | the loss stayed finite (6.8958) throughout |
| The seed | **REFUTED** | 3 seeds, same shape of divergence |
| The optimiser's step size | **REFUTED** | the Adam moment ratio is bounded and **shrinking** (mean 0.182 → 0.167); **0.000%** of coordinates above 10 |
| A single destructive step | **REFUTED** | one real AdamW step lowers the held-out loss by ~0.05 nats; the `lr = 0` control moves exactly **+0.0000** |
| The retention state explodes | **REFUTED** | max ‖S‖ **19.5** against the bound of 200; the growth is caused by *training*, not by the architecture at init |
| **A flat direction** | **REFUTED** | the drift direction raises the loss **several times more** than **random directions of the same length**; the surface along it is **curved** |
| The gradient is noise-dominated | **REFUTED** | mean pairwise cosine **+0.53 → +0.60**, signal fraction **0.76 → 0.80** |
| The probe's batches were **replayed** (already trained on) | **REFUTED** | every gradient batch the probe family used was **fresh**; the trainer's exact data window was reconstructed from the published shards |
| **The data policy itself** (the batches the trainer consumed) | **REFUTED** | the trainer's **exact** next step, replayed with the checkpoint's own optimiser state, is **downhill at every checkpoint** (−0.0394 / −0.0477 / −0.0688) — the same as a fixed comparison batch. See **F5** |

### F3. What is still open — **OPEN**

**Ten** hypotheses are now ruled out **by measurement** (F2, plus the data
policy in F5). What is left:

1. the **retention write/decay gate imbalance** — the decay gate closes
   while the write gate opens, so the state accumulates mass the read no
   longer uses. This is now the leading candidate, because **F6** shows
   the `retention` group is what carries the optimiser's uphill momentum
   at every checkpoint (43.1% / 48.4% / 60.6% of the total, and growing);
2. the **MLP's parameter drift** creating a curved valley (the MLP is the
   single largest carrier of the parameters' *movement* — 96.5% — but it
   carries only 15.9–26.4% of the momentum's *uphill* effect, so it is no
   longer the leading candidate);
3. whether the momentum-versus-gradient direction gap — now established
   as the **coupling** that turns a locally-good step into a globally-rising
   trajectory — is itself caused by (1) or by (2).

**The honest one-liner:** the data is innocent, the optimiser's momentum is
the carrier, and the **retention** group leads it — but *why* that
momentum points uphill is still open.

### F4. The method lesson — **PROVEN, and it is the transferable part**

Six defects had to be found and fixed before the control cell could be
believed — a tied parameter that voided a whole group, a double-counted
tensor that put the control itself in the wrong space, a consistency check
that compared two different objectives, a **sign-flipped central difference**,
a reconciliation table that **mixed its own objectives**, and an artefact
that carried a field it never filled. Every one was found by a **check**,
none raised an exception, and the last was found by the record's own
verifier. **"The corrected probe" is not a state a project reaches once.**
Full statement: `docs/PRETRAIN_DIVERGENCE.md` §3.5 and §6.1 rules 14–26.

### F5. The trainer's exact next step — **REGISTERED, first run FAILED its own gate**

The contradiction in F1 — *the trajectory rises, yet every step lowers the
loss* — is resolved by **reconstruction**, not by argument. The trainer's
data policy is seeded and deterministic, so the trainer's **exact** next
batch can be replayed, the real step recomputed with the checkpoint's own
optimiser state, and the held-out loss measured before and after.
**0 GPU-hours.**

The interpretation was **registered before the arms ran**
(`docs/PRETRAIN_DIVERGENCE.md` §3.6), and it is **code**, not prose:

| case | condition | verdict it forces |
|---|---|---|
| **A** | the trainer's own step is **downhill** at every checkpoint, like the census's batch | the **data policy is exonerated**; the rise is the **accumulation** — the momentum and the curvature |
| **B** | the trainer's own step is **uphill** while the census's batch is downhill | the trainer's **own data batches are harmful**; the data policy is implicated |
| **C** | the step moves the held-out loss by less than 0.01 nats | the step is **neutral**; the damage is not its immediate effect |
| **D** | anything else | **MIXED — no mechanism is claimed** |

Three gates protect the arm: **V1a** (two independent reconstructions of
the data windows must agree exactly), **V1b** (the replay must reproduce
the checkpoint's own embedded loss), and **V6** (the comparison arm must
reproduce the *other* probe's census arm — if it cannot, nothing the probe
says may be believed). Plus the `lr = 0` control, which must move
**exactly** nothing.

**THE FIRST RUN FAILED V6 at all three checkpoints** — and that failure is
the most instructive result in the project. It was **Defect 8**: PyTorch's
`Optimizer.load_state_dict` keeps the saved state **tensors** by reference
when no dtype/device conversion is needed, and `opt.step()` updates
`exp_avg`/`exp_avg_sq` **in place**. So every arm that loaded the same
checkpoint's optimiser state advanced a **shared** momentum, and the
momentum-zeroed arm **zeroed the shared `exp_avg`**, destroying the
checkpoint's momentum for the arm after it. The census arm therefore ran on
a doubly-mutated momentum and produced about **twice** the step it was
supposed to reproduce.

The same defect was in the **other** probe (its E8c inherited E8a's
advanced `exp_avg_sq`; E8a itself was clean, which is why it reproduced the
census to four decimals). A second defect in the same probe (**Defect 9**):
the census's gradient was computed on the model the previous arm had left
behind.

**The fix** is `copy.deepcopy` the saved state before every load, in both
probes. **The cheap test that proved it** — one arm, one checkpoint, about
a minute (`runs/_diag_dk_v5_repro_check.py`): the corrected V5's delta is
**−0.038770** against the reference's **−0.038770**, a difference of
**0.000000**, and the checkpoint's saved state is **unchanged**.

The failed artefact is **preserved as evidence**, not deleted:
`runs/dk_nextstep_v1_defect8.json` and `runs/_nextstep_v1_defect8.log`.

> **A defect shared by two probes cannot be found by either probe's own
> arithmetic.** Every check inside the next-step probe agreed with itself.
> Only the check that compared it with an **independent** measurement could
> see that both were wrong in the same way — and a control that fires is
> worth more than a run that passes.

**Result: CASE A — the data policy is EXONERATED.**

The corrected run (artefact `runs/dk_nextstep.json`, produced by the probe
whose sha256 the artefact records) passed every gate:

| gate | what it required | result |
|---|---|---|
| **V1a** | two independent reconstructions of the trainer's per-source windows agree **exactly** | **PASS** — all six start offsets |
| **V1b** | the replay reproduces the checkpoint's **own embedded loss** | **PASS** — gap −0.0294, z = −0.20 |
| **V3** | the `lr = 0` control moves **exactly** nothing | **PASS** — +0.00000000 at every checkpoint, on both objectives |
| **V6** | the census arm **reproduces the other probe's E8a** | **PASS** — \|diff\| **0.000000** at all three checkpoints |

And the arms:

| checkpoint | V2 the trainer's own step | V4 momentum wiped | V5 the census's batch |
|---|---|---|---|
| step 1000 | −0.0394 | −0.0514 | −0.0388 |
| step 1250 | −0.0477 | −0.0621 | −0.0527 |
| step 1500 | −0.0688 | −0.0790 | −0.0632 |

*(the change in the held-out fineweb loss caused by one optimiser step;
negative means the step LOWERS the loss.)*

**The trainer's own next step is downhill at every checkpoint, exactly like
the census's fixed batch.** So the batches the trainer actually consumed
behave like any other fresh batch: **the data policy is exonerated**, and
the rise cannot be explained by the data. It must come from the
**accumulation** over many steps — the momentum and the curvature that §3.5
measured directly.

**The strongest supporting evidence is V4:** wiping the stored momentum
makes the step **more downhill** at **3 of 3** checkpoints (−0.0514 vs
−0.0394, −0.0621 vs −0.0477, −0.0790 vs −0.0688). That is the
momentum-versus-gradient direction gap of §3.5, seen as a *consequence*:
the momentum is carrying the trajectory in a direction the current gradient
does not endorse, and it is precisely that carry-over that makes the
trajectory's loss rise while every individual step still lowers it.

### What this does NOT say

It does **not** say the rise is "a sum of downhill steps" — a local
improvement on a **curved** path does not sum. It does **not** name the
mechanism: the probe distinguishes between the four *outcomes*, and it
selected A. The remaining candidates are the **MLP's parameter drift**
creating a curved valley and the **retention write/decay gate imbalance**
(§3.4) — with the momentum gap now established as the *coupling* that
turns a locally-good step into a globally-rising trajectory.

**Verdict, computed from the artefact by `runs/_render_drift2_table.py`
against rules registered before the arms ran — not a judgement typed into
the text.**

### F6. Which group's momentum carries the trajectory? — **PROVEN (the decomposition), the mechanism still OPEN**

The question was preregistered in `docs/PRETRAIN_DIVERGENCE.md` §3.7 and
the four gates were registered **before the arms ran**. 0 GPU-hours.

| gate | what it required | result |
|---|---|---|
| **G1** | the total momentum effect reproduces the other probe's E8b | **PASS** — \|diff\| ≤ 9e-6 at all three checkpoints |
| **G2** | the real step reproduces the other probe's E8a (the cross-artefact gate) | **PASS** — \|diff\| **0.000000** at all three checkpoints |
| **G3** | the group rises sum to the total | **PASS** — gap 0.0032 / 0.0019 / 0.0015 |
| **G4** | the weight-decay-only baseline is still | **PASS** — moves < 1e-5 |

The group decomposition of the momentum's **uphill** effect, as a share of
the total:

| checkpoint | `retention` | `mlp` | `attn` | `embed` (tied) | `norms` |
|---|---|---|---|---|---|
| step 1000 | **43.1%** | 20.8% | 5.6% | 7.6% | 0.1% |
| step 1250 | **48.4%** | 26.4% | 10.6% | 5.5% | 0.2% |
| step 1500 | **60.6%** | 15.9% | 8.5% | 6.4% | 0.2% |

And the same decomposition as the **raw rise** in the held-out fineweb loss
(the change caused by that group's stored momentum alone, at the real step
scale; positive means the momentum points **uphill**):

| checkpoint | group | parameters | the group's momentum rise | share of the total |
|---|---|---|---|---|
| step 1000 | `embed(tied head)` | 1 | +0.001073 | 7.6% |
| step 1000 | `retention` **←leader** | 63 | +0.006106 | 43.1% |
| step 1000 | `attn` | 20 | +0.000793 | 5.6% |
| step 1000 | `mlp` | 24 | +0.002946 | 20.8% |
| step 1000 | `norms` | 13 | +0.000021 | 0.1% |
| step 1000 | **the TOTAL** | — | **+0.014155** | 100.0% |
| step 1250 | `embed(tied head)` | 1 | +0.001191 | 5.5% |
| step 1250 | `retention` **←leader** | 63 | +0.010513 | 48.4% |
| step 1250 | `attn` | 20 | +0.002311 | 10.6% |
| step 1250 | `mlp` | 24 | +0.005747 | 26.4% |
| step 1250 | `norms` | 13 | +0.000037 | 0.2% |
| step 1250 | **the TOTAL** | — | **+0.021737** | 100.0% |
| step 1500 | `embed(tied head)` | 1 | +0.001146 | 6.4% |
| step 1500 | `retention` **←leader** | 63 | +0.010900 | 60.6% |
| step 1500 | `attn` | 20 | +0.001522 | 8.5% |
| step 1500 | `mlp` | 24 | +0.002861 | 15.9% |
| step 1500 | `norms` | 13 | +0.000040 | 0.2% |
| step 1500 | **the TOTAL** | — | **+0.017999** | 100.0% |

**The classification is `DIFFUSE`** — no single group reaches the
registered 60% share at *every* checkpoint — with **`retention` leading at
every checkpoint**, and its absolute contribution **growing**
(+0.006106 → +0.010513 → +0.010900).

> **AMENDMENT C1 (DISCLOSED).** The registered condition did not say **at
> which checkpoints** the 60% threshold must be met. The arms had already
> run when that was noticed. The **stricter** reading (the threshold must
> be met at every checkpoint, consistent with Case A's wording and the V6
> gate) is the one used. **The ambiguity does not change the practical
> conclusion:** under either reading the **leading group is the same one**,
> because it leads at every checkpoint.

**The two decompositions disagree, and that is a finding.** §3.5's chord
decomposition says the parameters' *movement* is dominated by `mlp`
(96.5%); this probe says the optimiser's *uphill component* is led by
`retention`. They are **not the same measurement** — different
displacement (the full 250-step chord vs one step's momentum), different
base point (step 1250 vs all three), different objective (mix-weighted vs
fineweb-EVAL), and different semantics (a counterfactual that does **not**
sum to 100% vs a partition of disjoint coordinate sets). They are
therefore **complementary, not contradictory**: a group can carry most of
the beneficial, gradient-driven movement while a different group's
*momentum* carries the part that points uphill. The full comparison is
rendered in `docs/PRETRAIN_DIVERGENCE.md` §3.7.

**What this does NOT establish.** It does not show that the retention
group's momentum is uphill *because* of the retention write/decay gate
imbalance (§3.4), nor that the MLP is innocent. It says the **carrier of
the uphill momentum is the retention group** and the mechanism is narrowed
— not that the mechanism is known.
