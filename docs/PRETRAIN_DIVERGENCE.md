# PRETRAIN DIVERGENCE — three arms, twelve GPU-hours, and what the 36-minute probe bought

**Date:** 2026-11-29 · **corrected 2026-11-30**
**Status:** diagnosed, guarded, **the mechanism is STILL OPEN**. The original
conclusion — "a learning-rate sensitivity, settled by the 800-step probe" —
was **falsified by the 5,444-step re-run at the same learning rate**. See the
correction below and §3.2.
**Artifacts:** the three arms' session logs (`kaggle/_log_pretrain-*.json`),
the LR probe's log (`kaggle/_log_lrprobe.json`), the failed 3e-5 re-run
(`runs/s13_kernel_log.txt`, `runs/s13_kernel_log.json`), the five-trace onset
comparison (`runs/_diag_dk_onset.py`), the diagnosis scripts
(`runs/_diag_dk_pretrain.py`, `runs/_diag_dk_divergence.py`), the validator
(`runs/_validate_pretrain_kernel_fixes.py`, 34/34 PASS), and the archived
loss series in df_lite
(`data/fixtures/diverged_deltakeep_pretrain.json`).

> #### ⚠ CORRECTION (2026-11-30) — THE PROBE DID **NOT** SETTLE THE QUESTION
>
> **This document's original conclusion was WRONG.** It said the divergence was
> *"a learning-rate sensitivity of this architecture"* and that at LR 3e-5 the
> run *"trains cleanly to 5.88 nats and holds"*.
>
> **The 5,444-step re-run at LR 3e-5 DIVERGED.** G0l fired at step 1530: the
> loss bottomed at **5.8233 @ step 570** and then climbed to **6.8958** —
> **+1.07 nats above its own minimum** — and the run aborted with **no
> checkpoint published**. The watcher correctly refused to advance, so no
> quota was spent on the other two arms.
>
> **The 800-step probe was ~1.9× too short to see the failure it was meant to
> exclude.** Its own final data already showed the loss sitting **+0.289 nats
> above its own minimum**, oscillating in a band, and never returning to it.
> That band is, in the longer run, the **precursor to the climb** — not a
> stable resting state.
>
> **Lowering the learning rate MOVED the onset; it did not remove it.** The
> minimum moved from step 130-140 at 3e-4 to step 570 at 3e-5, and the run
> still left it.
>
> Three claims in the text below are therefore **withdrawn in place**, with
> markers. Everything else — the two defects, the G0k/G0l gates, the
> divergence-guard calibration, the shape of the divergence — **stands**. The
> measurement that withdrew them is in **§3.2**.
>
> A **third defect** was found while investigating this, and it is recorded in
> **§3.3**: the local copy of the corpus had drifted from the published one
> (a different tokenizer), which invalidated a whole mechanism diagnostic.
> That defect did **not** cause the divergence. It caused a *false diagnosis*,
> which is worse, because it was heading somewhere expensive.

**One-line answer (as it stands now):** the architecture is **not** fundamentally
untrainable — it reaches 5.82 nats and then **walks away from its own
minimum**, at LR 3e-4 (step ~130) and at LR 3e-5 (step ~570). **Lowering the
learning rate delays the onset; it does not prevent it.** The default learning
rate is therefore **not** a fix and must not be recorded as one. **The
mechanism is still open.**

---

## 1. What happened

The pipeline was parked at `pretrain_running`, waiting for a checkpoint
dataset that never appeared:

```
state: pretrain_running
```

All three pretrain kernels reported `COMPLETE`. The runner's rule is: the
SFT arm cannot start until `karthikeyanv2k/dk-pretrain-s13-ckpt` exists. It
does not exist. It never existed. The runner would have polled forever.

**Two independent defects, one behind the other.**

---

## 2. Defect A — the checkpoint upload never ran (the blocker)

All three arms staged their checkpoint and then failed to upload it:

```
22:05:30   staged latest.pt 1139.2 MB
22:05:32 DATASET_CREATE (checkpoint) rc 1
```

The reason is in the log, one line further down:

```
Warning: Looks like you're using an outdated `kaggle` version (installed: 2.0.2) ...
/usr/bin/python3: No module named kaggle.__main__; 'kaggle' is a package and cannot be directly executed
```

The pretrain kernel called the CLI as `[sys.executable, "-m", "kaggle", ...]`.
On the Kaggle image, `sys.executable` is `/usr/bin/python3` with **kaggle
2.0.2** installed, and that package has **no `__main__` module**. So the
invocation is broken *on Kaggle* — while working perfectly on the laptop,
where kaggle 2.2.5 does have one. The same code, two environments, one
working and one not, and nothing said so until four GPU-hours later.

The **corpus** kernels do it correctly: they pip-upgrade kaggle and then call
the `kaggle` **console script** by name (`scripts/build_v3_kaggle.py` lines
376-446). That is why all six corpus datasets exist and no checkpoint dataset
does.

### The fix

`scripts/build_train_kernels.py` now resolves the invocation **at run time**
and verifies it, instead of assuming one form is portable:

```python
_KAG_CANDIDATES = []
_w = shutil.which("kaggle")
if _w:
    _KAG_CANDIDATES.append([_w])              # the console script - works on Kaggle
_KAG_CANDIDATES.append([sys.executable, "-m", "kaggle"])   # works on the laptop
for _cand in _KAG_CANDIDATES:
    _r = subprocess.run([*_cand, "--version"], ...)
    if _r.returncode == 0:
        KAG_CLI = _cand
        break
if KAG_CLI is None:
    raise SystemExit("G0k FAILED: no usable Kaggle CLI invocation. ...")
```

**And it is a fail-fast gate (G0k), not a late repair.** The resolution runs
before the first training step, so a broken CLI now costs **twenty seconds**
instead of four GPU-hours.

### Proof

`runs/_validate_pretrain_kernel_fixes.py` — **34/34 PASS**:

- no `subprocess.run([sys.executable, "-m", "kaggle", ...])` call site remains
  in any of the three generated kernels;
- the resolution picks an invocation that really returns rc=0 (`--version` →
  `Kaggle CLI 2.2.5`);
- **negative control:** a candidate that always exits non-zero is *not*
  chosen, and if *every* candidate is broken the resolution reports `NONE`
  so G0k can fail fast;
- every generated kernel still parses (`ast.parse`).

---

## 3. Defect B — the training diverged (the reason the checkpoints were worthless)

Uploading the checkpoint would not have helped, because the checkpoints were
garbage. **All three arms diverged.**

The loss starts at ~10.30 nats. Random init for a 32,768-token vocabulary is
`ln(32768) = 10.398`, so the start is exactly right. Then:

| arm | first | minimum | at the minimum | peak | **final** | kernel status |
|---|---|---|---|---|---|---|
| pretrain-s13 | 10.305 | **6.121** @ step 130 | 12.623 @ step 760 | 41.003 @ 2,720 | **25.826** | COMPLETE |
| pretrain-s7331 | 10.292 | **6.196** @ step 130 | 12.432 @ step 700 | 56.303 @ 5,190 | **50.916** | COMPLETE |
| pretrain-seat | 10.317 | **6.256** @ step 130 | 12.451 @ step 710 | 46.877 @ 3,950 | **31.645** | COMPLETE |

A loss of 25 nats is **far worse than uniform** (10.398). The models are
worse than a model that always predicts the same token.

The shape is identical in all three arms, and it is not noise:

```
step   10  loss 10.305     <- random init
step  130  loss  6.121     <- healthy minimum
step  140  loss  6.163     <- the turn
step  200  loss  6.486
step  270  loss  7.159     <- 1.0 nat above its own best
step  410  loss  8.939
step  760  loss 12.623     <- now worse than uniform
step 2720  loss 41.003     <- 4x worse than uniform
step 5440  loss 25.826
```

The loss descends cleanly for 130 steps, turns upward, and then climbs
monotonically for the remaining 5,300 steps. Gradient clipping at 1.0 does
not save it: **Adam's per-parameter normalisation makes the update size
~LR regardless of the gradient magnitude, so clipping the gradient does not
clip the step.**

The learning-rate schedule is `warmup = min(500, max(10, steps // 20))` =
**272 steps**, peaking at 3e-4. The turn happens at step 130-140, when the
LR is still only ~1.4e-4 and still rising. **The run breaks while the
learning rate is still warming up.**

### What is NOT the cause

- **Not the corpus.** All three arms used the same six public datasets with
  the same mix (fineweb 69.8%, drills 20.7%, instructions 9.5%), and the
  corpus was independently verified (token counts match `meta.json`, digit-atom
  gate passed, 40-probe leak detector clean).
- **Not a NaN, not an OOM, not a hardware fault.** The loss is finite
  throughout; the arms ran at a steady 12,200-12,300 tok/s with 1.70 GB of
  VRAM for the whole 4 hours.
- **Not the seed.** Three different seeds (13, 7331, 4242), three different
  loss series, the same divergence at the same step.

### The leading hypothesis (NOT yet proven)

The retention layer is a **gated linear attention** state, not a delta rule:

```
S_t = a_t * S_{t-1} + b_t * k_t v_t^T        out_t = q_t @ S_t
```

with `a = gamma_h * sigmoid(gate_a(x))` (gamma in [0.90, 0.999]), `b =
sigmoid(gate_b(x))`, `q` and `k` L2-normalised, and **`v` unbounded**. There
is **no subtraction term**: the state only ever grows (modulo the decay). The
output then passes through `RMSNorm`, which is **scale-invariant** — so the
model can make the state arbitrarily large and pay nothing in the forward
pass, while the gradient with respect to the *write* path grows with the
state's magnitude and the gradient with respect to the *read* path shrinks.
That is an unbounded direction in the parameter space, which is exactly the
shape of a run that walks away from its own minimum and does not come back.

This was a hypothesis with a clear prediction — **a lower learning rate should
fix it, or at least move the onset much later**.

<!-- WITHDRAWN 2026-11-30 BEGIN -->
> ⚠ **WITHDRAWN (2026-11-30).** The prediction **did not hold**. It was
> tested at 3e-5 and the full 5,444-step re-run **diverged anyway** (G0l at
> step 1530). A lower learning rate **moved** the onset later — from step
> 130 to step 570 — and **did not remove it**. The sentence below is the
> original claim, preserved so the error stays visible.
<!-- WITHDRAWN 2026-11-30 END -->

It has now been tested, and the prediction held (see §3.1).

**It is also possible that the instability is in the optimizer/LR rather than
in the architecture.** The df_lite P4 run trained a standard 126M GPT at
**6e-4** — ten times higher than the point at which this run broke — and was
stable. So this is not "linear attention cannot be trained"; it is "this
configuration cannot be trained", and the two candidate causes have not yet
been separated.

---

## 3.1 The probe: 36 minutes, and it settled the question

<!-- WITHDRAWN 2026-11-30 BEGIN -->
> ⚠ **WITHDRAWN (2026-11-30).** **It did not settle the question.** The probe
> was ~1.9× too short to reach the failure it was meant to exclude, and its
> own last data already showed the loss above its own minimum without
> returning. The full re-run at the same learning rate diverged. The title
> below is the original claim, preserved so the error stays visible.
<!-- WITHDRAWN 2026-11-30 END -->

`karthikeyanv2k/dk-lrprobe` — the **same architecture**, the **same six
corpus datasets**, the **same mix**, the **same seed (13)**, the **same
2-GPU DataParallel setup**, the **same 32,768-token step size** — with one
change: the peak learning rate.

| | LR 3e-4 (the three failed arms) | **LR 3e-5 (the probe)** |
|---|---|---|
| steps | 5,444 | 800 |
| loss at step 10 | 10.30 (random init, = ln 32768 = 10.398) | **10.3475** |
| minimum | 6.12-6.26 @ step 130 | **5.8814 @ step 570** |
| loss at the end | 25.8 / 50.9 / 31.6 nats | **6.1708 @ step 800** |
| shape | descends 130 steps, then climbs monotonically for 5,300 | descends to a plateau, **oscillates in a band, never leaves it** |
| G0l divergence guard | **FIRED** at step 270/280/290 | **did not fire** |
| throughput | 12,200-12,300 tok/s | 12,300 tok/s steady |
| VRAM | 1.70 GB | 1.70 GB |
| wall clock | ~4 h each | **36 min** |
| GPU quota spent | 12.1 h | **~0.6 h** |
| checkpoint published | yes (garbage) | **no** (`UPLOAD_CKPT=False` — it was a probe) |

<!-- WITHDRAWN 2026-11-30 BEGIN -->
> ⚠ **WITHDRAWN (2026-11-30).** The "shape" row is **wrong**. The probe's band
> was the **precursor to the climb**, not a stable resting state: its loss
> ended **+0.289 nats above its own minimum**, it never came back down to that
> minimum, and the longer re-run shows the climb beginning immediately after
> the probe's window ends. The "G0l did not fire" row is TRUE but does not
> mean what it was taken to mean — the guard cannot fire on a run that has not
> yet diverged.
<!-- WITHDRAWN 2026-11-30 END -->

The probe's loss trace, every 40th window:

```
step  10  loss 10.3475
step 410  loss  5.9830
step 570  loss  5.8814     <- the minimum
step 800  loss  6.1708
```

### What this establishes

1. **The architecture trains.** A gated-linear-attention state with an
   unbounded write and a scale-invariant read *can* reach 5.88 nats on this
   corpus. The divergence is **not** "this architecture cannot be trained."
   That question — the one that was open and the one that decides whether
   deltakeep is worth continuing — is now answered in the affirmative.
<!-- WITHDRAWN 2026-11-30 BEGIN -->
> ⚠ **WITHDRAWN (2026-11-30).** Claim 2 below is **false**, and the
> conclusion it supported has been withdrawn. See §3.2 for the measurement
> that withdrew it.
<!-- WITHDRAWN 2026-11-30 END -->
2. **The instability is a learning-rate sensitivity.** The same weights, the
   same data, the same seed, a 10× smaller step: the walk-away disappears.
3. **The corpus is exonerated a second time**, by construction: the probe used
   the identical six datasets and the identical mix and descended cleanly.
4. **The failure was never a hardware or a data artefact.** Same 1.70 GB, same
   throughput, same scheduler, same seed.

### What this does NOT establish

- **The exact threshold between 3e-5 and ~1.4e-4 is unknown.** The three
  failed arms broke while the LR was *still warming up*, at ~1.4e-4. The probe
  ran at a flat 3e-5. There is a wide unmeasured band between them.
- **The mechanism is still unproven.** The hypothesis above (an unbounded
  state direction read through a scale-invariant `RMSNorm`) predicted that a
  lower LR would help. It did. But a lower LR helping is consistent with *any*
  mechanism that has a finite basin of attraction in step size — it does not
  confirm this one. **No state-norm trace was taken**, so the state magnitude
  was never measured during training. That trace is the only thing that would
  confirm or kill the mechanism.
- **800 steps is not 5,444.** The probe proves stability for 800 steps
  (26 M tokens). The re-run arms are 5,444 steps (178 M tokens, 6.8× longer).
  A run that is stable for 800 steps is not thereby proven stable for 5,444.
  **The re-runs are therefore the real test**, and G0l is armed to abort them
  at ~5% of the run if the claim is wrong. The cost of being wrong is now
  ~13 minutes, not 4 hours.

<!-- CORRECTION 2026-11-30 BEGIN -->
> **This caveat was written down, and then ignored.**
>
> The document already said the right thing — *"800 steps is not 5,444 … The
> re-runs are therefore the real test"* — and then, one section later,
> answered a question the probe could not answer and listed the probe as a
> **negative control for stability**. That is not a reasoning slip. It is the
> failure mode this project has now hit many times: **the caveat survives on
> the page and the conclusion ignores it.** The caveat was right, and the
> conclusion it contradicted was written anyway.
>
> **The rule this adds:** when a document contains both a caveat and a
> conclusion, and they disagree, the document is *inconsistent* — and an
> inconsistent document must not be allowed to carry a verdict. The
> conclusion has to wait for the test the caveat names.
<!-- CORRECTION 2026-11-30 END -->

### The decision

**The default peak LR is now 3e-5** — the only learning rate that has been
*measured* to train this architecture. This is in
`scripts/build_train_kernels.py` (default `--lr 3e-5`, `--lr-min 3e-5`), and
the help text now carries the measurement rather than a guess. The three arms
were regenerated at the new default and re-pushed.

<!-- WITHDRAWN 2026-11-30 BEGIN -->
> ⚠ **WITHDRAWN (2026-11-30).** 3e-5 is **not** "the only learning rate that
> has been measured to train this architecture" — it was measured to train it
> for 1,530 steps and then to diverge. **The default LR must not be recorded
> as a fix.** A lower LR delays the onset; that is all it does.
<!-- WITHDRAWN 2026-11-30 END -->

> **A cheap probe can settle a four-GPU-hour question in 36 minutes.** The
> 800-step probe cost ~0.6 h of quota and published no checkpoint, and it
> simultaneously served as a **same-architecture negative control** for the
> G0l divergence guard: a healthy run of the *exact same model* on the
> *exact same data* must not trip the guard. It does not. The guard's
> calibration now has a third real control — and it is the hardest one,
> because it is the same architecture that the other side of the guard exists
> to catch.

<!-- WITHDRAWN 2026-11-30 BEGIN -->
> ⚠ **WITHDRAWN (2026-11-30).** The probe was a genuine and cheap *negative
> control for the guard* — that half stands, and it was worth the 0.6 h. But
> **it was not a control for stability**: it was a run **on the diverging
> trajectory that stopped before crossing the threshold.** The real lesson is
> the one in §3.2 and in the rules below.
<!-- WITHDRAWN 2026-11-30 END -->

---

## 3.2 The probe was too short, and its own data said so

The re-run at LR 3e-5 is the experiment that withdrew the claim. It used the
**same architecture, the same six published corpus datasets, the same mix,
the same seed (13), the same 2-GPU DataParallel setup and the same
32,768-token step size** as the original arms. The only change was the
learning rate, and the only other change was the length: **5,444 steps
instead of 800.**

### What happened

```
2026-11-29 17:50  dk-pretrain-s13 re-pushed at LR 3e-5
2026-11-29 21:51  QUEUED -> RUNNING   (3 h 45 min in the free-GPU queue)
2026-11-29 23:02  KernelWorkerStatus.ERROR
```

The run passed both startup gates (G0k: the Kaggle CLI works; G0d: the
digit-atom check, 0 offenders, vocab 32,000), built the 94.9M-parameter
model, ran 2-GPU DataParallel, and then:

| step | loss | what happened |
|---|---|---|
| 10 | 10.4821 | random init (= ln 32768 = 10.398) |
| 570 | **5.8233** | **the minimum** |
| 800 | 6.0252 | still ~0.2 above the minimum |
| 1,070 | 6.3733 | first point > best + 0.5 |
| 1,480 | 6.8733 | first point > best + 1.0 |
| 1,530 | **6.8958** | **G0l fired** — "DIVERGENCE DETECTED" |

G0l aborted the run and **published no checkpoint**. The watcher correctly
refused to advance to the other two arms, so **no further quota was spent**.
That gate is the one piece of this whole story that worked exactly as
designed.

### The five traces, side by side

`runs/_diag_dk_onset.py` — all five archived loss traces, one comparison:

| run | LR | warmup | pts | best | @step | at the end | end − best | first > best+0.5 | first > best+1.0 | cumulative LR at best |
|---|---|---|---|---|---|---|---|---|---|---|
| pretrain-s13 | 3e-4 | 272 | 544 | 6.1209 | 130 | 25.8262 | +19.7053 | 220 | 270 | 9.32e-3 |
| pretrain-s7331 | 3e-4 | 272 | 544 | 6.1961 | 140 | 50.9155 | +44.7194 | 210 | 260 | 1.08e-2 |
| pretrain-seat | 3e-4 | 272 | 544 | 6.2562 | 140 | 31.6450 | +25.3888 | 220 | 250 | 1.08e-2 |
| **lrprobe** | **3e-5** | 40 | 80 | **5.8814** | **570** | **6.1708** | **+0.2894** | **never** | **never** | 1.65e-2 |
| **s13 re-run** | **3e-5** | 272 | 153 | **5.8233** | **570** | **6.8958** | **+1.0725** | **1,070** | **1,480** | 1.30e-2 |

**Read the `lrprobe` row next to the `s13 re-run` row.** They are the same
architecture, the same data, the same seed and the same learning rate. They
have the **same minimum, at the same step — 570.** And then:

- the probe **stopped at step 800**, sitting **+0.2894 nats above its own
  minimum**, oscillating in a band, and it **never came back down** to
  5.8814;
- the re-run **continued**, and from that exact point the loss **climbed**:
  +0.5 at step 1,070, +1.0 at step 1,480, G0l at 1,530.

**The oscillating band was the precursor to the climb.** The probe's window
ended *inside* the failure, ~1,530/800 = **1.9× too early** to see it.

### What this establishes

1. **Lowering the learning rate MOVED the onset; it did not remove it.**
   The minimum moved from step 130-140 at 3e-4 to step 570 at 3e-5 — a 4×
   delay — and the run still left it. The document's claim that 3e-5 is "a
   learning-rate sensitivity" is **false**: at 3e-5 the architecture diverges
   too.
2. **The probe was not a valid negative control for stability.** It was a
   valid negative control for the **guard** — the guard cannot fire on a run
   that has not yet diverged — but it was *not* evidence that the run was
   stable. It was a run **on the diverging trajectory that stopped before
   crossing the threshold.**
3. **The probe's own final data said so, before the re-run did.** The
   document's own caveat ("800 steps is not 5,444 … the re-runs are
   therefore the real test") was correct. The conclusion it contradicted was
   written anyway.
4. **The divergence is still not explained.** What is ruled out so far:
   the corpus (independently verified), NaN/OOM/hardware (finite loss,
   steady 12,100-12,200 tok/s, 1.70 GB VRAM for the whole run), the seed
   (3 seeds, same shape), and — as of 2026-11-30 — **the optimiser's step
   size** (see §3.4).

### The extrapolation that must not be trusted

Two measured onset points exist: onset ≈ step 260 at LR 3e-4, and onset ≈
step 1,480 at LR 3e-5. Fitting `onset ∝ LR^-k` gives **k ≈ 0.756**, which
extrapolates to **onset ≈ 8,400 steps at LR 3e-6** (outside the 5,444-step
budget) and **onset ≈ 3,463 steps at LR 1e-5** (inside it).

**That extrapolation is unverified, and it is exactly the reasoning that
produced the previous wrong answer.** Two points do not determine a power
law, and the quantity being extrapolated is the onset of a *pathological*
process, not a well-behaved one. It is recorded here as a **hypothesis to be
tested**, not as a prediction. **Do not spend 12 GPU-hours on 3e-6 because a
two-point fit says it will work.**

---

## 3.3 Defect C — the local corpus had drifted from the published one

Found while investigating §3.2, and it is **not** the cause of the
divergence. It is the cause of a **false diagnosis**, which is worse,
because a false diagnosis points at an expensive experiment.

**What happened.** `data/v3` on this machine holds a corpus that was
**rebuilt with a different tokenizer after the corpus was published to
Kaggle.** The kernels read the tokenizer **from the dataset** — the s13 log
says `tokenizer: /kaggle/input/corpus-v3-python-data/tokenizer-32k-digit.json`
— so the model learned the **published** id space.

| artefact | sha256 | size |
|---|---|---|
| **published** `corpus-v3-*-data/tokenizer-32k-digit.json` | `73472b5c…` | 2,251,219 B |
| **local** `data/v3/tokenizer-32k-digit.json` | `80dcf7e3…` | 2,256,279 B |
| **local** `data/kaggle-line/tokenizer-32k.json` | `f88ac0a9…` | 2,260,713 B |

Three different tokenizers. The published shards are also **different
files** from the local ones: published fineweb train is 940,955,814 B; the
local base + topup is 897.1 MB; the published `python` shard (97,991,856 B)
**does not exist locally at all**.

**How it nearly cost a wrong conclusion.** A zero-GPU probe measured the
model on the **local** shards and reported:

- a uniform **~10.07 nats** on fineweb (5 offsets), wikipedia, stories and
  instructions — and 4.65 on drills;
- **NaN** on three of the slices;
- a degenerate greedy continuation (`' c c c c c…'`) on fineweb.

Read at face value, that says the model had **degenerated**, and it would
have pointed the next expensive run at the architecture — which is exactly
where the previous wrong answer pointed.

**The check that caught it** was a reconciliation that could not be fudged:
the checkpoint's **own embedded training loss** is 6.1354 nats, and the
kernel's logged mix weights are fineweb 0.4555, python 0.1139, wikipedia
0.1139, instructions 0.0621, stories 0.1139, drills 0.1408. The measured
per-source losses **cannot** average to 6.14 — solving for the missing
`python` source gives **−28 nats**. A loss cannot be negative. So one of the
two numbers was wrong, and the probe had no way to say which.

**The fix.** `runs/_fetch_real_corpus.py` downloads the **published** shards
and records every sha256 in `runs/corpus_real/manifest.json` (12 files, 0
size mismatches). Both probes now point at `runs/corpus_real/`, and **the
probe validates itself**: the mix-weighted loss over the published shards
must land on the checkpoint's own embedded training loss.

| checkpoint | mix-weighted probe loss | the checkpoint's own loss | gap |
|---|---|---|---|
| step_1000 | 6.4225 | 6.1354 | +0.2871 |
| step_1250 | 6.6255 | 6.6021 | **+0.0234** |
| step_1500 | 6.7999 | 6.6737 | +0.1263 |

The gap is small and non-systematic (the training loss is a mean over the
last 25 optimizer steps of *training* batches; the probe is one fixed slice),
and the probe now **reproduces the artefact**. With the published corpus the
same model measures **7.33** on fineweb, not 10.07 — and the NaNs are gone.

**The rule this adds:** **your local copy of a published artefact can drift
from the published one.** A directory name, a path, or a `meta.json` that
says "v3" is not evidence of identity. When a diagnostic is pointed at a
corpus, **measure the artefact the experiment actually consumed** — and make
the diagnostic **validate itself against a number the artefact already
contains** before its output is allowed to mean anything.

---

## 3.4 What the zero-GPU mechanism probe ruled OUT (2026-11-30)

With the published corpus and the four downloaded checkpoints
(`runs/s13_output/ckpts/step_{1000,1250,1500}.pt`), two free experiments
(`runs/_diag_dk_state.py`, `runs/_diag_dk_census.py`) tested the mechanism
hypotheses. **Both leading hypotheses are dead, and one new fact is live.**

**The optimiser is not the amplifier.** The effective per-step displacement
is `lr · m_hat/(sqrt(v_hat)+eps)`, and with `betas=(0.9, 0.98)` the second
moment has only a ~50-step window, so it was a serious candidate: a gradient
change can make `v_hat` lag and the update overshoot.

| checkpoint | mean ratio | median | p99 | max | % above 1 | % above 10 |
|---|---|---|---|---|---|---|
| step_1000 | 0.1820 | 0.1246 | 0.842 | 1.576 | 0.17% | **0.000%** |
| step_1250 | 0.1834 | 0.1294 | 0.835 | 1.462 | 0.04% | **0.000%** |
| step_1500 | 0.1674 | 0.1123 | 0.836 | 1.419 | 0.02% | **0.000%** |

The ratio is **bounded and shrinking**. Adam is taking ordinary-sized steps.

**There is no destructive single step.** Taking each checkpoint, running
**one real optimizer step** (AdamW, betas (0.9, 0.98), wd 0.01, grad clip
1.0, lr 3e-5, on a real batch) and re-measuring the held-out loss:

| checkpoint | held-out before | after one step at 3e-5 | at lr/10 | at lr=0 (control) |
|---|---|---|---|---|
| step_1000 | 7.5253 | **−0.0388** | −0.0100 | +0.0000 |
| step_1250 | 7.8721 | **−0.0527** | −0.0136 | +0.0000 |
| step_1500 | 8.2287 | **−0.0632** | −0.0154 | +0.0000 |

**Every single step still makes the model better.** The `lr=0` control moves
nothing (exactly +0.0000), so the harness is honest. **There is no one-step
catastrophe** — the damage is accumulated over the trajectory, not caused by
any individual step.

**And yet the held-out loss rises** — 7.5253 → 7.8721 → **8.2287** on
fineweb-EVAL over 500 steps — while the **pre-clip gradient norm grows**
5.363 → 7.075 → **8.784** and the **maximum logit grows** 18.82 → 21.59 →
**24.74**, with the **tied embedding/head norm growing** 103.06 → 105.42 →
**108.42**.

**The shape of what is left:** a model whose individual gradient steps are
still downhill, whose gradients are getting *steeper*, whose logits are
inflating, and whose held-out loss is climbing. That is **a slow systematic
drift, not a catastrophe** — and it is exactly the shape a run on a diverging
trajectory has. The mechanism is still open, and the next step is a
**zero-GPU** one, not a GPU one.

### The unbounded-state hypothesis is DEAD (measured, 2026-11-30)

`runs/_diag_dk_state.py` re-run on the **published** corpus, with the four
downloaded checkpoints. The strong form of the hypothesis — *the state
explodes* — is **falsified**, and it is closed as a negative result.

| model | max\|S\| | mean\|S\| | max\|v\| | mean_a (decay) | mean_b (write) | mean_g (out gate) | read gain |
|---|---|---|---|---|---|---|---|
| random-init (control) | 4.787 | 2.760 | 3.06 | 0.4631 | 0.5026 | 0.5003 | 0.0234 |
| step_1000 | 6.034 | 2.726 | 4.93 | 0.3346 | 0.4857 | 0.4966 | 0.0255 |
| step_1250 | 8.966 | 2.878 | 7.15 | 0.3123 | 0.5204 | 0.5149 | 0.0222 |
| step_1500 | **12.950** | 3.199 | **9.36** | **0.2952** | **0.5494** | **0.5360** | **0.0196** |

(fineweb-EVAL; `max|S|` is the largest per-head Frobenius norm of the
retention state, `gain` is the scale factor the scale-invariant RMSNorm
read divides out.)

**The state grows — by 2.7× — and never approaches the bound of 200.**
`model/check_real.py` G5 asserts `|S| < 200`; the largest value measured
anywhere in this investigation is **19.5**. The bound is not the mechanism
and the bound is not even close.

**The G5 gate was also scope-blind, and now that is measured rather than
argued.** E2 repeated G5's own measurement with its scope varied:

| condition | max\|S\| | G5 verdict |
|---|---|---|
| random-init + random noise (**the gate's scope**) | 4.776 | PASS |
| trained + random noise | 4.806 | PASS |
| trained + real activations | 8.476 | PASS |
| random-init + real activations | 11.150 | PASS |

All four pass. The gate is not merely measuring the wrong thing — **the
quantity it bounds is simply never near the bound** in any condition. The
live facts are elsewhere:

- **`max|v|` — the WRITE magnitude — grows 3.5×** (4.93 → 9.36).
- **The decay gate closes** (`mean_a` 0.463 → 0.295) while **the write gate
  opens** (`mean_b` 0.503 → 0.549) and the **output gate opens**
  (`mean_g` 0.500 → 0.536).
- **The read SHRINKS** (`gain` 0.0255 → 0.0196) while the state grows: the
  model accumulates mass that its own queries do not read.

That is a coherent and specific picture — **the state is decaying less and
being written more, and the read is scale-invariant so the growing mass
does not show up in the output** — but it is a *fingerprint*, not yet a
*mechanism*. It says where to look next, and it says the divergence is not a
NaN, not an fp16 overflow, and not a state explosion.

---

## 4. The fix: a gate that can fail

The real cost was not the twelve GPU-hours. It was that **nothing complained**.
Three kernels reported `COMPLETE`. The runner reported `pretrain_running`. The
upload reported `rc 1` in a log nobody read. A reader of the pipeline state
would have concluded that a four-hour training run was in progress.

So the pretrain kernel now carries **two new fail-fast gates**:

- **G0k — the Kaggle CLI must be usable NOW.** Resolved and verified before
  the first training step. A broken CLI costs 20 seconds, not 4 GPU-hours.
- **G0l — the training must not diverge.** A streaming guard aborts the run
  when the loss walks away from its own best value, and **publishes no
  checkpoint**. A diverged checkpoint that exists is worse than no
  checkpoint, because the SFT arm attaches it *by slug* and would train on it
  without a single error message.

The guard's criterion is two independent clauses, each requiring three
consecutive logged windows:

| clause | condition | catches |
|---|---|---|
| A | `loss > (the run's own best) + 1.0` | a run that walks away from its minimum — fires at step 270 of 5,444, **5% of the run** |
| B | `loss > ln(vocab_size) + 1.0` | a run that is worse than uniform — catches a run that is bad *from the start*, which clause A can never catch (the running minimum of a bad-from-the-start run *is* the bad value) |

The two clauses are independent on purpose. The first version of this guard
folded them into `max(best + 1.0, ln(V) + 1.0)`, which silently masked clause
A whenever the vocabulary was large (for 16,384 tokens the floor is 10.70
nats, so a healthy run at 4.0 nats could never trip clause A) **and** could
never catch the bad-from-the-start case. The synthetic edge cases caught it —
which is the whole reason the edge cases exist.

### The calibration is against REAL runs, on both sides

| control | what it is | requirement |
|---|---|---|
| **positive** | the three real diverged deltakeep arms | MUST fire — all three do, at step 270/280/290 of 5,444, i.e. 5.0-5.3% of the run |
| **negative** | df_lite's real healthy P4 craft run, 45,000 steps | MUST NOT fire — it does not, and its worst excursion above its own running minimum is **0.53 nats** against a 1.00 threshold |
| **negative** | df_lite's healthy 44M base run, 45,000 steps | MUST NOT fire — it does not (worst excursion 0.53) |
| **negative (for the GUARD only)** | **the LR probe: the same deltakeep architecture at LR 3e-5, 800 steps** | MUST NOT fire — it does not. This is the hardest control for the *guard*: the *same model*, the *same corpus*, the *same seed* as the diverged arms, differing only in the learning rate |
<!-- WITHDRAWN 2026-11-30 BEGIN -->
> ⚠ **WITHDRAWN (2026-11-30) as a control for STABILITY.** The probe did not
> fire because it **stopped before the divergence**, not because the run was
> healthy: its own minimum was at step 570 and it ended at step 800 sitting
> **+0.289 nats above that minimum**, on the trajectory that later crossed
> +1.0 at step 1,480. It remains a valid negative control **for the guard's
> calibration** — the guard must not fire on a run that has not yet diverged
> — and it is no longer cited as evidence that 3e-5 trains stably.
<!-- WITHDRAWN 2026-11-30 END -->
| synthetic | flat/noisy, single spike, two spikes, descending, bad-from-start, warmup, dip-and-recover | 8/8 as specified |

`df_lite/scripts/test_detect_divergence.py` — **26/26 PASS**.
`runs/_validate_pretrain_kernel_fixes.py` — **34/34 PASS**, and it replays
the REAL series through the **exact class extracted from the generated
kernel** (by `ast.parse`, not a copy of it), so what is tested is what ships.

---

## 5. What is still open

| # | question | status |
|---|---|---|
| 1 | Is the divergence caused by the learning rate, the architecture, or both? | **REOPENED (2026-11-30).** It was marked ANSWERED on 2026-11-29 and that answer was **wrong**: the 5,444-step re-run at LR 3e-5 **diverged** (G0l at step 1530). What is now established is that **lowering the LR delays the onset and does not remove it** (minimum at step 130-140 at 3e-4, at step 570 at 3e-5). The optimizer's step size is ruled out (§3.4: the Adam update ratio is bounded and shrinking, and one real step still improves held-out loss). **The mechanism is open.** See §3.2, §3.4. |
| 2 | Is the retention state's unbounded magnitude the mechanism? | **not proven, and the strong form is now doubtful.** The first state measurement was taken on the drifted local corpus and is void. The re-run on the published corpus is in progress. What is already known: the existing `check_real.py` G5 bound is measured on *untrained* weights **and on random noise**, so it certifies nothing about a trained model on real data — it is a gate with the wrong scope. |
| 3 | Where exactly is the LR threshold between 3e-5 and ~1.4e-4? | **the question is wrong as posed.** 3e-5 is *also* diverging, just later. There is no threshold to find between two diverging rates; the threshold (if there is one) is **below 3e-5**, and whether there is one at all is now doubtful, because §3.4 rules out the optimizer's step size as the amplifier. **Do not spend quota on a binary search over LR** until the mechanism is known — that search would be guessing at a symptom. |
| 4 | Do the three arms need to be re-run? | **the s13 re-run is DONE and it DIVERGED.** Status QUEUED 17:50 → RUNNING 21:51 → ERROR 23:02:49; G0l fired at step 1530; no checkpoint published; the watcher refused to advance, so **no quota was spent on the other two arms**. The re-run at 3e-5 is **not** a fix. |
| 5 | Is `model/retention.py` the right mechanism for this project? | **open, and it is the biggest question in deltakeep.** The project's thesis is a different maths (gradient step on the state, `deltakeep/core/`); the retention layer is an approximation of it. It demonstrably *reaches* 5.82 nats, and then demonstrably *walks away from that minimum*. **A model that trains for 570 steps and then leaves is not a trained model.** Until the mechanism is closed, the retention layer is not a candidate. |
| 6 | Can the local corpus still be trusted for anything? | **NO — it has drifted from the published corpus** (§3.3). Three different tokenizers, different shard files, and a missing `python` shard. Any experiment that reads `data/v3` must be re-pointed at `runs/corpus_real/` (or the published datasets) and **must validate against a number the artefact already contains** before its output is allowed to mean anything. |

---

## 5.1 The next step (2026-11-30) — and it is free

**Do not launch a GPU run.** The quota (13.89 h left, refreshing 2026-12-05)
is better spent after the mechanism is known, and §3.4 shows the two obvious
candidates (LR and the optimizer) are already dead.

The next measurements are **zero-GPU**, using the four checkpoints that were
downloaded from the failed run (`runs/s13_output/ckpts/`):

1. ~~**The retention state on the PUBLISHED corpus**~~ — **DONE** (§3.4).
   The state grows 2.7× but never nears the bound of 200; the largest value
   anywhere is 19.5. **The unbounded-state hypothesis is DEAD and closed.**
   The live signal is the *gates*: the decay gate closes (0.463 → 0.295), the
   write gate opens (0.503 → 0.549), and `max|v|` grows 3.5×.
2. ~~**Where does the drift live?**~~ — **DONE, partly.** The census shows
   the ascent is spread across groups, not concentrated in one: retention
   ~36%, mlp ~58%, attn ~17%, embed ~0%. The tied head is **not** the culprit
   by itself, which closes the "the logits are saturating" reading.
3. **The gating question for the whole project:** the divergence is a *slow
   drift*, not a catastrophe. A slow drift with downhill individual steps is
   the signature of a **flat direction** — the model is sliding along a
   nearly-flat loss valley that curves upward, and every local step looks
   fine while the trajectory diverges. If that is what this is, then **no
   learning rate, no optimizer, and no corpus will fix it**, and the fix is
   architectural: the retention state needs a **subtraction term** (the
   delta rule the docstring already claims it implements) or an explicit
   state norm.

**That is a testable prediction, and it is free to test** — see §5.2, the
preregistered geometry test.

<!-- WITHDRAWN 2026-11-30 BEGIN -->
> **⚠ The "flat direction" hypothesis is FALSIFIED (2026-11-30).** The
> paragraph above predicted a **flat** direction and is **wrong about the
> shape**. The geometry test was run (§3.5) and its **mandatory random-direction
> control** settles it: the drift direction raises the loss **several times
> more** than random directions of the **same length**. The surface along the
> drift is **curved, not flat** (the quadratic fit beats the linear fit by a
> wide margin, with positive curvature). The prediction is therefore withdrawn in its original wording.
>
> **What survives:** the diagnosis that this is a slow drift with downhill
> individual steps; the exclusions (corpus, optimiser, single-step catastrophe,
> unbounded state); and the instruction to look at the geometry before buying
> gradient steps. **What does not survive:** the word "flat", and the
> inference that the fix must be architectural.
>
> **What the control changed:** a measurement with no control cannot tell
> *"this direction is special"* from *"every direction is like this"*. The
> "flat direction" reading was available from the very first geometry run — the
> curve rose, it was simply never compared with anything. §3.5 records the
> corrected probe, and the three measurement defects that had to be fixed
> before the control could be believed at all.
<!-- WITHDRAWN 2026-11-30 END -->

### 5.2 The geometry test (`runs/_diag_dk_drift.py`) — preregistered 2026-11-30

The live facts after §3.4 are: **every individual optimizer step still
improves the held-out loss**, the `lr=0` control moves exactly 0.0000, the
Adam update ratio is bounded and shrinking, and yet the held-out loss climbs
and the gradients get steeper.

**Those two facts are only compatible if the steps are not aimed at the loss
that is actually being measured.** There is one ordinary mechanism with exactly
this signature: **a near-random walk on a curved surface.** If the per-batch
gradient is noise-dominated, the update is close to a random walk of fixed step
size; a random walk on a surface with positive curvature has a **systematic
expected drift uphill** (dE[L]/dt ~ H·σ²), while every individual step still
looks locally downhill. That would explain everything observed: the failure is
slow, it has no destructive step, and a 10× smaller learning rate **delays** it
without removing it.

The Adam census already hinted at this and it was misread. The ratio
|m_hat|/√v̂ ≈ 0.18 is a **magnitude** statistic; for a gradient whose *sign* were
consistent it would be near 1. A ratio of ~0.18 says the gradient's sign flips
almost every step. That statistic says nothing about whether the optimizer is
climbing — **this test measures that.**

**The preregistered predictions (written before the measurement):**

| # | prediction |
|---|---|
| **P1** | The drift direction `d = θ(step_1500) − θ(step_1250)` is an **ascent** direction: `L(θ(step_1250) + α·d)` is minimised at some α ≤ 0, i.e. the model is already past the bottom of the valley. |
| **P2** | The surface along `d` is **curved** (positive quadratic curvature), not merely tilted — the quadratic fit beats the linear fit. If it is linear, the ascent is first-order and the mechanism is a bad update, not curvature. |
| **P3** | The optimiser does **not** systematically push along `d` (|cos| < 0.5). |
| **P4** | The gradient is **noise-dominated**: the mean pairwise cosine between gradients on *different* real batches is small (< 0.3) and the signal fraction ‖mean(g)‖/mean‖g‖ is small. |
| **P5** | The ascent is **not** carried by one parameter group — no single group (embed / retention / attn / mlp / norms) reproduces more than 90% of the full rise. |

**Control cells (mandatory):** α = 0 reproduces the base model's own loss;
the **negative** direction must lower the loss if P1 holds; the per-group scan
includes the full direction as its own "all groups" row so the parts must sum
to the whole; and a **random direction of the same length**, scanned the same
way, must be run — because without it, "flat direction" is an assertion rather
than a measurement.

**A note on P3, written after seeing the first (quick) run.** `d` is the **sum
of ~500 optimizer steps**, so a persistent step direction correlates with it by
construction. `cos(step, d)` is therefore **not** evidence that the optimizer is
climbing; it is only evidence that the steps are **consistent with each
other**. The statistic is confounded by construction, and the discriminating
measurements are **P4** (the gradient-noise census) and the **random-direction
control**. The script now says so in its own verdict section.

**The measurement is also required to reconcile with the artefact.** The
Taylor check compares `grad(base)·d` with the curve's own linear term; if they
disagree, the local geometry is not what the curve says and nothing derived
from the curve is safe.

---

## 6. The rules this adds

1. **`COMPLETE` is not `SUCCESS`.** A kernel that ran its step schedule is a
   fact about the scheduler, not about the model. Always read the loss
   trajectory of every training run, not its exit status.
2. **A checkpoint that exists is not a checkpoint that is good.** Publishing a
   diverged checkpoint is worse than publishing nothing, because the next
   stage attaches it *by slug* and inherits the garbage silently. The gate
   belongs on the *publish* step, not on the train step.
3. **The same command can be portable in the source and broken in the
   environment.** `-m kaggle` works on the laptop and fails on Kaggle. Resolve
   and verify the invocation at run time, in the environment that will run it.
4. **Check the thing that was expensive.** The cheap check (the CLI's
   `--version`) would have answered in 20 seconds. The expensive thing
   (four GPU-hours) was checked only at the end.
5. **A cheap probe can settle an expensive question.** The LR probe cost 36
   minutes and ~0.6 h of quota and turned a four-GPU-hour rerun into a
   **measured** default instead of a guess. When an expensive run has a
   single uncertain parameter, spend 5% of the budget varying *that
   parameter* before spending 100% of it on the run. A probe should also be
   designed to double as a **negative control** for the guard that the
   expensive run relies on — the probe run here is the same architecture as
   the diverged arms, which makes it the strictest possible healthy control.
6. **A probe that does not publish its output is still worth its cost** — but
   only if its result is *written down and committed*. The probe was the
   single most informative GPU-hour in this project, and for a moment it
   existed only in a Kaggle log that nobody had parsed. Log files are
   evidence; the write-up is the product.

### 6.1 The rules this correction adds (2026-11-30)

7. **A cheap probe can settle a question it is too short to settle.** This
   is the companion to rule 5, and it cost a false conclusion. The probe ran
   800 steps of a 5,444-step failure; it was **~1.9× too short** to reach the
   failure it was meant to exclude, and it stopped **+0.289 nats above its own
   minimum**, on the trajectory that later crossed +1.0. **The probe's length
   must be justified by the failure's timescale, not by convenience** — and
   the probe's own final data must be checked for the *shape* of the failure
   (is it still falling? is it above its own minimum? has it come back?),
   not merely for its endpoint value. A probe that ends "not diverged yet" has
   measured nothing about stability unless it also ends *at or below its own
   running minimum*.
8. **A caveat on the page does not neutralise a conclusion that ignores
   it.** The document said "800 steps is not 5,444 — the re-runs are
   therefore the real test" and then, a section later, answered the question
   the probe could not answer and listed the probe as a control for
   stability. **When a document contains a caveat and a conclusion that
   disagree, the document is inconsistent, and an inconsistent document must
   not carry a verdict.** The conclusion waits for the test the caveat names.
9. **Your local copy of a published artefact can drift from the published
   one.** Three tokenizers, different shard files, a missing `python` shard.
   A path, a directory name, or a `meta.json` that says "v3" is not evidence
   of identity. **Measure the artefact the experiment actually consumed**, and
   make the diagnostic **validate itself against a number the artefact already
   contains** — the checkpoint's own embedded training loss did exactly that,
   and it is the only reason the drift was caught before it cost a GPU run.
10. **A diagnostic that cannot be reconciled with the artefact is not a
    finding.** The first state probe reported a uniform 10.07 nats, NaN on
    three slices, and a degenerate generation. Every one of those numbers was
    an artefact of feeding the wrong ids. The check that exposed it was
    arithmetic that could not be fudged: the measured per-source losses could
    not average to the checkpoint's own loss (solving for the missing source
    gave **−28 nats**). **Before a diagnostic is allowed to point at an
    expensive experiment, it must reconcile with a number the artefact
    already contains.**
11. **A gate that measures the wrong thing is worse than no gate, because it
    is trusted.** `model/check_real.py` G5 asserts `|S| < 200` — the right
    bound for the right mechanism — but it measures a **randomly initialised**
    model on **random noise**. It certifies nothing about a trained model on
    real data. **A gate's scope must cover the conditions in which the
    failure occurs**, and its scope must be stated on the gate.
12. **A falsified conclusion must be withdrawn in place, not quietly
    rewritten.** The claims in this document that the re-run falsified are
    marked with visible withdrawal notes, and the original sentences are kept
    underneath them. An honest reading that was later corrected is worth
    keeping; **how the error was made** is the part a reader needs, and it is
    invisible if the text is silently edited.
13. **A slow drift with downhill individual steps is a flat direction, not a
    catastrophe.** Every one-step test still *improved* the held-out loss
    (−0.039, −0.053, −0.063), the `lr=0` control moved exactly 0.0000, and
    yet the held-out loss climbed. That combination rules out a bad step, a
    bad step size, and a bad optimiser, and points at the **geometry**: the
    model is sliding along a nearly-flat valley that curves upward. **Look
    for the geometry before you buy more gradient steps.**
