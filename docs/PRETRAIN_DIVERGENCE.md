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

## 3.5 The geometry test, run correctly (2026-11-30) — the "flat direction" hypothesis is DEAD

§5.2 below preregistered five predictions and three **mandatory** control
cells for this test. The test was run. **The first version of the probe had
three measurement defects, all of which were found by checks rather than by
reading, and none of which raised an exception or printed a warning.** The
corrected probe is `runs/_diag_dk_drift2.py`; the defective one is kept, byte-
compatible with the result it produced, at `runs/_diag_dk_drift.py`
(its output is preserved at `runs/dk_drift_v1_tiedefect.json`).

**And then the "corrected" probe turned out to have two more of its own.**
They were found when the corrected probe was first run **in full** rather
than in its short mode, and then locked down with a self-test
(`runs/_diag_dk_drift2_selftest.py`, 11 checks, all of which can fail). The
point of recording that is not that the first version was bad — it is that
**"the corrected probe" is not a state a project reaches once.** Every probe
needs its own gate, and the gate has to be run against the probe *as it
will actually be run*, not in a mode that happens to hide the defect.

**And then the record's own verifier found a sixth — of a different kind.**
The artefact carried a `"checkpoints": {}` field that was **initialised and
never filled**, while the write-up quoted step 1000/1250/1500. An empty
field in an artefact is a small trap: a reader (or a checker) sees `{}` and
can conclude *"no checkpoints were used"*, and be wrong. It is the same
family as this project's older rule — *a field you write is not a field the
server reads* — except that here the field is never read at all.

### The six defects

| # | the defect | how it failed *silently* | what it produced |
|---|---|---|---|
| **1** | **A tied parameter voided a whole group.** `model/model.py` line 155: `self.head.weight = self.embed.weight`. The head and the embedding are **one tensor**, but the checkpoint carries **both** keys. `load_state_dict` writes the perturbed key and then writes the **unchanged** second key over the same parameter. | the group it belonged to **moved nothing at all** | a rise of exactly **+0.0000**, read as *"embed carries 0.0% of the rise"* |
| **2** | **The tied tensor was counted twice.** `named_parameters()` yields **121** unique tensors; the checkpoint carries **129** keys (121 parameters + 7 buffers + the aliased head). | every length, every cosine and **the random-direction control itself** were computed in a space where one tensor was counted twice; and the control was voided as well, because the random values drawn for the two aliases disagreed and only one survived the load | `\|d\|` = 17.8869 instead of **15.8598**; the control cell did not control what it claimed to |
| **3** | **The Taylor check compared two different objectives.** It compared `grad(base)·d` computed on **fineweb-EVAL** against the linear coefficient of the **mix-weighted** curve. | neither number was wrong; they answered different questions | a **"FAILED"** consistency check that was really an **objective mismatch** |
| **4** | **The central difference was sign-flipped.** `central_slope()` collected the index of `alpha = +h` into a variable named `lo` and the index of `alpha = −h` into one named `hi`, then returned `(L(−h) − L(+h)) / (2h)` — the **negative** of the central difference. | the **magnitudes were right** and the signs were exactly inverted; nothing about the output looked wrong | the Taylor check reported a **~200% disagreement on every source** when the two numbers actually agreed to **~0.2%** — a spectacular "physical inconsistency" that was one sign |
| **5** | **The reconciliation table mixed its own objectives.** E8's three arms were read on **two different functions**: E8a and E8c on **fineweb-EVAL**, but E8b (the momentum-only arm) on the **mix-weighted** loss. In the probe's short mode the only source *was* fineweb, so they coincided; the full run has three sources and they diverge. | every arm's number was individually correct and the table was still meaningless | a table whose entire purpose was to reconcile two measurements, quietly comparing a **mixture** against a **single source** — the very mistake it was written to expose, inside the write-up of the mistake |
| **6** | **The artefact carried an empty field.** `"checkpoints": {}` was initialised in the output dictionary and never filled. | nothing read it, so nothing complained; but the artefact and the write-up could be read as contradicting each other | an artefact that could be misread as *"no checkpoints were used"*, when three were |

Defect 1 is the dangerous one. A group that moved nothing reported **exactly
zero** — a number that looks like a clean, believable, *negative* result, and
it survived a whole run. The two proofs are standalone scripts so the finding
cannot be re-derived by hand:

- `runs/_diag_dk_tie_check.py` — sets `embed.weight[0,0] = 1.0`, loads it,
  and shows the value is the **original** one again (the unchanged
  `head.weight` was written over it).
- `runs/_diag_dk_names.py` — prints the **121** unique parameter names against
  the **129** checkpoint keys and names the 7 `blocks.*.mix.gamma` buffers.

**Two new gates now guard these defect classes:**

- `runs/_diag_dk_paramspace_check.py` — **8 checks, every one of which can
  fail**, including the negative control that proves the defect is still live
  in the model (a plain `load_state_dict` still voids the perturbation). Any new
  probe must pass it before its numbers may be used.
- `runs/_diag_dk_drift2_selftest.py` — **11 checks** on the corrected probe's
  pure functions, including a rising line, a falling line, a curved
  function, a **reversed** alpha grid, and a missing-grid-point case. The
  sign test was **verified by reintroducing the bug**: with Defect 4 restored
  the self-test reports **4 FAILED** and exits non-zero. A gate that has
  never failed is not known to work.

**And there is one command for the whole record.**

```
python runs\verify_all.py
```

It runs the probe's gates, checks that this document matches its artefact,
checks **every quoted number** against the artefact with its own independent
formatting, checks that the artefact is a **full** run and not the short
mode, checks that the falsified hypotheses are still withdrawn in place,
checks that the probe is reading the **published** corpus, and prints **one
table with one verdict**. It is read-only. It has its own proof that it can
report a failure (`python runs\verify_all.py --self-test`).

*A family member — or a successor picking this up cold — must be able to
check the record with one command, and must not have to guess which of the
sixty scripts to run.*

**And the numbers in this document are not typed.** Every table in §3.5 is
**generated from the artefact** by `runs/_render_drift2_table.py`, which reads
`runs/dk_drift2.json` and writes the marked regions of this file. Running it
with `--check` reports whether this document still matches its artefact.
This is the direct answer to a failure that happened in this very project:
the quick run's ratio and the first run's R² values were once quoted side by
side, both true, from different runs.

### What the corrected probe found

<!-- MEASUREMENT-TABLE:BEGIN -->
**D0 — the probe against each checkpoint's own embedded loss.**

| checkpoint | probe (mix-weighted) | embedded | gap |
|---|---|---|---|
| step 1000 | 6.4225 | 6.1354 | +0.2871 |
| step 1250 | 6.6255 | 6.6021 | +0.0234 |
| step 1500 | 6.7999 | 6.6737 | +0.1263 |

The probe reads the **published** corpus, so the gaps are the probe's own error, not a mismatch of artefacts.

**D1 — the loss along the drift chord `d` (‖d‖ = 15.8598).**

- the curve is an **ascent** from the base: the full rise at α = 1 is **+0.3273 nats**
- the **quadratic** fit beats the linear fit: R² 0.9956 vs 0.6525
- curvature 2a = **0.6954** (positive ⇒ **curved**, not flat)
- the vertex is at α = **−0.1088**

**D5 — the Taylor check, per source, like for like.**

| source | grad·d | local slope dL/dα | rel. disagreement | verdict |
|---|---|---|---|---|
| drills-EVAL | −0.0869 | −0.0872 | 0.003 | **PASS** |
| fineweb-EVAL | +0.2579 | +0.2575 | 0.002 | **PASS** |
| python-EVAL | −0.1062 | −0.1070 | 0.007 | **PASS** |

Each source's **own** gradient is compared with **that source's own** local slope. The v1 probe compared one source's gradient with a mix-weighted curve and called the disagreement a physics failure; it was an objective mismatch.

**D2 — which parameter group carries the rise.**

| group | rise at α = 1 (nats) | share of the full rise |
|---|---|---|
| `embed(tied head)` | +0.2771 | 84.7% |
| `retention` | +0.2130 | 65.1% |
| `attn` | +0.0615 | 18.8% |
| `mlp` | +0.3158 | 96.5% |
| `norms` | +0.0048 | 1.5% |

These are **counterfactuals, not a partition** — each row is the rise when *only* that group is moved, so the rows do not sum to 100%. The tied embedding/head is counted **once**.

**D3 — THE CONTROL: random directions of the same length.**

| direction | rise at α = 1 (nats) |
|---|---|
| the drift chord `d` | +0.3273 |
| random, same length (mean of 3) | +0.0735 |

**ratio = 4.455×.** The drift direction is **STEEPER** than a random direction of identical norm. This is the cell that killed the hypothesis.

**D4 — is the gradient noise? (pairwise cosine across independent real batches)**

| checkpoint | mean pairwise cosine | signal fraction | mean ‖g‖ |
|---|---|---|---|
| step 1000 | +0.5317 | 0.7590 | 9.8467 |
| step 1250 | +0.5933 | 0.7975 | 13.1777 |
| step 1500 | +0.6039 | 0.8048 | 16.0442 |

**E7 — where the optimiser's update direction comes from.**

| checkpoint | lr | ‖Adam update‖ | ‖real step‖ | cos(update, chord) | cos(grad, chord) | cos(update, grad) |
|---|---|---|---|---|---|---|
| step 1000 | 3.00e-05 | 2547.439 | 7.642e-02 | +0.5480 | +0.0028 | +0.0102 |
| step 1250 | 3.00e-05 | 2522.754 | 7.567e-02 | +0.7564 | +0.0025 | +0.0342 |
| step 1500 | 3.00e-05 | 2353.950 | 7.061e-02 | +0.7769 | +0.0029 | +0.0281 |

The moment ratio is `|m̂|/(√v̂+ε)` — a direct measure of the gradient's per-coordinate **sign consistency**:

| checkpoint | moment ratio mean | median | p99 | max |
|---|---|---|---|---|
| step 1000 | 0.1820 | 0.1246 | 0.8321 | 1.5756 |
| step 1250 | 0.1834 | 0.1294 | 0.7859 | 1.4618 |
| step 1500 | 0.1674 | 0.1123 | 0.7464 | 1.4194 |

**The regime matters.** The real step is 7.64e-02 in norm, while the unit-normalised Adam update has norm 2547. Measuring at α = 1 on a unit-normalised vector would be a step about 33,337× too large, and it changes the answer's sign.

**E7 at the real step scale — on BOTH objectives, each named.** The first full run measured the momentum arm on the mix-weighted loss while the E8 arms were read on fineweb-EVAL, so the reconciliation table was comparing two different functions. Every arm now names its objective.

| checkpoint | objective | loss before | after one real step | rise | random control | gradient-direction control |
|---|---|---|---|---|---|---|
| step 1000 | mix-weighted over the scan sources | 6.2048 | 6.2108 | +0.005984 | −0.000042 | −0.084489 |
| step 1000 | **fineweb-EVAL only** (the objective E8a/E8c use) | 7.5253 | 7.5395 | **+0.014150** | — | — |
| step 1250 | mix-weighted over the scan sources | 6.4898 | 6.5356 | +0.045755 | −0.000089 | −0.143730 |
| step 1250 | **fineweb-EVAL only** (the objective E8a/E8c use) | 7.8721 | 7.8939 | **+0.021740** | — | — |
| step 1500 | mix-weighted over the scan sources | 6.8171 | 6.8387 | +0.021545 | −0.000197 | −0.192165 |
| step 1500 | **fineweb-EVAL only** (the objective E8a/E8c use) | 8.2287 | 8.2467 | **+0.018007** | — | — |

The optimiser's own update points **along** the drift; the current gradient is essentially **orthogonal** to it.

**E8 — the reconciliation.** All three arms are read on the **same** objective (`fineweb-EVAL`).

| arm | what it is | step 1000 | step 1250 | step 1500 |
|---|---|---|---|---|
| **E8a** | the census's step, reproduced **exactly** (fresh gradient + stored momentum) | −0.0388 | −0.0527 | −0.0632 |
| **E8b** | the **momentum-only** step | +0.0142 | +0.0217 | +0.0180 |
| **E8c** | a **fresh-gradient-only** step (momentum wiped) | −0.0499 | −0.0668 | −0.0712 |

E8a reproduces the earlier census to four decimals, so the two measurements were never in conflict: **the fresh gradient points downhill, the momentum points uphill, and the observed drift is their near-cancellation.** The arms do not sum (the momentum and the gradient interact through the `v` channel, and E8c is a *different step length*).

**The trainer's exact next step** (`runs/_diag_dk_nextstep.py`).

**V1a — the data order, checked structurally:** two independent reconstructions of the trainer's windows **AGREE** on all 6 per-source start offsets (`runs/dk_window.json`). This costs no compute and it is the check that the whole probe rests on: if the replay were not the trainer's data, nothing below could be believed.

Replay validation: the reconstruction reproduces the checkpoint's own embedded loss to **−0.0294 nats** (**PASS**), from 25 of the trainer's 100 micro-batches. The sample's standard error is **0.1471**, so the gap is **-0.20 standard errors**. If it had failed, nothing else in that probe could be believed.

| checkpoint | arm | fineweb-EVAL | drills-EVAL |
|---|---|---|---|
| step 1000 | the trainer's **exact** next step | −0.0394 | −0.0052 |
| step 1000 | the `lr = 0` control | +0.0000 | +0.0000 |
| step 1000 | momentum wiped | −0.0514 | −0.0057 |
| step 1000 | the census's fixed batch | −0.0388 | −0.0023 |
| step 1250 | the trainer's **exact** next step | −0.0477 | −0.0069 |
| step 1250 | the `lr = 0` control | +0.0000 | +0.0000 |
| step 1250 | momentum wiped | −0.0621 | −0.0065 |
| step 1250 | the census's fixed batch | −0.0527 | −0.0027 |
| step 1500 | the trainer's **exact** next step | −0.0688 | −0.0364 |
| step 1500 | the `lr = 0` control | +0.0000 | +0.0000 |
| step 1500 | momentum wiped | −0.0790 | −0.0171 |
| step 1500 | the census's fixed batch | −0.0632 | −0.0421 |

**V6 — the cross-artefact gate.** The comparison arm must REPRODUCE the other probe's census arm; if it did not, this probe's optimiser-state handling would be wrong and nothing it says could be believed — including the arm above.

| checkpoint | V5's delta | the other probe's E8a | |difference | verdict |
|---|---|---|---|---|
| step 1000 | −0.038770 | −0.038770 | 0.000000 | **PASS** |
| step 1250 | −0.052722 | −0.052722 | 0.000000 | **PASS** |
| step 1500 | −0.063224 | −0.063224 | 0.000000 | **PASS** |

*(the corrected probe's full output is `runs/dk_drift2.json`; the defect-free parameter-space gate is `runs/_diag_dk_paramspace_check.py`)*
<!-- MEASUREMENT-TABLE:END -->

### The preregistered verdict

<!-- VERDICT-TABLE:BEGIN -->
| | prediction | verdict |
|---|---|---|
| **P1** | the drift direction is an **ascent** direction — the model is already past the bottom along its own recent motion | **PASS** — the full rise at α = 1 is +0.3273 nats |
| **P2** | the surface along it is **curved** (positive quadratic curvature), not merely tilted | **PASS** — curvature 2a = 0.6954, quadratic R² 0.9956 vs linear 0.6525 |
| **P3** | the optimiser does **not** systematically push along that direction (\|cos\| < 0.5) | **FAIL** — it points +0.55 → +0.78 along it, while the current gradient is +0.0025 → +0.0029 |
| **P4** | the gradient is **noise-dominated** (mean pairwise cosine < 0.3) | **FAIL** — the cosine is +0.53 → +0.60 and the signal fraction 0.76 → 0.80. The gradient is *consistent*, not noisy |
| **P5** | the ascent is **not** carried by one parameter group (no group exceeds 90% of the full rise) | **FAIL** — the largest is `mlp` at 96.5% |
<!-- VERDICT-TABLE:END -->

**The "flat direction" hypothesis is FALSIFIED by its own control cell.**
<!-- CONTROL-VERDICT:BEGIN -->
The drift direction raises the loss **4.455× more** than random directions of the **same length** (+0.3273 nats against a random mean of +0.0735), and the surface along it is **curved** (quadratic R² 0.9956 against linear 0.6525). The drift direction is **STEEPER**, not flatter.
<!-- CONTROL-VERDICT:END -->
The prediction in §5.1 is withdrawn in place.

### The reconciliation (E8) — two measurements that appeared to contradict

Three measurements did not fit together:

<!-- CONTRADICTION-LIST:BEGIN -->
1. the trajectory's loss **rises** (the checkpoints' own embedded training loss 6.1354 → 6.6021 → 6.6737; the probe's mix-weighted loss 6.4225 → 6.6255 → 6.7999);
2. the census's C4 said one real AdamW step from each checkpoint **lowers** the held-out loss (0.0388 / 0.0527 / 0.0632 nats);
3. the optimiser's own stored momentum update, at the same scale, **raises** it (0.0142 / 0.0217 / 0.0180).
<!-- CONTRADICTION-LIST:END -->

<!-- CONTRADICTION-NOTE:BEGIN -->
(2) and (3) cannot both describe the same trajectory: if every step really lowered the loss by ~0.05 nats, 250 steps would lower it by ~13 nats — while the trajectory's loss **rose**.
<!-- CONTRADICTION-NOTE:END -->

**That contradiction was resolved by a third measurement, not by argument.**
The census's step included a **fresh gradient** (it back-propagated a training
batch and called `opt.step()`); the other measurement isolates the **stored
momentum alone**. Three arms, all in the corrected probe:

<!-- E8-TABLE:BEGIN -->
**All three arms are read on the SAME objective** (`fineweb-EVAL`) — that is the whole point of this table, and it is recorded in the artefact, not assumed.

| arm | what it is | step 1000 | step 1250 | step 1500 |
|---|---|---|---|---|
| **E8a** | the census's step, reproduced **exactly** (fresh gradient + stored momentum, real `opt.step()`) | **−0.0388** | **−0.0527** | **−0.0632** |
| **E8b** | the **momentum-only** step (the stored `exp_avg`/`exp_avg_sq`, reconstructed) | **+0.0142** | **+0.0217** | **+0.0180** |
| **E8c** | a **fresh-gradient-only** step (the stored momentum wiped, the same fresh gradient applied) | **−0.0499** | **−0.0668** | **−0.0712** |
<!-- E8-TABLE:END -->

E8a reproduces the census to four decimals, so the two measurements were
never in conflict: **the fresh gradient points downhill, the momentum points
uphill, and the observed drift is their near-cancellation.** (The three arms
do not sum — the momentum and the gradient interact through the `v` channel,
and E8c is a *different step length*, not a share of E8a. Read E8a − E8b as
the marginal effect of adding the fresh gradient, which is the clean
decomposition.)

### The live lead: the momentum-versus-gradient direction gap

This is the most direct description of what the optimiser is doing, and it is
measured:

<!-- MOMENTUM-TABLE:BEGIN -->
| checkpoint | cos(optimiser's own Adam update, drift chord) | cos(current gradient, drift chord) |
|---|---|---|
| step 1000 | **+0.5480** | **+0.0028** |
| step 1250 | **+0.7564** | **+0.0025** |
| step 1500 | **+0.7769** | **+0.0029** |

| checkpoint | moment ratio mean | median | p99 | max |
|---|---|---|---|---|
| step 1000 | 0.1820 | 0.1246 | 0.8321 | 1.5756 |
| step 1250 | 0.1834 | 0.1294 | 0.7859 | 1.4618 |
| step 1500 | 0.1674 | 0.1123 | 0.7464 | 1.4194 |
<!-- MOMENTUM-TABLE:END -->

<!-- MOMENTUM-PROSE:BEGIN -->
The optimiser's own update points **along** the drift; the current gradient is essentially **orthogonal** to it. And the moment ratio `|m̂|/(√v̂+ε)` — a direct measure of the gradient's per-coordinate **sign consistency** — is only **0.17–0.18** on average (median 0.11–0.13, p99 0.75–0.83, max 1.42–1.58) at every checkpoint; the census (§3.4, C1) found **0.000% of coordinates above 10** at every checkpoint. Adam concentrates its update on the coordinates whose sign has been *consistent*; here that consistency is low, so the update is carried by a long-memory average that the current gradient does not endorse.

Note that this is **not** the same as "the gradient is noise" (P4, FAILED): the gradients on different real batches are highly *consistent in value* (pairwise cosine +0.53 → +0.60, signal fraction 0.76 → 0.80). It is their **per-coordinate sign pattern** that is unstable from step to step, and Adam's update is sign-like.
<!-- MOMENTUM-PROSE:END -->

### Was any of this measured on a batch the model had already trained on?

<!-- WINDOW:BEGIN -->
**Which bytes did the failed run actually train on?** The trainer's data policy is a per-source **random start offset** with a **contiguous walk** (`BudgetedCorpus`), so the question has a definite answer and it can be *computed* rather than guessed: rebuild the plan with the trainer's own `budget.plan()`, build the trainer's own `BudgetedCorpus` with seed 13, and replay it.

| source | start offset |
|---|---|
| drills | 190 |
| fineweb | 139,054,127 |
| instructions | 465 |
| python | 9,756,209 |
| stories | 91,815,920 |
| wikipedia | 91,973,770 |

**Were the probe's gradient batches already trained on?**

| batch | in the training window? | seen by step 1000 | 1250 | 1500 |
|---|---|---|---|---|
| fineweb@3000000 | no | fresh | fresh | fresh |
| fineweb@1000000 | no | fresh | fresh | fresh |
| fineweb@20000000 | no | fresh | fresh | fresh |
| fineweb@60000000 | no | fresh | fresh | fresh |
| wikipedia@5000000 | no | fresh | fresh | fresh |
| stories@30000000 | no | fresh | fresh | fresh |
| python@2000000 | no | fresh | fresh | fresh |

**Every gradient batch the probe family used was FRESH** — never trained on. The *"the probe measured a replayed batch"* explanation is therefore **falsified by measurement**, not merely unconsidered.

<!-- WINDOW:END -->

### What is still open

Three candidates remain, and **no GPU run should be launched until one of
them is isolated**:

1. the **MLP's parameter drift** creating a curved valley (the MLP is the
   single largest carrier of the rise);
2. the **retention write/decay gate imbalance** (§3.4): the decay gate closes
   while the write gate opens, so the state accumulates mass the read no
   longer uses;
3. the **momentum-versus-gradient direction gap** above — the optimiser's
   update follows the drift while its current gradient is orthogonal to it.

---

## 3.6 The trainer's exact next step — the paradox, by reconstruction (2026-11-30)

### The paradox

Three measurements that do not obviously fit together:

- the trajectory's loss **rises** — the checkpoints' own embedded training
  loss and the held-out loss, both rendered in §3.5's tables;
- one real AdamW step from each checkpoint, using the census's **fixed**
  batch, **lowers** the held-out loss (E8a, in §3.5's table);
- the optimiser's own momentum update, at the same scale, **raises** it
  (E8b, in the same table).

If every step really lowered the held-out loss by the amount E8a reports,
the trajectory could not rise. So either the census's one-step test does
not describe the trajectory, or the trajectory's real steps are not the
steps the census measured.

### Why this is not a GPU question

The trainer's data policy is a per-source **random start offset** with a
**contiguous walk** (`BudgetedCorpus`), seeded. So the trainer's **exact**
next batch is *reconstructible* — not approximable. The probe:

- **replays** the trainer's own data order from the published shards;
- **captures** the four micro-batches of the real next optimiser step;
- **recomputes** that step with the checkpoint's own optimiser state, its
  own lr schedule and its own clipping;
- and **measures** the held-out loss before and after.

**0 GPU-hours.** The cost is CPU, and it was measured before it was spent
(`docs/MACHINE_LIMITS.md`).

### The checks, and what each one protects against

| check | what it is | what it protects against |
|---|---|---|
| **V1a** | two **independent** reconstructions of the trainer's per-source windows must agree **exactly** | the probe replaying something other than the trainer's data |
| **V1b** | the reconstruction must reproduce the checkpoint's **own embedded loss** | the replay being right about the *order* and wrong about the *content* |
| **V2** | the trainer's **exact** next step | — the arm under test |
| **V3** | the same gradient with `lr = 0` | a "control" that moves something when it must move nothing |
| **V4** | the same gradient with the stored momentum **wiped** | the momentum's contribution, separated from the gradient's |
| **V5** | the **census's** fixed batch, otherwise identical | the comparison that makes V2 interpretable |
| **V6** | V5 must **reproduce E8a** from `runs/dk_drift2.json` to within the tolerance the artefact records (0.01 nats) | this probe's optimiser-state handling being wrong — in which case **nothing it says may be believed, including V2** |

**V2 and V5 differ in exactly ONE thing: which batch the trainer actually
saw.** Both use the same checkpoint, the same optimiser state, the same
schedule, the same clipping and the same evaluation. That is what makes the
pair a *test* rather than a comparison.

### Three amendments, and one defect found by reading

- **A1** — V2, V3 and V4 each recomputed the trainer's gradient from
  scratch, when the three arms differ only in what they do with the *same*
  gradient. The gradient is now computed **once** and reused.
- **A2** — the forward now runs **one sequence at a time**. Measured: the
  peak commit charge falls by 5.3× and the wall clock falls by about 2%
  (`docs/MACHINE_LIMITS.md`). The mathematics is unchanged — a mean over
  equal-length sequences is the mean of the per-sequence means.
- **A3** — V1's hundred micro-batches cost more CPU than the entire rest
  of the probe, for one number. It is now computed from an evenly-spaced
  **sample** of 25 of them, and the artefact records the sample's
  **standard error**, so the comparison is a z-score rather than a loose
  tolerance. The claim is narrowed to match: *the replay reproduces the
  trainer's loss scale*, not *the trainer's exact 100-micro-batch mean*.
- **Defect 7 (found by reading, before any arm ran)** — `EVAL_BATCH` was
  1,000,000 while its own comment said 3M, and drift2's E8a — the arm V5
  exists to reproduce — uses 3,000,000. V5 would have used a *different*
  batch from the one it is supposed to reproduce, and the sentence "V2 and
  V5 differ in exactly one thing" would have been **false**. The constant
  now matches the comment, and V6 would have caught it anyway.
- **Defect 8 and Defect 9 (found by the V6 gate, on the first full run)** —
  the saved optimiser state was **aliased** rather than copied, and one
  gradient was computed on the model a previous arm had left behind. Both
  are written up in full below. The gate fired; that is what it is for.

### The interpretation rules, REGISTERED BEFORE THE ARMS RAN

Written down before the arms produced a number, so that the conclusion
cannot be edited into the result afterwards. They are also **code**
(`runs/_render_drift2_table.py`), so the verdict is computed from the
artefact rather than typed into the text.

| if | then | what it means |
|---|---|---|
| **Case A** | V2 is **downhill** at every checkpoint, like V5 | the **data policy is exonerated**: the batches the trainer actually consumed behave like the census's fixed batch, so the rise must come from the **accumulation** over many steps — the momentum and the curvature of §3.5 |
| **Case B** | V2 is **uphill** at every checkpoint while V5 is downhill | the trainer's **own data batches are harmful** and the data policy is implicated: same optimiser state, same step, different batch, opposite sign |
| **Case C** | V2 moves the held-out loss by less than 0.01 nats at every checkpoint | the step is **neutral**: whatever raises the loss is not the step's immediate effect on this batch |
| **Case D** | anything else — the signs disagree between checkpoints or between arms | **MIXED. No mechanism is claimed.** Reporting a mechanism here would be reading a story into an inconsistency |

### The result

<!-- NEXTSTEP-VERDICT:BEGIN -->
**Case A - the trainer's own next step LOWERS the held-out loss, exactly as the census's batch does.**

| checkpoint | V2 the trainer's own step | V4 momentum wiped | V5 the census's batch | V6 cross-artefact gate |
|---|---|---|---|---|
| step 1000 | −0.0394 | −0.0514 | −0.0388 | **PASS** |
| step 1250 | −0.0477 | −0.0621 | −0.0527 | **PASS** |
| step 1500 | −0.0688 | −0.0790 | −0.0632 | **PASS** |

*the deltas are the change in the held-out fineweb loss caused by one optimiser step; negative means the step LOWERS the loss. The neutral threshold is 0.01 nats.*

The data policy is **EXONERATED**: the batches the trainer actually consumed behave like the census's fixed batch. The rising trajectory therefore cannot be explained by the data; it must come from the **accumulation** over many steps - the momentum and the curvature, which is what §3.5 measured directly.

**Supporting evidence.** The trainer's own step is *less* downhill than the census's batch at 1 of 3 checkpoints, so the batches themselves are not the problem - the *carry-over* from the previous steps is.

Wiping the stored momentum makes the step **more downhill** than the trainer's real step at 3 of 3 checkpoints. That is the momentum-vs-gradient direction gap of §3.5, seen here as the reason a single step still helps less than the gradient alone would.

*The classification is `A`, computed from the artefact by `runs/_render_drift2_table.py` against rules registered before the arms ran; it is not a judgement typed into the text.*
<!-- NEXTSTEP-VERDICT:END -->

### What each case means for the paradox

The paradox is that the trajectory's loss **rises** while a single step
**lowers** it. Note carefully: the paradox is not *resolved* by showing
that a step lowers the loss. It is **sharpened**, because the two facts
cannot be added:

> A local improvement measured at one point on a path does **not** sum over
> the path. §3.5 measured that the surface along the drift is **curved**,
> not flat, and that the optimiser's update points **along the drift**
> (cosine rising across the checkpoints) while the current gradient is
> **orthogonal** to it (cosine ≈ 0). So the "downhill" direction *rotates*
> as the trajectory advances, and the momentum carries the **stale**
> direction forward.

That is why the two facts cannot be reconciled by adding them up, and why
the per-step benefit measured at checkpoint S is a **local** quantity whose
benefit must decay as the path advances.

- **Case A** therefore does not say "the rise is a sum of downhill steps".
  It says: **the data is exonerated**, every individual step is locally
  downhill, and the rise is an **accumulation** effect on a curved
  surface — with the momentum carrying the stale direction. The arms that
  discriminate this are **V4** (momentum wiped) and §3.5's E7/E8.
- **Case B** would say the opposite: the trainer's own batches are harmful
  and the data policy is implicated. It is the only case in which the
  *data* is the answer, and the corpus's independent verification (40 leak
  probes, 12/12 shards byte-identical) makes it the least likely of the
  three.
- **Case C** would say the step is neutral on the held-out loss, which
  would move the explanation away from the optimiser's immediate effect
  entirely — towards what accumulates *inside* the model (the retention
  write/decay gate imbalance of §3.4).
- **Case D** would mean the arms disagree, and **no mechanism would be
  claimed**.

The probe does not distinguish between these mechanisms on its own — it
distinguishes between the four *outcomes*, and the interpretation table
above was fixed before the arms ran.

### DEFECT 8 and DEFECT 9 — the next-step probe's FIRST run failed its own gate
**This is the most instructive failure in the project, because it was caught
by a control rather than by an argument, and because the defect was in the
measurement rather than in the model.**

The next-step probe's first full run finished cleanly: every arm computed,
no exception, and the artefact written. And its **V6 cross-artefact gate
FAILED at all three checkpoints** — the arm that was supposed to reproduce
the other probe's census arm did not:

| checkpoint | V5's delta | the other probe's E8a | difference |
|---|---|---|---|
| step 1000 | −0.079244 | −0.038770 | 0.040474 |
| step 1250 | −0.101293 | −0.052722 | 0.048570 |
| step 1500 | −0.115752 | −0.063224 | 0.052528 |

The discrepancy was **consistent and about 2×**, which is the signature of a
systematic error rather than noise.

#### What the diagnosis found

The two probes were run **in the same process, against the same checkpoint,
with the same batch**, and the comparison was taken apart step by step
(`runs/_diag_dk_v6_gap.py`):

| quantity | drift2's path | the next-step probe's path | verdict |
|---|---|---|---|
| the two model loadings | — | max parameter difference **0.000e+00** | identical |
| the held-out loss before the step | 7.5253210067749023 | 7.5253210067749023 | identical |
| the gradient norm, before clipping | **5.3625302315** | **5.3625302315** | identical |
| the delta after the step | **−0.038770** | **−0.071285** | **DIFFERENT** |

The model was the same, the batch was the same, the gradient was the same —
and the step was different. That leaves exactly one suspect: the
**optimiser state**.

#### DEFECT 8 — the saved optimiser state is ALIASED, not copied

> `Optimizer.load_state_dict` keeps the saved state **tensors** as they are
> when no dtype or device conversion is needed, and `opt.step()` updates
> `exp_avg` and `exp_avg_sq` **in place**.

Measured (`runs/_diag_dk_optstate_alias.py`):

```
o1's exp_avg IS the saved tensor : True
o2's exp_avg IS o1's exp_avg     : True
the saved exp_avg changed after ONE opt.step()?   True   (1.58e-03)
the saved exp_avg changed with copy.deepcopy?    False  (0.00e+00)
```

So **every arm that loaded the same checkpoint's optimiser state advanced a
shared momentum**, and the arms stopped being independent. Worse, the
momentum-zeroed arm **zeroed the shared `exp_avg`** — destroying the
checkpoint's momentum for the arm that came after it.

In the next-step probe that meant:

| arm | state it actually used |
|---|---|
| V2 the trainer's step | **clean** — the first arm to load the state in that process |
| V3 the `lr = 0` control | the state V2 had already advanced (no parameter change, so its 0.0000 still holds) |
| V4 momentum wiped | V2's advanced state, and it **zeroed the shared `exp_avg`** |
| V5 the census's arm | V2's advanced state **with the momentum zeroed by V4** — about twice the step it was supposed to reproduce |

The same defect was in the **other** probe: its E8c arm inherited E8a's
advanced `exp_avg_sq`. E8a itself was unaffected — it is the first step in
that process, which is exactly why it reproduced the earlier census to four
decimals, and that reproduction is the independent confirmation that E8a is
the correct value.

#### DEFECT 9 — a gradient computed on the model the previous arm left behind

In the same probe, the census's gradient was computed **after** the
momentum-zeroed arm had stepped the model, so it was the gradient at the
*stepped* weights rather than at the checkpoint's. Fixed by reloading the
base state before every gradient.

#### The fix, and the cheap test that proved it

Both probes now `copy.deepcopy` the saved optimiser state before loading
it. The cheap test — **one arm, one checkpoint, about a minute** — is
`runs/_diag_dk_v5_repro_check.py`:

| quantity | value |
|---|---|
| the corrected V5's delta | **−0.038770** |
| the other probe's E8a | **−0.038770** |
| the difference | **0.000000** (tolerance 0.01) |
| the checkpoint's saved state after the arm | **unchanged** (fingerprint identical) |

#### The lesson, and it is the transferable one

> **A defect shared by two probes cannot be found by either probe's own
> arithmetic.** Every check *inside* the next-step probe agreed with itself:
> the replay reproduced the checkpoint's loss, the control moved exactly
> nothing, the arms were internally consistent. Only the check that compared
> the probe with an **independent** measurement could see that both were
> wrong in the same way.
>
> And the corollary: **a control that fires is worth more than a run that
> passes.** This failure cost about an hour of CPU and it was *free*,
> because the gate had been registered in advance and it fired. Had the two
> probes agreed, the same defect would have gone unnoticed — and it would
> have been shipped into a published number.

The artefact of the failed run is **preserved**, not deleted:
`runs/dk_nextstep_v1_defect8.json` (with its STATUS and DEFECT block) and
`runs/_nextstep_v1_defect8.log`.

---

## 3.7 Which group's momentum carries the trajectory? (REGISTERED 2026-11-30)

### The question, and why it is the next one

Case A settled the *data*. §3.5 settled the *geometry*. What is left is the
**carrier**.

The chain of measurements so far:

| what | measurement | conclusion |
|---|---|---|
| the fresh gradient | E8c, E8a | points **downhill** |
| the stored momentum | E8b | points **uphill** (+0.014 / +0.022 / +0.018 nats) |
| the optimiser's own update | E7 | points **along the drift** (cosine +0.55 → +0.78) while the current gradient is **orthogonal** to it (cosine ≈ +0.003) |
| the next-step probe | V4 | **wiping** the momentum makes the step **more downhill** at 3/3 checkpoints |
| the loss surface along the drift | §3.5 | **curved**, not flat (quadratic R² 0.9956 vs linear 0.6525) |

So the momentum is the thing that carries the trajectory, and it carries it
**uphill**. §3.5 also measured a parameter-space decomposition of the
**drift chord** (the MLP 96.5%, the tied embed/head 84.7%). But the chord is
not what moves the model — the **momentum update** is. The carrier question
has therefore never actually been asked.

### The design

At each of the three checkpoints, read the checkpoint's **own** stored
optimiser state (`m`, `v`), form the bias-corrected update
`upd = −m̂/(√v̂+ε)`, and form the displacement one optimiser step would make:
`δ = lr·upd + (−lr·wd·p)`.

| arm | the displacement | what it isolates |
|---|---|---|
| **A0** | the **weight-decay term only**, no momentum anywhere | the baseline |
| **AALL** | the **full** momentum-only displacement (all six groups) | the total momentum effect |
| **A_g** | only **group g's** momentum, plus the weight decay everywhere | group g's momentum effect |
| **AGRAD** | the full real optimiser step (fresh gradient + momentum) | the comparability check against E8a |

The six groups are the ones §3.5 already uses: `embed(tied head)`,
`retention`, `attn`, `mlp`, `norms`, `other`.

**The group displacements are disjoint coordinate sets**, so the total
displacement is *exactly* the sum of the six group displacements in
parameter space. The only reason the losses do not add up is the **curvature**
of the surface — which makes the completeness check (G3) a **measurement of
the curvature at the real step scale**, not a nuisance.

**Measurements** (all on `fineweb-EVAL`, the same objective E8a/E8b/E8c use):

- `total_momentum_rise` = loss(AALL) − loss(A0)
- `group_g_rise` = loss(A_g) − loss(A0)
- `share_g` = `group_g_rise` / `total_momentum_rise`

### The gates

| gate | what it requires | what it protects against |
|---|---|---|
| **G1** | AALL's rise reproduces E8b's recorded `real_step_rise` to within **0.005** nats | this probe computing a different quantity from the one E8b measured |
| **G2** | AGRAD reproduces E8a's recorded delta to within **0.01** nats | the same **cross-artefact** gate that caught Defect 8 — if this probe cannot reproduce the other probe's arm, nothing it says may be believed |
| **G3** | Σ_g `group_g_rise` equals `total_momentum_rise` to within **0.005** nats | the decomposition being **incomplete** because the surface is curved. **If it fails, no partition is claimed** |
| **G4** | A0 moves the loss by less than **0.001** nats | the baseline being wrong — weight decay alone must be negligible |

### The interpretation, REGISTERED BEFORE THE ARMS RAN

| if | then | what it means |
|---|---|---|
| **CARRIER** | some group has `share_g ≥ 0.60` **and** `group_g_rise > 0` **and** G3 passes | that group **is the carrier** of the uphill momentum, and is named |
| **DIFFUSE** | G3 passes but no group reaches 0.60 | the momentum's uphill effect is **spread across groups**; there is **no single carrier**, and the mechanism is systemic |
| **INCOMPLETE** | G3 fails | **no partition is claimed.** The per-group numbers are reported as measurements, and the size of the discrepancy is reported as a **curvature measurement at the real step scale** |
| **INVERTED** | the largest single group's momentum is downhill or neutral | the uphill effect is **not attributable to any group** by this decomposition; report and stop |

**Cost: 0 GPU-hours.** Each arm is one forward pass over 1,024 held-out
tokens, so the whole probe costs minutes of laptop CPU.

### What this probe does NOT establish

Even a clean `CARRIER` verdict says **which parameters' momentum is carrying
the trajectory uphill** — not *why the loss rises*. The retention
write/decay gate imbalance (§3.4) could still be the functional cause by a
route this decomposition does not see. The honest claim is: **the carrier is
identified and the mechanism is narrowed**, not that the mechanism is known.

### AMENDMENT C1 (2026-11-30, **DISCLOSED**) — the rule was ambiguous about *which checkpoints*

The registered `CARRIER` condition says *"some group has `share_g ≥ 0.60`
and `group_g_rise > 0` and G3 passes"*. It does not say **at which
checkpoints** the share must be reached, and that matters: one group reaches
60% at the last checkpoint and not at the first two.

**The arms had already run when this was noticed.** That is disclosed here
rather than hidden, because the choice of reading can change the *label* of
the verdict, and the point of a preregistration is that the choice is not
made after seeing the data.

**The reading used is the stricter one:** the threshold must be met **at
every checkpoint**. That is the reading consistent with the rest of this
record — Case A's condition says "at every checkpoint" explicitly, the V6
gate must pass at all three, and the front door requires the next-step
artefact to be gated at all three.

**The ambiguity does not change the practical conclusion.** Under either
reading the **leading group is the same one**, because it leads at every
checkpoint; only the label changes (`DIFFUSE` under the strict reading,
`CARRIER` under the lenient one). The per-checkpoint shares are printed in
full below so that a reader can apply the other reading themselves.

### The result

<!-- CARRIER-TABLE:BEGIN -->
| checkpoint | group | parameters | the group's momentum rise | share of the total |
|---|---|---|---|---|
| step 1000 | `embed(tied head)` | 1 | +0.001073 | 7.6% |
| step 1000 | `retention` **←leader** | 63 | +0.006106 | 43.1% |
| step 1000 | `attn` | 20 | +0.000793 | 5.6% |
| step 1000 | `mlp` | 24 | +0.002946 | 20.8% |
| step 1000 | `norms` | 13 | +0.000021 | 0.1% |
| step 1250 | `embed(tied head)` | 1 | +0.001191 | 5.5% |
| step 1250 | `retention` **←leader** | 63 | +0.010513 | 48.4% |
| step 1250 | `attn` | 20 | +0.002311 | 10.6% |
| step 1250 | `mlp` | 24 | +0.005747 | 26.4% |
| step 1250 | `norms` | 13 | +0.000037 | 0.2% |
| step 1500 | `embed(tied head)` | 1 | +0.001146 | 6.4% |
| step 1500 | `retention` **←leader** | 63 | +0.010900 | 60.6% |
| step 1500 | `attn` | 20 | +0.001522 | 8.5% |
| step 1500 | `mlp` | 24 | +0.002861 | 15.9% |
| step 1500 | `norms` | 13 | +0.000040 | 0.2% |

| checkpoint | the TOTAL momentum rise | the sum of the group rises | the completeness gap |
|---|---|---|---|
| step 1000 | +0.014155 | +0.010940 | −0.003216 |
| step 1250 | +0.021737 | +0.019799 | −0.001938 |
| step 1500 | +0.017999 | +0.016470 | −0.001529 |

*The rises are the change in the held-out fineweb loss caused by that group's stored momentum alone, at the real step scale. Positive means the momentum points UPHILL. The group displacements are disjoint coordinate sets, so the total displacement is exactly their sum in parameter space — the gap is therefore a measurement of the surface's CURVATURE at the real step scale.*
<!-- CARRIER-TABLE:END -->

<!-- CARRIER-VERDICT:BEGIN -->
**DIFFUSE — no single group reaches the registered 60% share at every checkpoint.**

| checkpoint | `attn` | `embed(tied head)` | `mlp` | `norms` | `retention` | the leader |
|---|---|---|---|---|---|---|
| step 1000 | 5.6% | 7.6% | 20.8% | 0.1% | 43.1% | `retention` |
| step 1250 | 10.6% | 5.5% | 26.4% | 0.2% | 48.4% | `retention` |
| step 1500 | 8.5% | 6.4% | 15.9% | 0.2% | 60.6% | `retention` |

**retention** leads at every checkpoint (43.1%, 48.4%, 60.6%), and its absolute contribution GROWS (+0.006106, +0.010513, +0.010900) while the total also grows (+0.014155, +0.021737, +0.017999). It is the leading candidate, and the registered threshold was not met at every checkpoint. The effect is **spread across groups**: the largest contributor does not reach the registered share everywhere, so the momentum's uphill effect is **not attributable to one group**.

*The classification is `DIFFUSE`, computed from the artefact by `runs/_render_drift2_table.py` against rules registered before the arms ran; it is not a judgement typed into the text. The registered share is 60% and the reading used is the stricter one (the threshold must be met at every checkpoint), which is disclosed in the amendment below.*
<!-- CARRIER-VERDICT:END -->

<!-- CARRIER-PROSE:BEGIN -->
### The two decompositions, side by side

| group | the CHORD: counterfactual ratio (θ(1250)→θ(1500), mix-weighted, α = 1) | the MOMENTUM: share of the uphill effect, step 1000 | step 1250 | step 1500 |
|---|---|---|---|---|
| `retention` | 65.1% | 43.1% | 48.4% | 60.6% |
| `mlp` | 96.5% | 20.8% | 26.4% | 15.9% |
| `attn` | 18.8% | 5.6% | 10.6% | 8.5% |
| `embed(tied head)` | 84.7% | 7.6% | 5.5% | 6.4% |
| `norms` | 1.5% | 0.1% | 0.2% | 0.2% |

**They are not the same measurement, and the difference is not a contradiction.**

| | the CHORD decomposition (§3.5) | the MOMENTUM decomposition (this probe) |
|---|---|---|
| the question it answers | *where did the parameters actually move?* | *which group's stored momentum points uphill right now?* |
| the displacement | the **full 250-step chord** θ(1500) − θ(1250) | **one optimiser step's** momentum term, at the real step scale |
| the base point | step 1250 only | all three checkpoints |
| the objective | the **mix-weighted** loss | the **fineweb-EVAL** loss (the same one E8a/E8b/E8c use) |
| what the per-group number is | a **counterfactual** — "how much does this group alone account for"; the rows do **not** sum to 100% and must never be read as a partition | a **partition** — the group displacements are disjoint coordinate sets, so the rows sum to the total up to a measured curvature gap |

**The reading.** The chord says the parameters' *movement* is dominated by `mlp`; the momentum says the optimiser's *uphill component* is led by **`retention`**.

That is coherent, not contradictory: a group's parameters can carry most of the **beneficial, gradient-driven** movement while a different group's **momentum** carries the part that points uphill. The divergence is a property of the **momentum-versus-gradient direction gap**, so the decomposition that speaks to it is the momentum one.

**What this does NOT establish.** It does not show that the retention group's momentum is uphill *because* of the retention write/decay gate imbalance (§3.4), nor that the MLP is innocent. It says the two decompositions answer different questions, and that **the momentum decomposition is the relevant one for the divergence.**
<!-- CARRIER-PROSE:END -->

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
| 1 | Is the divergence caused by the learning rate, the architecture, or both? | **REOPENED (2026-11-30).** It was marked ANSWERED on 2026-11-29 and that answer was **wrong**: the 5,444-step re-run at LR 3e-5 **diverged** (G0l at step 1530). What is now established is that **lowering the LR delays the onset and does not remove it** (minimum at step 130-140 at 3e-4, at step 570 at 3e-5). The optimizer's step size is ruled out (§3.4: the Adam update ratio is bounded and shrinking). **The mechanism is open.** See §3.2, §3.4, **§3.5** (the geometry test, run correctly: the "flat direction" hypothesis is **falsified by its own control cell**, and the live lead is the **momentum-versus-gradient direction gap** — the optimiser's own update points +0.55→+0.78 along the drift while the current gradient is orthogonal to it). |
| 2 | Is the retention state's unbounded magnitude the mechanism? | **NO — the strong form is DEAD and closed.** The first state measurement was taken on the drifted local corpus and was void. Re-run on the **published** corpus (§3.4): the state grows 2.7× but the largest value anywhere is **19.5** against the G5 bound of **200**. The G5 gate was scope-blind — it measured a **random-init model on random noise** — and all four scope cells pass. The live signal is the *gates*: the decay gate closes (0.463 → 0.295), the write gate opens (0.503 → 0.549), and `max|v|` grows 3.5×. |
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
> control** settles it.
<!-- RATIO-CLAIM:BEGIN -->
> The drift direction raises the loss **4.455× more** than random directions of the **same length** (+0.3273 nats against a random mean of +0.0735), and the surface along it is **curved** (quadratic R² 0.9956 against linear 0.6525). The drift direction is **STEEPER**, not flatter.
<!-- RATIO-CLAIM:END -->
> The prediction is therefore withdrawn in its original wording.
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
> corrected probe, and the **five** measurement defects that had to be fixed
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

### 5.2 VERDICT — the test was run, and the hypothesis it set out to test is DEAD

**Read §3.5 first.** The verdict in brief:

<!-- VERDICT-TABLE-5-2:BEGIN -->
| | prediction | verdict |
|---|---|---|
| **P1** | the drift direction is an **ascent** direction — the model is already past the bottom along its own recent motion | **PASS** — the full rise at α = 1 is +0.3273 nats |
| **P2** | the surface along it is **curved** (positive quadratic curvature), not merely tilted | **PASS** — curvature 2a = 0.6954, quadratic R² 0.9956 vs linear 0.6525 |
| **P3** | the optimiser does **not** systematically push along that direction (\|cos\| < 0.5) | **FAIL** — it points +0.55 → +0.78 along it, while the current gradient is +0.0025 → +0.0029 |
| **P4** | the gradient is **noise-dominated** (mean pairwise cosine < 0.3) | **FAIL** — the cosine is +0.53 → +0.60 and the signal fraction 0.76 → 0.80. The gradient is *consistent*, not noisy |
| **P5** | the ascent is **not** carried by one parameter group (no group exceeds 90% of the full rise) | **FAIL** — the largest is `mlp` at 96.5% |
<!-- VERDICT-TABLE-5-2:END -->

**The "flat direction" hypothesis is FALSIFIED by the random-direction control
that this section itself required.**
<!-- RATIO-CLAIM:BEGIN -->
The drift direction raises the loss **4.455× more** than random directions of the **same length** (+0.3273 nats against a random mean of +0.0735), and the surface along it is **curved** (quadratic R² 0.9956 against linear 0.6525). The drift direction is **STEEPER**, not flatter.
<!-- RATIO-CLAIM:END -->
The prediction in §5.1 is withdrawn in place.

Two of the three amendments above also have to be recorded honestly:

- The **Taylor check** in this section "failed" for a reason that was **not**
  a physical inconsistency: it compared a gradient on **one** source with a
  curve averaged over **several**. Like for like, the two agree to **0.2%**
  — but only *after* a second defect (a sign-flipped central difference) was
  found and fixed. Until then it reported a ~200% disagreement, which looked
  like physics and was one sign. See §3.5, Defects 3 and 4.
  The check now compares each source's own gradient with that source's own
  local slope.
- The `d` used here is the difference between two checkpoints **250 steps
  apart**, so it is the **sum of ~250 optimiser steps**. `cos(step, d)` is
  therefore confounded by construction, and the discriminating measurements are
  **P4** and the **random-direction control** — exactly as this section said
  before the run.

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
    > **⚠ WITHDRAWN IN PART (2026-11-30, §3.5).** Every *measurement* in this
    > rule stands; the **"flat direction"** inference does not. The mandatory
    > random-direction control settles it.
<!-- RATIO-CLAIM:BEGIN -->
    > The drift direction raises the loss **4.455× more** than random directions of the **same length** (+0.3273 nats against a random mean of +0.0735), and the surface along it is **curved** (quadratic R² 0.9956 against linear 0.6525). The drift direction is **STEEPER**, not flatter.
<!-- RATIO-CLAIM:END -->
    > The hypothesis was killed by its own control cell. Rules 14–18 replace it.
14. **A mechanism hypothesis needs a control cell.** A measurement with no
    control cannot tell *"this direction is special"* from *"every direction
    is like this"*. The "flat direction" reading was available from the very
    first geometry run — the curve rose; it was simply never compared with
    anything. A control cell is what turns a story into a test.
15. **A tied parameter can silently void a perturbation.** The output head and
    the embedding were **one tensor**; the checkpoint carried **both** keys;
    and `load_state_dict` wrote the unchanged second key over the perturbed
    first one. The group moved **nothing** and reported exactly **+0.0000**,
    which was read as a finding for a whole run. *A zero in a decomposition
    probe is more often a broken probe than an inert group.*
16. **Count parameters the way the model does, not the way the checkpoint
    does.** 121 unique tensors, 129 checkpoint keys. Every length, every
    cosine and the **control cell itself** were computed in a space where one
    tensor was counted twice.
17. **Compare like with like.** A gradient on one source against a curve on
    another source is not a Taylor check. The check "failed" only because it
    compared two different objectives; like for like the magnitudes agree to
    **better than 1% on every source** (0.16%, 0.29%, 0.71%). *A "FAILED"
    consistency check is sometimes an objective mismatch, and the two demand
    opposite responses.*
18. **State the regime of a measurement in the units the system operates in.**
    "The loss along the optimiser's update direction" was first taken at
    `alpha = 1` on a *unit-normalised* vector — a step of norm ~10, about
    **10,000×** the real one. At the real scale the same quantity changed sign
    and changed meaning.
19. **Reconcile a contradiction with a measurement, not with an argument.**
    Two results that cannot both be true (the census's step lowers the loss;
    the momentum update raises it) were resolved by a **third arm** that
    reproduced the first to four decimals and isolated the second. Re-running
    the earlier measurement *inside the new probe* is what turned a
    contradiction into a decomposition.
20. **Name the objective of every number, including the ones inside your own
    reconciliation table.** E8's three arms were read on **two different
    functions** — two on fineweb-EVAL, one on the mix-weighted loss. They
    coincided in the probe's short mode because the only source *was*
    fineweb; the full run has three sources and they diverge. The table whose
    entire purpose was to reconcile two measurements was mixing them — the
    exact mistake it was written to expose, inside the write-up of the
    mistake. *If two numbers are to be subtracted, they must be the same
    function, and that has to be checked, not assumed.*
21. **"The corrected probe" is not a state a project reaches once.** The
    corrected probe had **two more defects of its own**, both found by
    running it **in full** rather than in its short mode: a **sign-flipped
    central difference** (the magnitudes were right, the signs were exactly
    inverted, and it produced a spectacular "~200% physical inconsistency"
    where the two numbers actually agreed to **0.2%** on fineweb and to
    **better than 1%** on every source), and the mixed objectives above.
    Every probe needs **its own gate**, and the gate must be run against
    the probe *as it will actually be run*. A short mode that is convenient
    for iteration is also a mode that can **hide a defect**.
22. **A gate that has never failed is not known to work.** The sign test was
    verified by **reintroducing the bug**: with Defect 4 restored, the
    self-test reports **4 FAILED** and exits non-zero. A check that cannot
    fail is not a check; a check that has never been seen to fail is a check
    nobody has tested.
23. **Do not type a number that an artefact can produce.** Every table in
    §3.5 is **rendered** from `runs/dk_drift2.json` by
    `runs/_render_drift2_table.py`, and the renderer has a `--check` mode
    that reports whether the document still matches the artefact. The
    quick run's ratio and the first run's R² values were once quoted side
    by side — both true, from different runs — which is precisely the kind
    of quiet inconsistency this project keeps having to undo.
24. **A field you write is not a field you filled.** The artefact carried a
    `"checkpoints": {}` entry that was **initialised and never populated**,
    so it read as *"no checkpoints were used"* while the write-up quoted
    three. Nothing read it, so nothing complained. *An empty field in an
    artefact is a trap for the next reader, and the next reader is the
    person who has to decide whether to trust it.*
25. **An artefact must name the code that produced it.** The artefact now
    records the sha256 of the probe that wrote it. This project's own older
    rule — *"a log must name the version it certifies"* — applies to
    artefacts too, and it is what makes "this artefact was produced by the
    final version of the probe" a checkable statement rather than an
    assumption. *If the artefact cannot say which code made it, then the
    code on disk and the artefact have an unbreakable relationship.*
26. **The record needs one front door.** `runs/verify_all.py` runs the
    probe's gates, checks that the write-up matches its artefact, checks
    every quoted number against the artefact, checks that the artefact is a
    **full** run and not the short mode, and prints **one table with one
    verdict**. It is read-only. It has its own proof that it can report a
    failure (`--self-test`). *A family member (or a successor picking this
    up cold) must be able to check the record with one command, and must
    not have to guess which of the sixty scripts to run.*
27. **A defect shared by two probes cannot be found by either probe's own
    arithmetic.** Defect 8 — `Optimizer.load_state_dict` keeps the saved
    state **tensors** by reference when no dtype/device conversion is
    needed, and `opt.step()` updates `exp_avg`/`exp_avg_sq` **in place** —
    was present in *both* probes. Every check inside each probe agreed with
    itself: the replay reproduced the checkpoint's loss, the control moved
    exactly nothing, the arms were internally consistent. Only the check
    that compared the probe against an **independent** measurement could
    see that both were wrong in the same way. *An internal consistency check
    is not a correctness check.*
28. **A control that fires is worth more than a run that passes.** The V6
    gate failed at all three checkpoints and cost about an hour of CPU — and
    it was **free**, because the gate was registered in advance and it was
    allowed to say no. Had the two probes agreed, the same defect would have
    shipped into a published number. *Register the gate before the
    experiment, and let it say no.*
29. **Copy a saved state before you load it into something that will mutate
    it.** `copy.deepcopy` the checkpoint's optimiser state before every
    `load_state_dict`. The saved state is not a constant: loading it twice
    and stepping twice gives two different optimisers, and the second one
    starts from the first one's momentum.
30. **A gradient must be computed at the state it claims to describe.** The
    census's gradient was computed after another arm had stepped the model,
    so it was the gradient at the *stepped* weights. Reload the base state
    before every gradient, and be suspicious of any probe whose arms run in
    sequence and share a model object.
31. **Preserve the artefact of a failed run.** `runs/dk_nextstep_v1_defect8.json`
    and `runs/_nextstep_v1_defect8.log` are the evidence for Defect 8 and
    Defect 9, and the record of a gate that fired. *A failed run that is
    deleted teaches nothing and can be repeated by the next person.*
