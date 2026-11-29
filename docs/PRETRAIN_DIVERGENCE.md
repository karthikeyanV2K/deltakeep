# PRETRAIN DIVERGENCE — three arms, twelve GPU-hours, and nothing to show for it

**Date:** 2026-11-29
**Status:** diagnosed, guarded, root cause not yet established.
**Artifacts:** the three arms' session logs (`kaggle/_log_pretrain-*.json`),
the diagnosis scripts (`runs/_diag_dk_pretrain.py`,
`runs/_diag_dk_divergence.py`), the validator
(`runs/_validate_pretrain_kernel_fixes.py`, 34/34 PASS), and the archived
loss series in df_lite
(`data/fixtures/diverged_deltakeep_pretrain.json`).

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

This is a hypothesis with a clear prediction — **a lower learning rate should
fix it, or at least move the onset much later** — and it is being tested now
by a 800-step probe at LR 3e-5 (`karthikeyanv2k/dk-lrprobe`, pushed
2026-11-29). The probe publishes no checkpoint.

**It is also possible that the instability is in the optimizer/LR rather than
in the architecture.** The df_lite P4 run trained a standard 126M GPT at
**6e-4** — ten times higher than the point at which this run broke — and was
stable. So this is not "linear attention cannot be trained"; it is "this
configuration cannot be trained", and the two candidate causes have not yet
been separated.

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
| synthetic | flat/noisy, single spike, two spikes, descending, bad-from-start, warmup, dip-and-recover | 8/8 as specified |

`df_lite/scripts/test_detect_divergence.py` — **26/26 PASS**.
`runs/_validate_pretrain_kernel_fixes.py` — **34/34 PASS**, and it replays
the REAL series through the **exact class extracted from the generated
kernel** (by `ast.parse`, not a copy of it), so what is tested is what ships.

---

## 5. What is still open

| # | question | status |
|---|---|---|
| 1 | Is the divergence caused by the learning rate, the architecture, or both? | **probe running** (`dk-lrprobe`, LR 3e-5, 800 steps) |
| 2 | Is the retention state's unbounded magnitude the mechanism? | **not proven.** Needs a state-norm trace during training; the existing `check_real.py` G5 bound is measured on *untrained* weights, which is exactly where the problem does not show |
| 3 | Do the three arms need to be re-run? | **yes, once the configuration is known to train.** With G0l in place a failed attempt now costs ~13 minutes instead of 4 hours |
| 4 | Is `model/retention.py` the right mechanism for this project? | **open, and it is the biggest question in deltakeep.** The project's thesis is a different maths (gradient step on the state, `deltakeep/core/`); the retention layer is an approximation of it, and it does not train |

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
