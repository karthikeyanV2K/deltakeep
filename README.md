# DELTAKEEP — Selective-Retention Hybrid LM

**96M-param language model with O(1) inference state: streams 1M tokens in 0.72GB on a 6GB laptop
GPU, where the equal-size SDPA transformer OOMs at 52k.** Gated delta-rule retention (input-dependent
decay, chunkwise-parallel training) interleaved with sliding-window SDPA attention for exact recall.
Built and verified end-to-end on one RTX 3050 6GB.

```
FAIR FIGHT — equal 100M tokens, both 3050 steps, 96.1M vs 95.4M params
  quality (10k held-out ppl):  transformer 3.3  vs  DELTAKEEP 3.6   (transformer +8%)
  stream 1M tokens:            DELTAKEEP 0.08 KB/tok, flat, SURVIVED
                               transformer OOM @ 52,224 tokens     (19x reach)
  decode latency:              62.4 vs 64.3 tok/s (parity)
```

## This repository

Released under **CC0-1.0** (see `LICENSE`; the upstream corpora keep their own
terms — see `LICENSE-NOTES.md`).

| | |
|---|---|
| code, results, preregistrations, analysis | this repository |
| the six tokenized `corpus-v3-*` datasets | public on Kaggle (`karthikeyanv2k/corpus-v3-*`) |
| the publication gate | `scripts/publish_gate.py` |
| **the one-command record check** | **`python runs\verify_all.py`** |
| **what this laptop can and cannot do** | **`docs/MACHINE_LIMITS.md`** |
| the security record | `SECURITY.md` |
| the codebase analysis | `CODEBASE_ANALYSIS.md` |

**Everything here is published under a gate that can fail.** `scripts/publish_gate.py`
scans the tracked tree, the history, every other ref, and the remote; it also
carries a **negative control** (`--self-test`) that plants a fake credential and
asserts the scanner *finds* it. A gate that cannot be made to fail is not a gate,
so its PASS is meaningless without one.

```powershell
python scripts\publish_gate.py --self-test --remote
```

The public history was verified from the **outside** — an anonymous clone with
the git credential helper emptied, scanning every blob the server actually
serves (`runs/_verify_published_anonymous.py`). Details in `SECURITY.md`.

## Architecture

```
text → ByteLevel BPE 32k (u16) → embed 768 (tied head)
  → 9x SELECTIVE RETENTION (gated delta rule):
        S_t = a_t·S_{t-1} + b_t·k_t⊗v_t      (write: outer product)
        out_t = q_t·S_t                       (read)
        a_t = γ_h·sigmoid(gate(x_t))  input-dependent decay  [the "selective"]
        train: chunkwise-parallel C=128 | infer: O(1) step, state 12×64×64 fp32
     3x LOCAL ATTENTION w=512 + RoPE (blocks 3,7,11) — exact recall
  → RMSNorm → tied head → 32k logits
```

## Design decisions (drawback-audit fixes baked in)

1. Premise reframed: sell O(1) infer + long-context, not train-OOM (SDPA already solves that)
2. Hybrid core: every 4th block = sliding-window-512 SDPA (fixes fixed-state recall weakness)
3. Held-out carved OUT of the train stream (no leak), same data/tokenizer both models
4. 7-gate numerical validator before training (chunk-vs-step drift, mem-scaling, learn gate)
5. Checkpoint @500 + auto-resume retry loops (survives crash/thermal/Windows sleep)
6. fp32 state math inside bf16 autocast (kills ULP-cascade drift)
7. Subprocess-isolated stream probe (WDDM OOM poisons CUDA context)

## Status

- Stage 1 v1 (100M tokens, ordered python-first): DONE, fight verdict recorded
- Stage 1 v2-SHUFFLE (100M tokens, seeded shuffle, thermal-paced 78-86C): DONE
  - M1 ppl: baseline 4.5 vs hybrid 5.7 (baseline +15% on mixed-shuffled eval;
    gap widened vs v1's 8% on ordered data — domain-switching costs fixed-state more)
  - M2 stream 1M: hybrid 0.08 KB/tok flat SURVIVED | baseline OOM @ 51,200 tok (reproduced)
  - M3 decode: 58.1 vs 63.7 tok/s (91%, OK) | M4 recall: no signal at this scale
  - thermal pacer: adaptive 0-3s micro-idles/step, no more 87C sustained burn
- Phase B (HYBRID-REPAIR, 5 attn layers): hypothesis FAILED (gap unchanged),
  stream win reproduced 3x; layer ratio now ATTN_LAYERS = {2,4,7,9,11}
- Phase C (infer server): DONE - prefill 128k tok/16.6s, gen ~20 tok/s,
  state 1.38MB FIXED, context-conditioned generation verified live
- STAGE 2A (DAPT code adapter): DONE - frozen base + LoRA r16 (1.97M) +
  selective gates trainable (4.26M), 13.7M python tokens + 5% replay;
  py val 3.76->3.72, generic 1.74->1.66 (zero catastrophic forgetting)
- STAGE 2B (self-loop): machinery PROVEN, generator-limited. Verifier gate ✓
  (sandboxed asserts, self-tested). Sampling yield ~0% at 96M params (spec
  stop-rule on round 1); loop validated end-to-end via gate-verified seed
  records after fixing label-shift + scaffold-space-token + primer-asymmetry
  bugs: greedy pass 0% -> 6/36 (17%) on trained tasks (maxnum/make_range 3/3).
  Next unlock: bigger base (V2-BIG) - in-context copy needs scale.
- v2 levers: 1.2B tokens, MTP ablation, chunk-kernel speedup, fast prefill,
  more local-attn layers (domain-switch mitigation)
- **PHASE 1.5 (the 94.9M pretrain) DIVERGED — and the record says so.**
  All three arms at LR 3e-4 diverged, and so did the full 5,444-step re-run
  at LR 3e-5. **The learning rate is not the fix.** The mechanism is still
  open. The corrected write-up, with every measurement, every falsified
  hypothesis and every measurement defect in place, is
  **`docs/PRETRAIN_DIVERGENCE.md`** — and the whole record is checked by
  **one command**:

  ```powershell
  python runs\verify_all.py
  ```

  It runs the probes' own gates, checks that the write-up still matches its
  artefact, checks **every quoted number** against the artefact with its own
  independent formatting, checks that the artefact is a full run and not the
  probe's short mode, and prints **one table with one verdict**. It is
  read-only, and it has its own proof that it can report a failure
  (`python runs\verify_all.py --self-test`).

  **Do not launch another pretraining arm until the mechanism is known.**

- **THE CURRENT EXPERIMENT — the trainer's exact next step (0 GPU-hours).**
  The open paradox is that the trajectory's loss **rises** while the census's
  one-step test says every step **lowers** the held-out loss. The trainer's
  data policy is seeded and deterministic, so the trainer's **exact** next
  batch can be *replayed* rather than approximated, the real step recomputed
  with the checkpoint's own optimiser state, and the held-out loss measured
  before and after. The interpretation was **registered before the arms ran**
  (`docs/PRETRAIN_DIVERGENCE.md` §3.6, cases A–D) and is **computed by the
  renderer**, never typed. Three gates protect the arm: V1a (two independent
  reconstructions of the data windows must agree exactly), V1b (the replay
  must reproduce the checkpoint's own embedded loss) and **V6 (the comparison
  arm must reproduce the *other* probe's census arm — if it cannot, nothing
  the probe says may be believed).**

  **Before running any probe on this laptop, read `docs/MACHINE_LIMITS.md`.**
  Two probes died on 2026-11-30 because they ran at the same time: one
  8-sequence forward+backward costs **18.0 GB of commit charge** against a
  **41.16 GB** limit, and the failure mode is an access violation inside the
  C runtime rather than a clean exception. `python runs\_bench_nextstep_cost.py`
  measures the cost and **refuses to run** without 8 GB of headroom.

  **THE RESULT: CASE A — the data policy is EXONERATED.** The trainer's
  **exact** next step, replayed from the published shards with the
  checkpoint's own optimiser state, is **downhill at every checkpoint**
  (−0.0394 / −0.0477 / −0.0688) — exactly like the census's fixed batch.
  So the batches the trainer consumed are not the problem; the rise comes
  from the **accumulation**. The strongest supporting evidence is the
  momentum-wiped arm: wiping the stored momentum makes the step **more
  downhill** at **3 of 3** checkpoints, which is the
  momentum-versus-gradient direction gap seen as a *consequence*.
  **0 GPU-hours.** The verdict is computed by the renderer from the
  artefact, against rules registered before the arms ran.

  **The first full run of this probe FAILED its own V6 gate** — and that
  failure is the most instructive result in the project. The cause was
  **Defect 8**: PyTorch's `Optimizer.load_state_dict` keeps the saved state
  **tensors by reference**, and `opt.step()` updates them **in place**, so
  every arm that loaded the same checkpoint's optimiser state advanced a
  **shared** momentum. Every check inside each probe agreed with itself;
  only the check against an **independent** measurement could see that both
  probes were wrong in the same way. The failed artefact is **preserved**
  (`runs/dk_nextstep_v1_defect8.json`), the fix is in both probes, and a
  one-minute regression gate (`runs/_diag_dk_v5_repro_check.py`) now proves
  the census arm reproduces the reference to **0.000000** nats.

  **AND THE CARRIER: `DIFFUSE`, with `retention` leading at every
  checkpoint.** §3.5 measured where the parameters *move* (the **MLP**,
  96.5%), but it never measured which parameters' **momentum** points
  uphill — and the momentum is what actually moves the model. The carrier
  probe decomposes the checkpoint's **own** stored optimiser state into
  disjoint per-group displacements at the **real one-step scale**:
  `retention` carries **43.1% / 48.4% / 60.6%** of the momentum's uphill
  effect, and its absolute contribution **grows**. The registered 60%
  threshold is met at only **one** of three checkpoints, so the
  classification is `DIFFUSE` — spread, with a clear leader. All four
  gates pass at all three checkpoints, including the cross-artefact gate
  (|diff| **0.000000**). **0 GPU-hours.** The two decompositions disagree,
  and that is a *finding*: they are different measurements (the 250-step
  chord on the mix-weighted loss vs one step's momentum on fineweb-EVAL),
  and the momentum one is the one that speaks to the divergence.
  **What is still open is *why* the retention momentum points uphill** —
  the leading candidate is the retention write/decay gate imbalance.

## Layout

```
X:\Ai\
  data\              # Stage 0: u16 ids + dedup + mmap (CPU 16GB)
  model\             # hybrid retention + 2x local-attn, 148M
  train\             # Q1 BF16/FP8, ckpt@500, resume, MTP ablate
  eval\              # fixed 10k held-out + SDPA transformer baseline
  domain\            # code-only LoRA + pytest gate + 5% replay
  quant\             # NF4 + Q4 floor (no Q2 ship)
  infer\             # hand-rolled (no llama.cpp, custom arch)
```

## First milestone (1 week)

100M-token TinyStories run + SDPA-transformer fair fight.
THEN decide if 4-day v2 run worth it.

## Run order

1. data\build_real.py   # ByteLevel BPE + u16 pack + EOS + held-out carve (F3 fixed)
                        # v1:  py -3.13 ... --max-tokens 100000000
                        # smoke: py -3.13 ... --max-tokens 300000 --skip-stories
2. model\check_real.py  # GATE v2: 7 real tests. GO TRAIN = 7/7 PASS (verified live)
3. train\loop.py        # py -3.13 ... --steps N  (cosine, val@200, ckpt@500, resume)
                        # honest speed: ~4,677 tok/s @ b2 seq1024, peak 4.7GB
4. train\monitor.py     # watches logs\train.log + ckpts + nvidia-smi
5. eval\baseline.py    # SDPA baseline 95.4M (parity +-1%), same recipe: py -3.13 ... --steps 3050
6. eval\fight.py       # py -3.13 X:/Ai/eval/fight.py --quick | full = 1M stream + 256 gen
7. domain\code.py      # LoRA rank16, pytest gate only (code TODO)
8. quant\ship.py       # NF4 + Q4_K_M floor (export TODO)

## Verified live (py -3.13, torch 2.7.0.dev cu124, RTX 3050 6GB)

- 96.1M params (tied head), 9 retention (delta-rule chunk128) + 3 RoPE local-attn w512
- GATE 7/7: fp32 drift 0.000051 | bf16 drift 0.000045 | cross-window 0.000121
  mem slope 34.8KB/tok (no global TxT) | state |S|=4.79 bounded
  cycle task 10.51 -> 0.01 (learns) | 4,420-4,677 tok/s fwd+bwd
- data: ByteLevel BPE 32k, 290,360 train + 10,000 eval disjoint, [EOS] per doc
- train loop: 160 micros / 10 opt steps (accum bug found+fixed), ckpt+resume proven
- FIGHT FINAL (equal 100M tokens, both 3050 steps, 96M-class):
  M1 ppl: baseline 3.3 vs hybrid 3.6 (baseline +8% quality)
  M2 stream 1M: hybrid 0.08 KB/tok FLAT peak 0.72GB SURVIVED
                baseline OOM @ 52,224 tok (KV explosion) = 19x less reach
  M3 decode: 62.4 vs 64.3 tok/s (parity); hybrid prefill slow (Python loop, TODO)
  M4 recall: no signal at this scale (needle probe needs recall-trained data)
  VERDICT: KEEP TRAINING / FIX — matrix wins quality/token; retention wins
  long-context economics (19x reach on 6GB). v2 levers: shard shuffle, 1.2B
  tokens, MTP ablate, faster chunk kernel (train 4.7k vs 9.0k tok/s).
