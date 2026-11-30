# HARD TRUTHS - AND HOW WE BREAK EVERY STONE
(the no-coma plan: every wall gets a workaround; every "no" gets an alternative)
2026-11-01 · **updated 2026-11-30** (STONE 5 broken; STONE 8 added; STONE 9 added — the machine's real limits are now measured)

## THE ONE REAL NO (said once, honestly, then never again as an excuse)
Training GPT-6 itself from scratch: impossible for anyone outside the labs that
own it. $10B+ compute, trillions of tokens, closed data. No cleverness beats that.
Everything else in this file is breakable.

## WHAT "GPT-6-LIKE QUALITY, LOCAL" ACTUALLY DECOMPOSES INTO
1. KNOWLEDGE   -> retrieval + inherited weights + distillation (NOT from-scratch params)
2. BEHAVIOR    -> post-training (SFT + DPO/rejection sampling) - the "life" stage we skipped
3. LONG MEMORY -> our O(1) state + episodic store (our research edge)
4. RUNTIME     -> quantized open models + our Rust engine on the 3050

## STONE 1: small model = small knowledge
TRUTH: knowledge capacity is 2-3.6 bits/param. 305M = 76-137MB ceiling. Physics.
BREAK: - retrieval: knowledge lives in a searchable index, not in params (RAG)
       - DAPT on RWKV-7-Goose-1.5B: 5.6T tokens of pretraining inherited FREE (Apache-2.0)
       - distillation: open teacher generates data; small student learns behavior
VERDICT: breakable today.

## STONE 2: base model has no assistant behavior ("coma" feeling)
TRUTH: we only did pretraining. Base models autocomplete; they do not converse.
BREAK: SFT on instruction mix + DPO / rejection-sampling. Runs on T4x2 for <=1B
       models. 1-2 sessions per stage. Cheapest biggest quality jump that exists.
VERDICT: breakable; this is the single biggest missing "life" stage.

## STONE 3: retention forgets beyond ~1k tokens (NIAH itp 0.102 @ 900 tok)
TRUTH: gamma <= 0.999 => half-life ~700-1000 tokens; a needle at 5k is annihilated.
BREAK: (a) gamma_hi 0.999 -> 0.9999 = 10x half-life (one-line, v2)
       (b) EPISODIC STORE ("sleep consolidation"): periodically distill the rolling
           state into a persistent disk memory; retrieve top-k back on relevance.
           Runtime stays O(1). Effective memory becomes unbounded.
           THIS IS OUR RESEARCH CONTRIBUTION - the v2 flagship idea.
       (c) delta-rule writes are subtractive - tuned properly they preserve, not overwrite.
VERDICT: (a) trivial. (b) hard but ours. (c) tuning.

## STONE 4: Kaggle quota math (from-scratch ceiling ~0.5B)
TRUTH: 2.5 sessions/week; 1B Chinchilla = 2.5 years.
BREAK: - MFU rewrite 6.5% -> 13-25% (packing, torch.compile, fused kernels) = 2-4x free
       - DAPT inherits scale (skip pretraining entirely)
       - $100-300 4090/A100 rental = clean 1B run in weeks
       - distill-not-train (compute spent on post-training, not on re-learning the web)
VERDICT: breakable.

## STONE 5: data (96% duplicate, no instructions) - the real "no life" cause
TRUTH: our corpus taught story-fragments, not knowledge, not behavior.
BREAK: corpus v2 on Kaggle CPU (FREE, and the local NVMe never touches it):
       FineWeb-Edu + Wikipedia + real python + instruction pairs + teacher-synthesized
       QA; MinHash dedup; leak-checked per-source evals.
VERDICT: breakable, ~1 CPU session to build.
>> **UPDATED 2026-11-29 — THIS STONE WAS BROKEN. The data exists now.**
>> Corpus v3 was built and PUBLISHED: six public Kaggle datasets,
>> `karthikeyanv2k/corpus-v3-{fineweb,wikipedia,stories,python,drills,
>> instructions}-data`, **806,930,854** tokens, all six sharing one tokenizer
>> (sha256 `73472b5c…`), all 40 leak-probe windows clean, digit-atom and
>> claim-matched. The 12 shards are re-verified byte-for-byte against
>> `runs/corpus_real/manifest.json`.
>>
>> **And the stone's CAUSE was not the blocker anyway.** The pretrain that
>> used this corpus **diverged** (STONE 8). The data was never the wall.

## STONE 6: no local "life" today (psychological stone)
TRUTH: our weights are not the only path to local quality. Open weights exist NOW.
BREAK: llama.cpp/Ollama on the RTX 3050 6GB: Qwen3-4B/8B-Instruct Q4 runs today at
       15-25 tok/s = GPT-3.5+ class assistant on this laptop, tonight, $0.
       Our deltas on top: O(1) long-context memory + our own trained weights later.
VERDICT: exists today; 1-hour setup.

## STONE 7: hardware arc (main NVMe corrupts large writes)
TRUTH: Disk 0 (C:/D:/E:/X: = one NVMe) scrambles big files since the boot incident.
BREAK: cloud-first ops (done: chain dataset + kernel outputs); SD card = cold archive
       (proven good); local drives hold code only (git-pushed).
       USER ACTION: run Samsung Magician / chkdsk full scan; plan drive replacement.
VERDICT: contained; needs one user-side action.

## STONE 8: the 94.9M pretrain DIVERGES, and we do not yet know why
TRUTH: all three pretraining arms at LR 3e-4 diverged, and so did the full
       5,444-step re-run at LR 3e-5. The learning rate is **not** the fix.
       **The data is NOT the fix either** — that is now measured, not guessed
       (see below). The mechanism is **still OPEN**, but one whole branch of
       it is closed.
BREAK: (a) ISOLATE IT FIRST - **ten** candidate causes have been ruled out
          **by measurement** (corpus, NaN/OOM/hardware, seed, optimiser step
          size, a single destructive step, the retention state, the "flat
          direction" hypothesis, the noise-dominated-gradient hypothesis, the
          "replayed batch" explanation, and — since 2026-11-30 — **the data
          policy itself**). The live lead is the **retention write/decay gate
          imbalance**, coupled by the **momentum-versus-gradient direction
          gap**.
       (b) THEN RE-RUN. Every diagnostic is **zero-GPU and read-only**, and
          the whole record is checked by **one command**:
          `python runs\verify_all.py`.
VERDICT: **open, and honestly so.** Do not launch another pretraining arm
        until the mechanism is known - the guard publishes no checkpoint on
        divergence, so a blind run costs GPU quota and buys nothing.
>> **Full record: `docs/PRETRAIN_DIVERGENCE.md`.**
>>
>> ### WHAT IS NOW KNOWN (2026-11-30, the next-step probe — Case A)
>>
>> The paradox was that the trajectory's loss **rises** while a single step
> **lowers** it. The trainer's data policy is seeded and deterministic, so
> the trainer's **exact** next batch can be *replayed* rather than
> approximated, the real step recomputed with the checkpoint's own
> optimiser state, and the held-out loss measured before and after.
> **0 GPU-hours.** The interpretation was **registered before the arms ran**
> and is **computed by the renderer**, not typed.
>
> **The result: the trainer's own next step is downhill at every checkpoint,
> exactly like the census's fixed batch (−0.0394 / −0.0477 / −0.0688).**
> **The data policy is EXONERATED.** The rise cannot be explained by the
> batches the trainer consumed; it comes from the **accumulation** over many
> steps.
>
> And the strongest supporting evidence is the momentum-wiped arm: wiping
> the stored momentum makes the step **more downhill** at **3 of 3**
> checkpoints. That is the momentum-versus-gradient direction gap seen as a
> *consequence* — the momentum carries the trajectory in a direction the
> current gradient does not endorse, and that carry-over is what turns a
> locally-good step into a globally-rising trajectory.
>
>> ### AND THE CARRIER (2026-11-30, the carrier probe — `DIFFUSE`)
>>
>> §3.5 measured where the parameters *move* (the **MLP**, 96.5%). It had
>> never measured which parameters' **momentum** points uphill — which is
>> the thing that actually moves the model. The carrier probe does that, by
>> decomposing the checkpoint's **own** stored optimiser state into
>> disjoint per-group displacements at the **real one-step scale**.
>>
>> **`retention` leads at every checkpoint** — **43.1% / 48.4% / 60.6%**
>> of the momentum's uphill effect — and its absolute contribution
>> **grows** (+0.006106 → +0.010513 → +0.010900). The **total** uphill
>> effect is +0.014155 / +0.021737 / +0.017999. The registered 60%
>> threshold is met at only **one** of three checkpoints, so the
>> classification is **`DIFFUSE`** (the effect is spread; there is no
>> single carrier). All four gates PASS at all three checkpoints,
>> including the **cross-artefact gate** (|diff| **0.000000** against the
>> other probe's census arm). **0 GPU-hours.**
>>
>> The two decompositions disagree — and that is **a finding, not a
>> contradiction**: they are different measurements (the full 250-step
>> chord on the mix-weighted loss vs one step's momentum on fineweb-EVAL;
>> a counterfactual that does not sum to 100% vs a partition). The
>> parameters can carry most of the beneficial, gradient-driven movement
>> while a different group's *momentum* carries the part that points
>> uphill. **The momentum decomposition is the one that speaks to the
>> divergence.**
>>
>> **What is still NOT known:** *why* the retention group's momentum points
>> uphill. The retention write/decay gate imbalance (§3.4) is now the
>> leading candidate, but it is **not established**.
>>
>> ### AND THE FAILURE THAT TAUGHT THE MOST
>>
> The probe's **first** full run FAILED its own cross-artefact gate at all
> three checkpoints, because `Optimizer.load_state_dict` keeps the saved
> state **tensors by reference** and `opt.step()` mutates them **in place**
> — so every arm that loaded the same checkpoint's optimiser state advanced
> a **shared** momentum. Every check inside each probe agreed with itself;
> only the check against an **independent** measurement could see that both
> were wrong in the same way.
>
>> **The method lesson is the transferable part:** getting to a control cell
>> that could be believed took **six defects** — a tied parameter that voided
>> a whole group, a double-counted tensor that put the control itself in the
>> wrong space, a consistency check comparing two different objectives, a
>> **sign-flipped central difference**, a reconciliation table that mixed its
>> own objectives, and an artefact that carried a field it never filled. Every
>> one was found by a **check**, none raised an exception, and the last was
>> found by the record's own verifier. **"The corrected probe" is not a state
>> a project reaches once, and a gate that has never been seen to fail is a
>> gate nobody has tested.** Then two **more** defects (8 and 9) were found
>> by the *cross-artefact* gate — in **both** probes at once.

## STONE 9: this laptop has 41.16 GB of commit, not 26 — and one batch eats half of it
TRUTH: the machine's real constraints are **measured**, not guessed. The
       **commit limit is 41.16 GB**; physical RAM is **15.71 GB**; a
       2-thread fp32 forward+backward runs at **23–29 GFLOP/s**. And one
       **8-sequence** forward+backward costs **18.0 GB of COMMIT CHARGE**
       while its working set is 7.8 GB — so the commit charge is what runs
       out, and the failure mode is an **access violation inside the C
       runtime** (`0xc0000005` in `VCRUNTIME140.dll`), not a clean
       `MemoryError`. Two probes died that way on 2026-11-30, **13 seconds
       apart, at the identical fault offset**, because they ran at the same
       time.
BREAK: (a) **one heavy probe at a time**; (b) **measure the cost before
           scheduling it** — `python runs\_bench_nextstep_cost.py` answers
           "how much CPU, how much commit" in about five minutes, against
           the *real* model and the *real* batch shape, and it **refuses to
           run** without 8 GB of headroom; (c) **chunk the forward to one
           sequence at a time** — measured: the peak commit charge falls
           **5.3×** (18.0 GB → 3.4 GB) and it is about **2% FASTER**,
           because the smaller GEMMs are marginally more efficient; (d) run
           probes with `python -u`, because Python block-buffers stdout when
           redirected and a crashed probe otherwise leaves a **0-byte log**
           that reads as "no output"; (e) write the artefact **after every
           checkpoint**, and **merge** rather than overwrite, so an
           interrupted run cannot erase an hour of work.
VERDICT: **broken, and now measured.** The cause was in the **Windows
         event log**, not in anything the probes wrote — and it was
         measurable 31 seconds of CPU before it happened.
>> **Full record: `docs/MACHINE_LIMITS.md`** (rendered from two artefacts,
>> checked by `python runs\_verify_machine_limits.py`).

## HONEST SCOREBOARD
IMPOSSIBLE: GPT-6 from scratch; GPT-6-size weights on 6GB VRAM; frontier data free.
POSSIBLE:   frontier-CLASS behavior per byte, local = inherited/distilled weights
            + post-training + retrieval + episodic O(1) memory + Rust edge runtime.
PROVEN:     O(1) parity exact (state diff 0); chain hardened (loud failures);
            evals honest (negatives printed); corpus v3 published and
            independently verified (806,930,854 tokens, 12/12 shards
            byte-identical); the "flat direction" hypothesis for the pretrain
            divergence is **falsified by its own control cell**; this laptop's
            real limits are **measured** and a probe's memory footprint is now
            part of its cost; the **data policy is EXONERATED** as the cause
            of the pretrain divergence (Case A: the trainer's own exact next
            step is downhill at every checkpoint, replayed from the published
            shards, 0 GPU-hours); the **carrier of the uphill momentum is
            measured** — `retention` leads at every checkpoint (43.1% / 48.4%
            / 60.6% of the momentum's uphill effect), with all four gates
            passing at all three checkpoints including the cross-artefact
            gate (0 GPU-hours).
OPEN:       **why the 94.9M pretrain diverges (STONE 8).** Everything else
            that is missing is missing for a *known* reason.

## ORDER OF ATTACK (cheapest life first)
0. FIRST:     isolate the pretrain divergence (STONE 8) - zero GPU, and no
               further pretraining arm may be launched until it is known.
               The **carrier** is now measured: `runs/_diag_dk_carrier.py`
               decomposes the checkpoint's own stored momentum into
               disjoint per-group displacements at the real one-step scale.
               `retention` leads at every checkpoint. What is still open is
               *why* that momentum points uphill — the leading candidate is
               the **retention write/decay gate imbalance** (§3.4).
               `python runs\verify_all.py` checks the whole record.
               **One heavy probe at a time** (STONE 9).
1. TODAY:      Ollama/Qwen3-4B on the 3050 (feel the life) + Phase 0 chain rebuild
               (resume training at 11,500 with all fixes)
2. WEEK 1-2:   finish 305m to 36,610; corpus v2 on Kaggle CPU in parallel
3. WEEK 2-4:   SFT + DPO post-training = the "life injection" on the best base
4. WEEK 3-10:  RWKV-7-1.5B DAPT (recommended) OR 0.6B clean run (decision gate)
5. PARALLEL:   episodic-store design doc (v2 flagship); Rust phase 0
