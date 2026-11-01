# HARD TRUTHS - AND HOW WE BREAK EVERY STONE
(the no-coma plan: every wall gets a workaround; every "no" gets an alternative)
2026-11-01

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

## HONEST SCOREBOARD
IMPOSSIBLE: GPT-6 from scratch; GPT-6-size weights on 6GB VRAM; frontier data free.
POSSIBLE:   frontier-CLASS behavior per byte, local = inherited/distilled weights
            + post-training + retrieval + episodic O(1) memory + Rust edge runtime.
PROVEN:     O(1) parity exact (state diff 0); chain hardened (loud failures);
            evals honest (negatives printed).

## ORDER OF ATTACK (cheapest life first)
1. TODAY:      Ollama/Qwen3-4B on the 3050 (feel the life) + Phase 0 chain rebuild
               (resume training at 11,500 with all fixes)
2. WEEK 1-2:   finish 305m to 36,610; corpus v2 on Kaggle CPU in parallel
3. WEEK 2-4:   SFT + DPO post-training = the "life injection" on the best base
4. WEEK 3-10:  RWKV-7-1.5B DAPT (recommended) OR 0.6B clean run (decision gate)
5. PARALLEL:   episodic-store design doc (v2 flagship); Rust phase 0
