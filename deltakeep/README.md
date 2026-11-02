# DELTAKEEP - fresh core, current data (v2 start)
Fresh model core inside the existing project. No legacy imports, no legacy weights.
Different alternative: SELF-CORRECTING NEURAL MEMORY (delta-rule gradient writes into
an O(1) state) + sliding attention - a memory that learns at inference instead of a
transformer that only fits in training.

Name kept per direction: DELTAKEEP. Current data kept per direction: all of it.

## The current data (verified contract - data/DATA.md, check via data/check.py)
  token stream  X:/Ai/data/mmap/train_u16.bin   2,399,980,292 B = 1,199,990,146 tok (u16)
  held-out eval X:/Ai/data/mmap/eval_u16.bin    10,000 tokens (carved disjoint from tail)
  tokenizer     X:/Ai/data/mmap/tokenizer-32k.json  md5 a88e1e385cdefea12fa401661651be72
  raw source    X:/Ai/data/raw/tinystories/*.txt  2.18 GB TinyStoriesV3-GPT4
                                                (GPT-4-authored = PRE-DISTILLED teacher content)
  docs          <=1024 tok, [EOS]-separated, deduped, shuffled python+stories mix
  access        flat u16 = O(1) mmap windows (block i at byte offset i*2048) - already the fast form

## Rules this core is born with
1. PARITY FIRST: chunked-carry math must equal sequential math before any training run.
2. EXPLICIT MASKS: never is_causal on non-square shapes.
3. ONE MATH: chunked and sequential implementations of the same equation or ship not.
4. O(1) rope rows + pos0 threading (absolute positions) from line 1.
5. Cloud-first artifacts; content-verify every copy; loud failures only.

## Layout
  DESIGN.md      architecture spec + roadmap
  __init__.py    package marker
  core/          memory.py (self-correcting delta state), model.py (sliding attn + blocks)
  eval/          parity.py - run BEFORE training:  py -3.13 -m deltakeep.eval.parity
  train/         loop.py - fresh trainer (next work item, parity-gated)
  data/          DATA.md contract + check.py verifier

## Status
  Day 1: sequential-exact self-correcting memory + parity harness, CPU green target.
  Next:  chunked-parallel kernel (must pass parity) -> first fresh training session
         on the current data -> story-coherence eval (the visible "life").
