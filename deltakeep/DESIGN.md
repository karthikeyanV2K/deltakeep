# DELTAKEEP - fresh core design (v2)
2026-11-02 - started from scratch per direction; current data retained and verified.

## The idea
Previous core: gated v/t decay + associative k^T v write. Self-correcting memory:
each token performs a GRADIENT STEP on the state itself.
    loss_t(S) = 1/2 || S k_t - v_t ||^2
    S_t = a_t * ( S_{t-1} - eta_t * (S_{t-1} k_t - v_t) k_t^T )
        = a_t * ( S_{t-1} (I - eta_t k_t k_t^T) + eta_t v_t k_t^T )
- The state actively REMOVES wrong associations (subtractive write), so it can
  overwrite/update knowledge in place instead of only accumulating pollen.
- eta_t (write strength) and a_t (retention) are learned per-token gates.
- Read: y_t = S_t q_t. State size per head = dk x dk (~16 MiB is the OLD budget;
  fresh configs are far leaner - see CFG).

## Efficiency
Sequential form is O(T) per layer with tiny OPS - O(1) memory forever.
Chunked-parallel kernel = next work item; must match sequential to <=1e-5 on CPU
fp32 before training (eval/parity). Decay cumsum in fp64 when it lands.

## Masks (birth rule)
Sliding attention builds its own bottom-right causal mask from absolute
positions. is_causal is FORBIDDEN for non-square shapes; test covers it via
carried-kv chunking equality.

## Data (current, kept)
- Flat u16 stream (1.2B tok), [EOS]-separated docs <=1024 tok, O(1) mmap access.
- TinyStoriesV3-GPT4 = pre-distilled teacher text - the reason tiny nets speak.
- eval_u16 = 10k-token disjoint carve. data/check.py verifies before any run.
- Fresh trainer reads random windows by byte offset (x*2048 Forrest pattern:
  np.fromfile at offset). No legacy code.

## Roadmap
P0  parity harness (core + carry + masks + backward)  - CPU, today
P1  chunked-parallel memory kernel, parity-gated
P2  train/loop.py: mmap random-window trainer on stream; bf16 policy after
    GPU parity; resume seatbelt (XAI_MIN_RESUME pattern) rebuilt fresh
P3  first fresh session: DELTAKEEP-s (30M) x ~300-500M tok on current data
    (1.2 sessions at 4.8k tok/s T4x2) -> story coherence eval = visible life
P4  eval: held-out ppl + NIAH port + longdoc continuous carry mode
P5  system organs: store, tools, episodic consolidation (later; core first)
