# DELTAKEEP MASTER ARCHITECTURE
Status: v1 blueprint - 2026-11-01 (post mask-bug fix, post chain-corruption incident)

## 0. CORE IDEA (the niche we compete in)
Frontier LLMs need 40GB+ of KV cache for one long session (Llama-70B: 320KiB/token).
DELTAKEEP carries the ENTIRE conversation+document state in **~16MB fixed memory**,
any context length, any cheap GPU. We do not out-scale GPT. We out-scale *per byte*.

```
state budget per stream (305m):
  retention: 14 layers x 16 heads x 64x64 fp32 = 3.67MB  (gated delta rule)
  attention: 6 layers x rolling window 512      = 12.58MB (RoPE, sliding)
  total: ~16.1MB O(1) -- constant, forever, per stream
```

## 1. MODEL LAYER
### v1 "305m" (current weights, step 11.5k)
- 20 blocks: 6 sliding attention (RoPE, w=512) + 14 retention
- retention = gated delta rule: S_t = a_t*S_{t-1} + b_t*(k_t x v_t), read = q_t @ S_t
  - a_t = gamma_h * sigmoid(gate_a(x)) in [0, gamma_h], gamma log-spaced 0.90..0.999
  - q,k l2-normalized; state math fp32; att/intra fp16 (tensor cores)
- tied head, vocab 32k, seq 1024, eff batch 32,768 tok/step

### v1 defects -> FIXED IN CODE (old weights carry scars)
| defect | effect | fix (committed) |
|---|---|---|
| SDPA is_causal top-left anchor | training never saw last 512 tokens via attention | explicit bottom-right mask |
| GEMM M-dim rounding + fp16 flips | prefill != forward drift to 0.1 logits | segmented 512-block forward, per-seg _proj |
| rope table O(pos) | non-constant cost on long ingest | rope rows built O(T) at any pos0 |
| prefill pos reset | multi-ingest attention scrambled | pos0 threading, absolute pos return |

Parity proof: eval/o1_parity.py -- state carry EXACT (0 diff), modules ~3e-6,
full-stack logits <=0.15 fp32. The O(1) claim is now a tested property.

### v2 model changes (next from-scratch run)
- 0.6-0.8B (wider, same depth), retention heads 16->24, keep tied head
- gamma_hi 0.999 -> 0.9999 (+learned init): NIAH showed decay annihilates >1k tokens
- QK-norm before rope; keep 100% sliding (no global layers) for true O(1)
- optional experiment: hierarchical windows (512 live + 4k ring buffer)

### sibling branch (fast path)
RWKV-7-Goose-1.5B DAPT (Apache-2.0, inherits 5.6T tokens of pretraining).
Same O(1)-state class. Kaggle T4x2 can full-finetune it. Decision gate: after Phase 1 evals.

## 2. DATA LAYER (corpus v2 spec)
v1 flaws (documented, not hidden): 87% TinyStories, 13% scavenged python,
96% duplicate 64-grams (pass1+pass2 woven), eval tail verbatim-duplicated in train.

v2 rules:
1. sources: FineWeb-Edu + Wikipedia + real python (Stack-smol) + small TinyStories
   + instruction/QA pairs + synthetic code-QA (the codebase niche)
2. dedup: MinHash LSH on 128-tok shingles; exact doc dedup; NO pass weaving
3. evals: per-source held-out carved BEFORE shuffle; n-gram leak checker must pass
4. scale: 2-4B tokens (for 0.6B) or 0.5-1B (for 305m-class rerun)
5. BUILD ON KAGGLE CPU ONLY (free quota; never build big data on the local NVMe -
   it corrupts large writes; incident 2026-11-01)

## 3. TRAINING CHAIN (Kaggle, 2 accounts)
- T4x2 12h sessions, ~6,080 steps/session, DataParallel, fp16+scaler
- rotation: acc1 (family-acc1) / acc2 (karthikeyanv2k), 30 GPU-h/week each
- chain dataset = single source of truth (latest.pt + corpus + eval + markers)
- session protocol (hard rules after the 2026-11-01 incidents):
  1. chain files resolved by PINNED PATH (owner + collaborator mount layouts both handled)
  2. ckpt integrity probe after every copy (torch.load step read) - corrupt dies in 2 min, loud
  3. XAI_MIN_RESUME seatbelt: resume < floor => FATAL exit, never silent re-tread
  4. first VAL sanity check (~1.3 range, not 2.9 = wrong-eval signal)
  5. verify from the log, never from memory of the plan
- archive: every finished session -> Kaggle (primary) + F: SD (backup; the only
  trusted large-file drive on the local machine right now)

## 4. EVAL LAYER (honesty stack)
| eval | claims it guards | status |
|---|---|---|
| VAL held-out | in-window LM quality | live (val_loss every 200 steps) |
| o1_parity.py | O(1) math exactness | PASS (documented envelope) |
| niah.py | state recall range (paired-needle itp) | v0: weak at 900 tok (0.102 nats) - calibration pending |
| ground_truth.py | corpus continuation sanity | exists |
| corpus v2 leak checker | eval purity | to build with corpus v2 |

Known honest negatives: retention half-life <= ~1k tokens (gamma<=0.999);
305m knowledge ceiling 76-137MB (2-3.6 bits/param); VAL 1.329 partly contaminated
(v1 eval leak). All printed in the repo, none hidden.

## 5. INFERENCE & DEPLOYMENT LAYER
- python (infer.py): prefill/step, absolute-pos threading (fixed), fp32 decode
- rust engine (rust-engine/DESIGN.md): candle-first, safetensors export (one-time),
  q4-at-load, targets: >=30 tok/s fp32 on RTX 3050 6GB, 200+ tok/s q4, <=2GB VRAM
  - phase 0: exporter + logits parity vs python (<=1e-3)
  - phase 1: CPU engine; phase 2: CUDA; phase 3: q4 + long-context bench
- edge pitch: long-context personal model on laptop-class hardware, no server KV bills

## 6. OPS / SECURITY LAYER
- tokens: file-based (%USERPROFILE%\.kaggle\access_token[.acc1/.acc2]), never logged,
  never committed; rotate by file copy; verify account via API introspection
- artifacts >100MB must exist on Kaggle OR F: before any local deletion
- local NVMe (Disk 0: C:/D:/E:/X:) UNTRUSTED for large writes since 2026-11-01 boot
  incident (exact-size silent corruption, zip central directory destroyed);
  small text/code fine; needs vendor diagnostics; consider replacement
- git remote (private GitHub) = code backup of record; pushes verified

## 7. ROADMAP (the journey, drawbacks included)
Phase 0 (NOW): rebuild chain dataset from verified source -> push session 5
              (fixed code, resume 11,500, seatbelt) -> NIAH calibration sweep
Phase 1 (~2 wks): finish 305m to 36,610 (sessions 5-8); corpus v2 built in
              parallel on Kaggle CPU
Phase 2: Rust phase 0-1 (exporter + parity + CPU engine)
Phase 3 (decision gate): 0.6B on corpus v2 (Kaggle, 10-20 wks)
                         OR RWKV-7-1.5B DAPT (Kaggle, 4-10 wks)  <- recommended
                         OR $100 4090 rental for a clean 1B run
Phase 4: MFU rewrite (6.5% -> 13%+ = 2x free tokens); optional 4090 run
Phase 5: Rust CUDA + q4 edge deploy; paper/repo writeup with full journey log

JOURNEY LOG (drawbacks as milestones):
96M v0 -> tokenizer mismatch (garbage out) -> corpus v1 (96% dup - known flaw)
-> band-attention bug era (weights blind to recency) -> parity PROVEN exact
-> session-4 re-tread trap (wrong eval + stale resume) -> chain corruption
-> NVMe hardware corruption arc -> honest NIAH negative -> [NOW] rebuild + resume.
