# BLUEPRINT — DELTAKEEP Rust Edge-Inference Engine ("dk-engine")

Status: RESEARCH/DESIGN (validated against `X:\Ai\model\model.py`, `X:\Ai\model\retention.py`,
`X:\Ai\infer.py`, `X:\Ai\train\loop.py`, `X:\Ai\train\dataset.py`, and checkpoint tensors).
Date: 2026-10-31. Target hardware: RTX 3050 4GB GPU + x86 CPU fallback. No Python at runtime.

---

## 0. CRITICAL FINDINGS (read first)

| # | Finding | Consequence for design |
|---|---------|------------------------|
| C1 | **The retention layer has NO cuckoo hash.** Grep of the entire repo shows zero `cuckoo`/hash-state code. The real mechanism is a **gated delta-rule linear attention with a dense per-head matrix state** `S ∈ (B,H,dh,dh) = (16,64,64)` (`retention.py:47-51,77-124`). | No scatter/increment/hash-read ops are needed in Rust. All retention ops are matmul + outer-product + elementwise. The "simplest possible" op set. (The brief's description of "3.7MB state per layer" is wrong twice: state per retention layer is 262 KB; **total** across 14 layers = 3.67 MB.) |
| C2 | **Only the 305m "big" config exists in the newest checkpoint** — `X:\Ai\kaggle\v2big-runner\log19\ai\train\ckpts\latest.pt`, step 11500: 20 blocks, d=1024, embed/head (32000,1024) tied, 299.6M unique params, 1.33 GB raw fp32 state_dict (includes the tied-head duplicate), 14 gamma(16) buffers. Retention block indices = [0,1,2,4,6,7,9,10,12,13,15,17,18,19]; attention = {3,5,8,11,14,16}. `archive_v2`/`domain` checkpoints are the older 96M config (12 blocks, d=768, 12 heads). | Exporter must read config **from tensor shapes**, target log19 step-11500 as primary, and reject/flag 768-d checkpoints. "~305M" = 299.6M (matches brief). |
| C3 | **Decode path runs pure fp32; prefill path uses bf16 autocast + explicit fp16 att/intra.** `step_token` is called with no autocast (`infer.py:66`) → all linears fp32. `prefill` wraps everything in `torch.autocast(bf16)` (`model.py:207`). This two-mode numeric profile must be replicated exactly (see op table §1). | Two pinned-dtype kernels paths: `prefill` (bf16 linears, fp32 state) and `decode` (fp32 everything). Do NOT let a framework silently pick one dtype. |
| C4 | **On the prefill→decode transition, the attention KV cache is silently promoted bf16→fp32.** Prefill stores K/V bf16 (autocast); the first `step_token` calls `torch.cat([kv_bf16, k_fp32])` → type promotion to fp32 (`model.py:82-84` + `infer.py:66`). bf16→fp32 is exact, so this is lossless, but the Rust engine must make it explicit. | Engine owns a typed cache enum: `CacheBf16` (prefill) → converted to `CacheFp32` on first decode step. |
| C5 | **Prefill and streaming decode genuinely differ in attention span.** Training/prefill chunk path: query at pos p (chunk start s, C=512) sees keys `[max(0,s-512), p]` — up to 1024 keys. Decode `step` trims the rolling cache to the last 512 keys (`model.py:85-87`) — ≤512 keys. The `step_token` docstring claims "same result"; it is only exact for pos ≤ 512. | Parity tests must test each path against its own Python reference; never assert prefill≡decode. Both paths ported faithfully, per-line. |
| C6 | Checkpoints are torch pickles with `{"step","loss","model":state_dict,"opt":opt_state}` (`loop.py:46-49`); torch CPU `torch.load(weights_only=True)` works (validated on this machine, torch 2.14.1+cpu). `infer.py`'s default ckpt path (`train/ckpts/latest.pt`) **does not exist on disk** — live weights are under `kaggle/v2big-runner/log19/ai/train/ckpts/` and `archive_v2/`. | Exporter takes `--ckpt` explicitly; defaults to the log19 305m checkpoint; validates minimal key set + shapes. |

---

## 1. EXACT OPERATION GRAPH (305m config, derived from code + checkpoint)

### 1.0 Config constants (all grounded in code + verified in checkpoint)

| Symbol | Value | Source (file:line) | Checkpoint evidence |
|---|---|---|---|
| N_LAYERS | 20 | model.py:15 | 20 `blocks.*.mix.qkv.weight` |
| ATTN_LAYERS | {3,5,8,11,14,16} | model.py:16 | gamma present at [0,1,2,4,6,7,9,10,12,13,15,17,18,19] |
| RET_LAYERS | 14 (complement) | — | 14 × gamma(16) buffers |
| VOCAB | 32000 | model.py:23 | embed (32000,1024) |
| D_MODEL | 1024 | retention.py:14 | norm.w (1024) |
| H_ATTN / d_head | 16 / 64 | model.py:17; 1024/16 | qkv (3072,1024) |
| H_RET / dh | 16 / 64 | retention.py:15 | gate_a (16,1024), gamma(16) |
| MLP_HIDDEN | 4096 | retention.py:16 | mlp.0 (4096,1024) |
| WINDOW (attn) | 512 | model.py:22 | — |
| CHUNK (retention) | 128 | retention.py:21 | — |
| GAMMA_LO/HI | 0.90 / 0.999, log10-spaced | retention.py:22-23,43-44 | gamma = [0.900, 0.9063, 0.9126, 0.919, …] — recompute matches to <1e-7 (validated) |
| Params | 299.6M unique | — | numel calc from checkpoint |

Weight tensors per block (from checkpoint, exact names):
- common: `n1.w (1024)`, `n2.w (1024)`, `mlp.0.weight (4096,1024)`, `mlp.2.weight (1024,4096)`
- attn block: `mix.qkv.weight (3072,1024)`, `mix.out.weight (1024,1024)`
- ret block: `mix.qkv.weight (3072,1024)`, `mix.gate_a.weight (16,1024)` **+ bias (16)**, `mix.gate_b.weight (16,1024)` **+ bias (16)**, `mix.gate_o.weight (1024,1024)`, `mix.out.weight (1024,1024)`, `mix.gamma (16)` [buffer]
- global: `embed.weight (32000,1024)` = `head.weight` (tied, model.py:131), `norm.w (1024)`

### 1.1 Per-block decode op graph (`step_token`, model.py:174-196; B=1, T=1)

Everything **fp32** (no autocast active); explicit casts noted.

```
x  = embed[tok]                                  # (1,1,1024)  lookup, no scaling
FOR each block i in 0..20:
   h = rmsnorm(n1.w, eps=1e-6, x)                # fp32 math: x.f32 * rsqrt(mean(x²)+1e-6) * w.f32   retention.py:32-36
   — if ATTN:
     qkv = h @ Wqkv                             # (1,1,3072) gemv, fp32
     split q,k,v: (1,1,16,64) each
     q' = rope(q, pos); k' = rope(k, pos)        # model.py:33-38, 26-30 (§1.4)
     k,v append to rolling cache; trimcache to last 512 keys   # model.py:82-87
     o  = sdpa(q'(1,16,1,64), k'(1,16,W,64), v)   # fp32; 1 query, ≤512 keys incl. self; NO causal mask needed (all keys are past+self)
     o  = reshape (1,1024) → y = out @ Wo → y = rmsnorm(mixnorm.w, y)   # model.py:90 — NOTE: post-out-proj RMSNorm
     x += y
   — if RET:
     qkv = h @ Wqkv → (1,3,16,64); q,k l2-normalized (‖x‖+1e-6 denominator, retention.py:39-40), v fp32
     a = gamma[h] * sigmoid(gate_a(h))           # (16,)  gamma=f32 buffer × sigmoid(f32 of bf16-able linear in fp32 here)
     b = sigmoid(gate_b(h))                      # (16,)
     S = a ⊗ S + b ⊗ outer(k, v)                 # retention.py:137-138: a[:,0] (H,1,1) broadcast; **UPDATE BEFORE READ**
     o = q @ S  (per head: (1,64)@(64,64))       # retention.py:139 — read post-update S
     o = reshape (1,1024); o *= sigmoid(gate_o(h))   # retention.py:141
     y = rmsnorm(mixnorm.w, out @ Wo)            # retention.py:142  (again: out-proj THEN norm)
     x += y
   m = gelu_exact(h2 @ Wmlp0) @ Wmlp2            # h2 = rmsnorm(n2.w, x); GELU = erf-based (nn.GELU default), NOT tanh
   x += m
logits = x_f32 @ embed.T                         # head(norm(x)): final rmsnorm then tied projection   model.py:169
```

Per-token op count ≈ 25 ops/layer × 20 + embed/head ≈ **~500 tensor ops/token** (drives the launch-overhead perf model, §5).

### 1.2 Prefill op graph (`prefill`, model.py:198-222) — 512-token chunks, bf16 autocast

```
FOR chunk positions [pos0, pos0+512):
  x = embed(ids[:, s:e])                          # fp32 (Embedding not autocast-cast)
  per block:
    h = rmsnorm(n1.w, x)                          # fp32 in/fp32 out (x is fp32)
    — ATTN: qkv = h@Wqkv   [bf16 autocast linear]
            q,k = .float() → rope(f32, pos) → .to(bf16); v stays bf16
            keys = cat(cache, k) [bf16]; span [max(0,pos0-512), pos0+512)
            mask = tril(T=512 × Tt, offset=(Tt−T)) → causal     # model.py:105
            o = sdpa(q_bf16, k_bf16, v_bf16, mask)               # bf16
            y = rmsnorm(mixnorm.w, out @ Wo)   [out-linear autocast bf16; norm computes f32, returns bf16]
            x += y                                # fp32 += bf16 → fp32 (promotion)
    — RET: q,k l2(f32), v f32; a,b,lc as §1.3 [autocast DISABLED for all state math, retention.py:95]
            att = (qh_f16 @ kh_f16ᵀ).f32          # explicit fp16 GEMM, fp32 accumulate   retention.py:110
            M   = (att * A * b).to_f16            # retention.py:113
            intra = (M_f16 @ v_f16).f32           # retention.py:114
            inter = (qh * exp(lc)) @ S            # fp32 GEMM (B,H,C,dh)×(B,H,dh,dh)      retention.py:115
            out_chunk = intra + inter (f32)       # buffer pre-allocated fp32             retention.py:93,116
            tot = exp(lc_last); wi = b·exp(lc_last − lc)                                  retention.py:117-119
            S = tot⊗S + (k·wi)ᵀ @ vh              # fp32 GEMM → (B,H,dh,dh)               retention.py:120
            g = sigmoid(gate_o(x_f32_of_h)); y = rmsnorm(mixnorm.w, outproj(out·g))   # retention.py:122-123, all fp32 after explicit float()
                                                                                          then y.f32 → .to(x.dtype)
            x += y
    mlp as decode but autocast bf16 (Linear b16, GELU bf16, out bf16); x += m (promotion to fp32)
  logits_chunk = head(rmsnorm(norm.w, x))         # autocast bf16 linear; last chunk keeps final row .float()
  pos += 512
```

Chunk-local math (per 128-token sub-chunk, retention.py:92-120):
```
pad T to multiple of 128 with ZERO vectors
cs  = clamp_min(a,1e-6).log().cumsum(dim=T)            # (B,Tp,H) global log-cumsum
lc  = cs[:, s:e] − cs[:, s−1]                          # chunk-local (B,128,H)
ah  = exp(lc)                                          # decay chunkstart→j
Dm[i,j] = lc[i] − lc[j];  A = exp(Dm.masked_fill(¬tril, −1e4))   # MASK BEFORE EXP (else NaN)
att = qh16 @ kh16ᵀ   (|att|≤1 because q,k l2-normalized → fp16-safe)
M   = att · A · b_j   → f16
intra = M @ vh16;  inter = (qh·ah) @ S
out = (intra+inter).reshape → f32
tot = exp(lc[:,-1]);  wi = b·exp(lc[:,-1] − lc)        # write decay
S = tot·S + (kh·wi)ᵀ @ vh
```

### 1.3 Constant state budget (derived, verified vs code)

| Component | Formula | Size (B=1) |
|---|---|---|
| Retention S ×14 layers | 14 × 16×64×64 × 4B | **3.67 MB** fp32 |
| Attn rolling K/V ×6 layers | 6 × 2 × 16×512×64 | 12.58 MB bf16 (prefill mode) / **25.17 MB** fp32 (decode mode, post-C4 promotion) |
| **Total O(1) context** | | **16.2 MB (prefill-mixed) / 28.8 MB (decode fp32)** — independent of ingested tokens |
| RoPE positions | unbounded ingested count; per-chunk table 512×32 f32 | negligible (regenerated per chunk / per decode step) |

Note: brief said "constant 4MB state" — real number is 16–29 MB (retention part is 3.7 MB). Ingest is still O(1) memory; VRAM headroom on 4 GB is fine (§5.3).

### 1.4 Ops that are "awkward" — the real list (much shorter than the brief expected)

| Op | Where | Rust difficulty |
|---|---|---|
| log-cumsum along T (per head) | retention.py:92 | Medium. candle's generic `cumsum` is a triu-matmul (`tensor.rs::cumsum`) and its CUDA version has a memory-leak issue (#1599). Plan: implement the two-pass scan ourselves — interior C=128 cumsum via a constant (128,128) lower-tri matmul + carried base (algebraically identical; fp32 reassociation diff ≪ parity tolerance). |
| fp16 matmul with fp32 accumulate (att/intra) | retention.py:107-114 | Easy on CUDA (cublasLt fp16/F32-acc — same semantics as torch). On CPU: **emulate** — round operands via `half::f16` then run f32 gemm; same math as torch CPU f16 matmul. Do NOT rely on candle CPU f16 matmul. |
| Dense S update/read, outer product | retention.py:137-138 | Trivial (batched small gemms on (16,64,64)). |
| bf16-autocast semantics per-op | model.py:207 | No framework autocast — pin dtypes per-op explicitly per §1.2 table. This is the main parity risk (see §4.4). |
| Mutable per-layer state | model.py:149-167 | Functional style: `S' = tot*S + (k·wi)ᵀ@v` returns new tensor; no in-place graph hazards anywhere. |
| **Non-issues** | — | No scatter, no hash tables, no double-dhashed cuckoo read, no exotic indexing (C1). RoPE is half-split style (NeoX), base 1e4 — deterministic table. |

### 1.5 Layer shape table (decode, B=1) — for kernel sizing

| Tensor | Shape | GEMM FLOPs/token |
|---|---|---|
| embed lookup | (1024) gather from (32000,1024) | 0 |
| qkv / mix.qkv | (1,1024)×(1024,3072) | 6.3 M |
| attn out / ret out / gate_o | (1,1024)×(1024,1024) | 2.1 M each |
| S update+read | (16,64,64) elementwise + 2 small gemm | ~0.7 M |
| mlp up/down | (1,1024)×(1024,4096) + (1,4096)×(4096,1024) | 16.8 M |
| head (tied) | (1,1024)×(1024,32000) | 65.5 M |
| **Total** | | **≈ 0.60 GFLOP/token** ✓ (=2×299.6M) |

---

## 2. FRAMEWORK DECISION

### 2.1 Candidate comparison (criteria: custom retention ops w/ mutable state on CUDA+CPU, parity risk vs libtorch, maintenance for 1 engineer, binary/deploy size)

| Criterion | tch-rs | candle | burn | ONNX Runtime (export) | wgpu custom |
|---|---|---|---|---|---|
| CUDA maturity | ★★★★★ libtorch, same kernels as the Python baseline (near-zero GPU parity risk) | ★★★★ cublasLt gemm (f32/f16/bf16), kernel set adequate; some gaps (cumsum leak #1599) | ★★★ own CUDA backend, kernel coverage thin for scans/window-SDPA | ★★★★ (ORT CUDA) | ★ (months of work) |
| CPU fallback | ★★★★★ identical quality | ★★★★ gemm-crate; f16 CPU gemm weak → must emulate fp16 rounding (planned) | ★★★ | ★★★★ | ★ |
| Retention ops expressible | good — eager ops, loops in Rust fine | good — eager per-op; custom small ops (rope, gelu, scan) hand-write, ~300 LOC | possible, more glue | **bad** — chunked python loop needs unrolled graph (T=512 × 14 blocks → massive graph) or Scan (slow); fp16/emulate casts inside graph painful | n/a |
| Parity-to-python | ★★★★★ (same libtorch ABI + kernels as the .pt's home runtime) | ★★★ (different kernels → 1e-6..1e-3 diffs; accept with staged parity gate) | ★★ | ★★ (exporter fidelity + autocast replication) | ★ |
| Build/deploy size | libtorch CUDA on Windows ≈ 2-3 GB download (torch-sys build.rs auto-zip; torch_cuda.dll ~1GB — TorchSharp docs quantify) | **~30-50 MB binary** + cudart/cublas DLLs (~250 MB from CUDA toolkit); needs nvcc at build time | ~50 MB | ORT dll ~200-600 MB + exporter maintenance | minimal |
| Maintenance (solo) | medium (verbose unsafe-ish API, C++ dep tracking) | ★★★★ (pure Rust, native safetensors/mmap, idle-API churn risk but small API) | medium | exporter every time model.py changes — the killer | low effort? no — huge |
| No Python at runtime | yes | yes | yes | yes | yes |

### 2.2 VERDICT

**candle (pure Rust) as the shipped engine, with a dev-only tch-rs checker retained as parity insurance.**

Justification:
1. **Ops fit**: the real retention graph (C1) needs only matmul/elementwise/small-scan — candle covers it; the only real gaps (custom cumsum, fp16-CPU emulation, pinned dtype prefill) are ≤ ~500 LOC we own anyway and would own in *any* framework.
2. **Edge story**: pure-Rust binary + mmap safetensors (candle's origin artifact format) + small DLL set — vs a ~2-3 GB libtorch runtime on a 4 GB edge box.
3. **Parity strategy**: strict gate is on CPU↔CPU (Phase 1, both sides fp32; expect ≤1e-5 raw diff, commit ≤1e-3 on logits) where candle and torch agree closely. GPU parity is Tier-B (informational, ≤~1e-2 on bf16-prefill logits is expected and acceptable; decode fp32 on GPU via cublasLt stays ≤~1e-5). If candle stalls >1 week on a CUDA blocker (perf or kernel), the model code is re-instantiated behind tch-rs (API surface of the engine crate is framework-agnostic at the `RunState` level) — documented Plan B, not a rewrite.
4. burn / ONNX / wgpu rejected for parity + export-maintenance + effort reasons as tabled.

### 2.3 Checkpoint path: pickle → safetensors (one-time, python, CPU-only)

`scripts/export.py` (~150 LOC):
1. `torch.load(ckpt, map_location="cpu", weights_only=True)` (validated to work on this repo's pickles with torch 2.14.1).
2. Take `blob["model"]` → drop `head.weight` (tied duplicate; drop saves 128 MB), `embed.weight` kept once → loader re-ties (model.py:131).
3. Reject non-305m configs by shape sniff (embed dim ≠ 1024, 20 blocks, gamma(16) present); print a config JSON (`n_layers, attn_layers, d_model, n_heads, mlp, vocab, window, chunk, gamma_lo/hi, step`).
4. `safetensors.torch.save_file` → `dk-305m.safetensors` (~1.20 GB fp32). safetensors requires non-shared storage → `deepcopy(embed)` before save (tied weights share storage).
5. Only fp32 save now (optional bf16 mirror later); **4-bit quantization happens at Rust load-time** (§2.4), so a single master artifact serves all modes.

### 2.4 Quantization plan (edge option)

| Mode | Storage | Size | Expected decode tok/s (RTX 3050 / desktop 8C CPU) | Parity |
|---|---|---|---|---|
| fp32 (canonical) | fp32 | 1.198 GB | ~100-160 / 12-18 | Tier-A (≤1e-3) |
| fp16 (per-tensor) | fp16 | 0.6 GB | ~150-250 / n/a (CPU fp16 slow) | Tier-B borderline (skip on CPU) |
| **q4_0 group-32** (absmax scale f16 per 32 elems, nibble codes, midpoint 8 — llama.cpp-style) | 4.5 bpw | **~168 MB** | ~200-400 (launch-bound) / 40-70 | Lossy (Tier-C; MLP 70% of params quantized first if partial mode wanted) |

Loader: mmap safetensors → slice-copy into typed storage; q4_0 = one vectorized pass at load (~1-2 s CPU), no separate artifact. GPU q4 = per-block dequant kernel into fp16 gemv (phase 3).

---

## 3. TOKENIZER

**Verdict: the `tokenizers` Rust crate loads this JSON as-is.** The Python `tokenizers` package is literally ctypes/PyO3 bindings over that same Rust crate, and the file is the standard serialized form (validated properties of `X:\Ai\data\mmap\tokenizer-32k.json` — same file also exists under `data/kaggle-line/`):

- `version: "1.0"`, `model.type: BPE`, vocab 32000 (`[EOS]` is id 0 in vocab), `byte_fallback: false`, `dropout: null`, `ignore_merges: false` (tokenizers 0.23 supports this field/None behavior; pin crate ≥ 0.20 to have `ignore_merges`).
- `pre_tokenizer: ByteLevel {add_prefix_space:false, use_regex:true}`, `decoder: ByteLevel`, `normalizer: null`, `post_processor: null`; `added_tokens: [{id:0, content:"[EOS]", special:true}]`.

Notes/gotchas for the wrapper (`dk-tok`, ~120 LOC):
1. `Tokenizer::from_file(path)` → `encode(text, /*add_special_tokens*/ true)` is safe here (post_processor is null → nothing added) — matches `infer.py:102` behavior.
2. `[EOS]` special: decode([0]) returns... decoder is ByteLevel; python `infer.py:62-65` checks EOS **before** printing piece, ordering replicated in CLI only.
3. **Lossy per-token decode**: python does `tok.decode([cur])` one token at a time (`infer.py:64`) → a token ending mid-UTF-8 becomes U+FFFD via `decode_chain`'s `from_utf8_lossy` (byte_level.rs:170). To be output-identical with infer.py, run per-token decode; ALSO offer `--clean-stream` that accumulates the whole generated byte stream and decodes once (superset, prettier).
4. vocab ids are u32; tokenizer JSON is 12.6 MB — loads <50 ms.
5. Reference behavior for special strings: interactive text path appends `"\n"` before encode (`infer.py:125`) — CLI replicates.

---

## 4. CRATE DESIGN

### 4.1 Workspace layout

```
X:\Ai\rust-engine\
├─ Cargo.toml                    # [workspace] resolver=2 members=[crates/*]
├─ crates\
│  ├─ dk-core      (~1.6k LOC)   # ops + engine loop + RunState + sampling
│  ├─ dk-loader    (~400)        # safetensors mmap, dtype/quant, config sniffer
│  ├─ dk-tok       (~120)        # tokenizers wrapper (encode/decode, [EOS], lossy stream)
│  ├─ dk-cli       (~450)        # REPL binary (dk.exe) mirroring infer.py commands
│  └─ dk-parity    (~300)        # parity harness binary (reads reference dump, diffs)
├─ scripts\
│  ├─ export.py                  # one-time torch pickle → safetensors (§2.3)
│  ├─ parity_ref.py              # python reference dump (stages × tensors → .bin)
│  └─ bench_py.py                # python baseline: prefill KB/s + decode tok/s measurement
└─ DESIGN.md
```

Candle deps: `candle-core` (+`cuda` feature flag optional), `candle-nn` (ops), `tokenizers`, `safetensors`, `memmap2`, `half`, `anyhow`, `clap`, `tracing`. No `tokio` needed (sync engine; threads optional).

### 4.2 API sketch

```rust
pub enum DeviceSel { Auto, Cpu, Cuda(usize) }
pub enum WeightDtype { F32, F16, Q4 }          // decode compute dtype

pub struct LoadOpts {
    weights: PathBuf,           // .safetensors
    tokenizer: PathBuf,         // tokenizer-32k.json
    device: DeviceSel,
    weight_dtype: WeightDtype,  // F32 = parity mode
    batch_limit: usize,         // 1 (single stream, parity + focus)
}

pub struct RunState {
    pos: u64,                                   // absolute RoPE position (infer.py:33-34,66-67)
    ret: [SMatrix; 14],                         // (16,64,64) fp32 each  → 3.67 MB
    attn: AttnCache,                            // 6 × {k,v (16,512,64)} — Bf16 variant then Fp32 (C3/C4)
    last_logits: Logits,
}

pub struct Engine { /* model weights (mode-dependent storage), tokenizer, device, opts */ }

impl Engine {
    pub fn load(opts: LoadOpts) -> Result<Engine>;
    pub fn reset(&mut self);                                     // zero-seed states (retention.py:82-83)
    pub fn prefill_bytes(&mut self, bytes: &[u8],
                         on_chunk: impl FnMut(PrefillInfo)) -> Result<&Logits>;
    pub fn prefill_file(&mut self, path: &Path, cb) -> Result<&Logits>;   // lossy-utf8 read (infer.py:101)
    pub fn prefill_text(&mut self, text: &str, cb) -> Result<&Logits>;   // CLI <text> appends '\n' (infer.py:125)
    pub fn step(&mut self, tok: u32) -> Result<&Logits>;          // O(1) decode step
    pub fn generate(&mut self, args: GenArgs, sink: &mut dyn FnMut(&GenPiece))
                    -> Result<Vec<u32>>;                          // temp/topk/stop-on-[EOS] (infer.py:55-72)
    pub fn save_state(&self, path: &Path) -> Result<()>;          // "ctx.dks" §4.3
    pub fn load_state(&mut self, path: &Path) -> Result<()>;
    pub fn stats(&self) -> EngineStats;                           // context tokens, state MB (infer.py /stats)
}
pub struct GenArgs { n: usize, temp: f32, topk: usize /*0=off*/, stop_on_eos: bool /*id 0*/ }
```

`Engine::load` fails loudly on config sniff mismatch (wrong d_model/layers/heads/vocab) and prints the inferred config + `step` (from exporter metadata sidecar `dk-305m.json`).

Threading model (phase ordering):
- Phase 1: fully synchronous. Candle CPU matmuls parallelize internally via the `gemm` crate's own threading.
- Phase 2: single CUDA stream (torch semantics preserved; Order Q-1 below). Prefill chunk → H2D upload of next 512 ids on one extra thread with pinned buffer (overlap), still serialized inside the engine.
- Phase 3 (optional): ingest thread pipelines `read → encode → upload` behind `crossbeam-channel`; never touches state math.

### 4.3 State serialization ("ctx.dks", §4.2 save/load)

```
magic "DKST"  u32 version=1
u32  config_crc   (sniffed config: dims/layers/mix/head)
u64  pos
u32  kv_dtype     (0=bf16,1=f32)                       — reflects C3/C4 phase
f32_vec      ret[14]   (16,64,64)                     — 3.67 MB
{bf16|f32}_vec   attn k[6], v[6]  (16,512,64)        — 12.6/25.2 MB
u64  [reserved rng seed for sampler continuity]
```
≈ 16-29 MB, <100 ms save/load. Correctness gate: after `save_state` → `reset` → `load_state`, next 100 greedy tokens must byte-match pre-save stream (poses as parity test P-4).

### 4.4 Parity-test plan (strict, staged)

Reference generation (`scripts/parity_ref.py`, CPU, fp32, torch 2.14.1):
- Fixture: fixed ids (not text!) — `ids = torch.arange(0,32000).repeat…` deterministic pseudo-shuffled 6000 tokens + 512-token text-sample ids — **ids, not strings**, so no tokenizer-version drift.
- Stage dumps (fp32 `.bin`, little-endian, one index JSON): per-block logits after prefill; retention S after each block; attn caches after prefill; then 100 `step_token` iterations with **python-chosen argmax ids fed back** (dumps per-step logits top-16, argmax deltas, S matrices every 10 steps; full 32000 logits for steps 0,1,99).

Engine runs `dk-parity`:
- **P-1 (Tier-A, must pass)**: prefill over the same 6000 ids → per-stage S diff ≤1e-4, final logits max|Δ| ≤ **1e-3** vs python (CPU↔CPU, both fp32; expected raw ≈1e-6 from gemm reassociation).
- **P-2 (Tier-A, must pass)**: 100 forced-id decode steps → logits ≤1e-3 every step; argmax sequence identical.
- **P-3 (informational)**: prefill in bf16 mode (GPU path semantics) — expected 1e-3..1e-2 (bf16 rounding); no gate, report only.
- **P-4**: state save/load round-trip stream equality (§4.3).
- **P-5**: GPU parity report (candle-CUDA vs torch-CUDA reference dump generated on the 3050 box): decode fp32 ≤3e-3 hoped; bf16-prefill ≤1e-2 report.
- Isolation tooling: harness replays state-by-stage (start mid-stream from dumped S + pos) so a divergence is bisected to a single block/layer first time it exceeds threshold.

Failure-class mitigations: fp16 att/intra CPU emulation uses `half` rounding before f32 gemm (mathematical twin of torch CPU f16 matmul); bf16 prefill pinged per-op (§1.2); cumsum implemented as tril-matmul accumulation w/ two-pass scan — documented ~1e-6 reassociation slack inside the 1e-3 envelope.

### 4.5 Weight loading

- `safetensors::SafeTensors::read_metadata` + `memmap2::Mmap` → zero-copy f32 slices; per-tensor `Tensor::from_slice` copies into the device:
  - CPU: fp32 copy (1.2 GB, ~1-2 s warm cache); Q4 conversion single pass (~1-2 s).
  - CUDA: H2D upload (PCIe ~6-8 GB/s → ~0.3 s) + optional on-device q4 repack.
- Loader re-ties `head = embed` (C2), validates gamma == `log_spaced_gamma` recompute at 1e-7 (validates exporter didn't mangle buffers), zero-fails on enum layer sniff.

---

## 5. PERFORMANCE PLAN

### 5.1 Why python is 7-20 tok/s (observed), and where the 4-7× comes from

- ~500 eager ops/token × (python call + torch dispatch ≈ 3-8 µs each) + `torch.cuda.synchronize()`-free async queue of tiny kernels + per-token `.item()`-ish syncs in `_pick(topk/multinomial)` + per-token decode/print (`infer.py:64`). Kernel time itself is tiny (§1.5 = 0.6 GFLOP) → **dispatch-bound**, not memory- or FLOP-bound. The naive fp32 memory floor on a 3050 (168 GB/s / 1.2 GB weights) is ~7.2 ms/token ≈ 139 tok/s — python is ~10× under it.
- Rust wins come from: (a) no interpreter — ~230-250 launches/token candles ≈ 1.2-2.0 ms; (b) fused micro-kernels where trivial (rope, l2+scale, gate-sigmoid block, rmsnorm) cutting ~40% of launches; (c) optional custom `.cu` for `ret_step` (S update+read, 16×64×64) collapsing ~14 launches → 1 (phase 2.5, ~250 LOC).
- Prefill batching: chunked approach already fixed at 512 → GEMM-shaped work; ingest of a 1 MB text ≈ 250k tokens ≈ 490 chunks × 307 GFLOP.

### 5.2 Targets (RTX 3050 4GB, desktop variant: 9.1 TFLOP fp32, ~18 TFLOP fp16 tensor, 168 GB/s)

| Mode | Decode (tok/s) | Prefill throughput | Notes |
|---|---|---|---|
| Python baseline (current) | 7-20 | TBD — measure in Phase 0 (`bench_py.py`); historically RAM- and op-bound; est 3-15 KB/s | ground truth for the 4-7× claim |
| Rust CPU fp32 | 12-18 | 1-3 KB/s (0.6 GFLOP/token; ≈300 GFLOPS 8C gemm) | CPU fallback parity mode |
| Rust CPU q4 | 40-70 | 8-15 KB/s | dequant-on-gemv |
| Rust CUDA fp32 | **100-160** | 30-60 KB/s | mem-bound floor 139 tok/s |
| Rust CUDA fp16 | 150-250 | 60-110 KB/s | bf16-prefill/Tier-B |
| Rust CUDA q4 | 200-400 | 90-160 KB/s | launch-bound; CUDA-graph / fused paths bleed up |

**Committed acceptance target: ≥30 tok/s decode on RTX 3050 in fp32 parity mode** (conservative: ≥3× python while keeping exact dtype semantics); fp16 target ≥60; stretch ≥100. Prefill target ≥3× measured python MB/s on GPU.

Compute sanity: prefill GPU = 307 GFLOP/chunk ÷ ~6 TFLOPS effective bf16 ≈ 51 ms/chunk → **~160 KB/s**; measured python baseline will likely be ≤10 KB/s → 10-16× plausible; stated conservative commit is the 3×.

### 5.3 VRAM budget (4 GB cap)

| | fp32 mode | fp16 | q4 |
|---|---|---|---|
| Weights | 1.198 GB | 0.6 GB | 0.17 GB |
| Retention state | 3.7 MB | same | same |
| Attn cache (fp32 decode) | 25 MB | 25 MB | 25 MB |
| Prefill peak activations (512, bf16) | ~120-200 MB | ~80 MB | ~80 MB |
| CUDA ctx + workspace + fragmentation | ~400-600 MB | same | same |
| **Total** | **≈1.9-2.0 GB** ✓ | ≈1.1 GB | ≈0.7 GB |

No overflow risk: nothing approaches 4 GB; prefill chunking bounds activation size.

---

## 6. VALIDATION AGAINST CURRENT PHASE + PYTHON-SIDE QUIRKS TO REPLICATE EXACTLY

Design matches the code as read (all §1 tables derived from the actual files, confirmed against checkpoint tensors). The brief's "cuckoo-tensor hash state / hash-increment / double-dhashed cuckoo read" description does **not** correspond to any code in the repo (verified by grep; the retention state math is a plain gated delta rule) — if that was a planned future revision, it is out of scope for this blueprint and can be added as a separate op module later without touching the crate architecture (single trait boundary `class MixLayer`).

Exact replication requirements (each maps to a file:line):

- **Q-1 S-update order**: `S = a·S + b·(k⊗v)` BEFORE the read `o = q@S` — retention.py:137-139. Do not fuse into a decay-then-read trick.
- **Q-2 read-uses-fresh-state** in decode; prefill `inter` uses S decayed to j (`qh·ah @ S`) with write-decay wi = b·exp(lc_last − lc) — retention.py:115,118-120 (asymmetric formulas; port each verbatim).
- **Q-3 prefill ≠ decode attn span** (C5): prefill keys span `[max(0,s−512), e)` (model.py:59-64, 101-108); decode trims to last 512 (model.py:85-87).
- **Q-4 state seed = zeros** when states=None (retention.py:82-83,134-135; model.py:159-160).
- **Q-5 log-clamp**: `a.clamp_min(1e-6).log()` before cumsum (retention.py:92) — a=0 must not poison log; keep 1e-6 exactly.
- **Q-6 mask-before-exp**: `exp(Dm.masked_fill(¬tril, −1e4))` (retention.py:112) — not `where(tril, exp(Dm), 0)`.
- **Q-7 fp16 att/intra with f32 state** (retention.py:105-120) and l2norm denominator `‖x‖ + 1e-6` (NOT inside the sqrt; retention.py:39-40).
- **Q-8 RMSNorm**: fp32 compute, `rsqrt(mean(x²)+eps)`, eps=1e-6, weight in f32, cast back to input dtype (retention.py:32-36); appears 3× per block (mix outputs normed BEFORE residual add — model.py:152-154,167-168, retention.py:123).
- **Q-9 gamma buffer**: `log_spaced_gamma(16, 0.90, 0.999)` = `torch.logspace(log10(0.9), log10(0.999), 16)` (retention.py:43-44); checkpoint value matches to <1e-7 (validated). Kept in artifacts; loader asserts.
- **Q-10 gates have bias** (gate_a/b: nn.Linear default) vs qkv/out/gate_o/mlp without (model.py:49-50,117-119; retention.py:59-63).
- **Q-11 tied head** (model.py:131): project with `embed.weight` transpose; promote nothing to fp16.
- **Q-12 RoPE half-split** (NeoX-style x1 = first half, x2 = second half; out = [x1c − x2s, x1s + x2c]), base 1e4, dh=64, absolute positions incl. decode pos from stream counter (model.py:26-38; infer.py:66-67).
- **Q-13 GELU = exact erf** (`nn.GELU()` default, model.py:118) — do not substitute tanh-approx (changes parity ~1e-3-level).
- **Q-14 two numeric modes** (C3): decode pure fp32; prefill bf16 autocast with the exact per-op dtype chain in §1.2 — including bf16-rounds at each linear output and f32 buffers for retention scan (`retention.py:93`), and post-norm `y.to(x.dtype)`.
- **Q-15 bf16→fp32 cache promotion on first decode step** (C4, infer.py:66 → model.py:82-84).
- **Q-16 prefill seeds via forward(states=…) not step loop** (model.py:143 signature, 198-222) — 512-chunked even mid-file; pos accumulates across files (infer.py:33-34).
- **Q-17 sampling semantics** (infer.py:43-52): temp≤0.01 → argmax; else softmax(lg/temp) fp32 → top-k (k<32000) → renormalize → multinomial (stochastic; parity is logits + forced-id stream, not RNG).
- **Q-18 [EOS] = id 0** (tokenizer JSON added_tokens; prefill-vocab also contains it as token 0 — it is a normal vocab entry, not an invented special); stop check happens before printing the piece (infer.py:62-65 ordering).
- **Q-19 file → text ingest is lossy-utf8** (`open(...errors="ignore")`, infer.py:101) and whole-file-at-once encode then 512-chunk prefill inside the model (model.py:206-208). Rust streaming ingest must either hold whole files (up to ~2 GB acceptable, matches python) or split at regex-boundary-safe points; exact per-batch token equality only guaranteed for whole-file reads — document as behavioral difference for very large streaming files.
- **Q-20 DataParallel**: train-time wrapper is transparent (loop.py:111-126); checkpoint stores the plain module state_dict (loop.py:47-49) — exporter consumes `blob["model"]` directly (validated on log19 ckpt).
- **Q-21 older configs exist** (archive_v1/v2/domain = 96M 768-config with **different naming** in `domain/ckpts/latest.pt` which has zero `blocks.*.mix.qkv` keys) — exporter rejects/flags; palette of supported configs limited to shapes actually matching model.py.

---

## 7. EFFORT PLAN (solo engineer)

| Phase | Scope | Deliverables | LOC (est.) | Effort |
|---|---|---|---|---|
| **0** — Exporter + parity harness | export.py (pickle→safetensors+config sidecar), parity_ref.py (staged dump binaries), bench_py.py (python prefill/decode baseline), fixtures | `dk-305m.safetensors` (1.20 GB), `ref.bin` set, baseline numbers | ~350 | 0.5-1 day |
| **1** — CPU engine parity | dk-loader (mmap + sniff + tie + Q4-free first), dk-tok, dk-core CPU (rmsnorm, rope, erf-gelu, fp16-attr emulation, manual SDPA, retention chunk/step per §1.2), engine loop + checkpoint of RunState, dk-parity runner P-1/P-2, smoke REPL | Tier-A parity green (≤1e-3); CPU 12-18 tok/s | ~2.6-3.0k | 4-5 days |
| **2** — CUDA | candle `cuda` feature; bf16 prefill path (pinned dtypes), fp32 decode on cublasLt; f16 att/intra true kernels; custom cumsum/scan; fused ret_step .cu (optional); measured VRAM + stream timings | ≥30 tok/s fp32, ≥60 fp16; VRAM ≤2 GB | +0.7-1.2k (+~250 .cu) | 3-4 days |
| **3** — Q4 + polish | load-time q4_0 (group 32, absmax-f16 scale, midpoint nibble) + dequant gemv kernels (CPU + GPU); state save/load; CLI REPL + streaming ingest; packaging (DLL list, README); P-4/P-5 | shippable edge binary; release bundle | +0.9-1.3k | 3-4 days |

**Totals: ~4.6-5.9k LOC, 10-14 working days (2.5-3 weeks calendar solo at ~50% focus).**
Critical path risk register: candle CUDA kernel gaps (→ Plan B tch-rs swap, ~+3-4 days), bf16-prefill Tier-B drift beyond 1e-2 (→ investigate rounding site, harness stage-bisection), Windows CUDA toolkit build for candle-kernels-nvcc (one-time env setup documented in Phase 2 README).

---

## 8. FINAL VALIDATION — architectural decisions grounded in python file:line

| Decision | Grounded in |
|---|---|
| 20 layers, ATTN={3,5,8,11,14,16}, VOCAB=32000, WINDOW=512 | model.py:14-23; checkpoint log19 step11500 (gamma at exactly [0,1,2,4,6,7,9,10,12,13,15,17,18,19]) |
| d=1024, H=16/16, dh=64, MLP=4096 | retention.py:13-20; checkpoint qkv (3072,1024), gate_a (16,1024), mlp.0 (4096,1024) |
| Gated delta-rule retention, dense (16,64,64) state, no hash | retention.py:47-51 (docstring formula), 77-124 (forward), 126-145 (step); repo-wide grep: zero cuckoo refs |
| Decode = pure fp32, prefill = bf16 autocast | infer.py:30-41 (no autocast around step_token), model.py:207 (autocast in prefill) |
| Per-op dtype chain prefill (§1.2) | model.py:206-221 + retention.py:105-120 explicit casts |
| bf16→fp32 cache promotion at decode start | model.py:82-84 (torch.cat promotion) × infer.py:66 |
| State seeded zeros when None | retention.py:82-83, 134-135; model.py:159-160 |
| Chunk C=128 scan, clamp 1e-6, mask-before-exp | retention.py:21, 92, 111-112 |
| fp16 att/intra tuning rationale (|att|≤1) | retention.py:105-114 comment |
| S-update-then-read order | retention.py:137-139 |
| Mix output normed before residual (3 norms/block) | model.py:150-154; retention.py:123; model.py:168-169 behavior |
| Head tied to embed | model.py:131 (S6 fix comment) |
| RoPE half-split, base 1e4, dh=64, per-step pos | model.py:26-38, 77-79; infer.py:66-67 pos accumulator |
| Prefill 512-chunk seeding API (unlimited files) | model.py:198-222, 143 (S8 forward signature); infer.py:33-34 |
| Attn decode cache trim-to-512 (Q-3 span divergence) | model.py:85-87 vs 101-108 |
| Sampling: temp/topk/EOS(0) | infer.py:43-52, 61-64; tokenizer JSON `added_tokens id 0` |
| Interactive '\n' convention | infer.py:125 |
| Checkpoint pickle shape {step,loss,model,opt} | train/loop.py:46-49 |
| Exporter skips optimizer state | loop.py:48 ("opt" present in ckpt; not needed at inference, validated in load) |
| Tokenizers crate loads JSON as-is | tokenizer-32k.json structure + tokenizers crate (ByteLevel pre/decoder, added_tokens, ignore_merges) — checked against tokenizers source docs.rs |
| candle cumsum gap + leak workaround → custom scan | candle-core docs (cumsum = triu matmul), GitHub issue #1599 |
| tch-rs size claim (~2-3 GB CUDA install) | torch-sys build.rs (libtorch-win-shared-with-deps zip pipeline), TorchSharp DEVGUIDE quantification |
| VRAM budget numbers | §1.5/§5.3 arithmetic from checkpoint shapes (299.6M params) |

**Blueprint status: DONE — validated. Next step when implementation starts: Phase 0 scripts (export.py → parity_ref.py → bench_py.py), then Phase 1 CPU parity loop with the stage-bisection harness from day one.**
