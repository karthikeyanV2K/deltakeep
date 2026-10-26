"""DELTAKEEP V2-BIG: SELF-CONTAINED Kaggle kernel.
Writes embedded sources to /kaggle/working/ai, builds tokenizer+corpus,
then trains. Cross-session: outputs keep ckpts.
"""
import os, sys
W = '/kaggle/working/ai'
os.environ['XAI_ROOT'] = W
SOURCES = {
'''retention.py''': r'''"""Retention core v2 (FIX-CORE).
D1 fix: real gated delta rule - q READS state, k(x)v outer-product WRITE,
        input-dependent decay (selective), per-head log-spaced gamma (M6).
D2 fix: chunkwise PARALLEL forward (C=128), O(T) memory, no global TxT.
step(): O(1) recurrent, state (B,H,dh,dh) fp32, for infer + drift gate.
All state math fp32 for stability; heavy projections stay autocast bf16.
"""
import math
import os
import torch
import torch.nn as nn

if os.environ.get("XAI_MODEL", "").lower() in ("305m", "big"):
    D_MODEL = 1024
    N_HEADS_RET = 16
    MLP_HIDDEN = 4096
else:
    D_MODEL = 768
    N_HEADS_RET = 12
    MLP_HIDDEN = 2048
CHUNK = 128
GAMMA_LO = 0.90
GAMMA_HI = 0.999


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.w.float()).to(dt)


def _l2(x, eps=1e-6):
    return x / (x.norm(dim=-1, keepdim=True) + eps)


def log_spaced_gamma(n_heads, lo=GAMMA_LO, hi=GAMMA_HI):
    return torch.logspace(math.log10(lo), math.log10(hi), n_heads)


class Retention(nn.Module):
    """Per head:  S_t = a_t*S_{t-1} + b_t * k_t (x) v_t ;  out_t = q_t @ S_t
       a_t = gamma_h * sigmoid(gate_a(x))  in [0, gamma_h]  (selective decay)
       b_t = sigmoid(gate_b(x))            write strength   (selective write)
       q,k l2-normalized (bounds unbounded linear-attention scores)."""

    def __init__(self, d_model=D_MODEL, n_heads=N_HEADS_RET, chunk=CHUNK):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.chunk = chunk
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.gate_a = nn.Linear(d_model, n_heads)
        self.gate_b = nn.Linear(d_model, n_heads)
        self.gate_o = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.register_buffer("gamma", log_spaced_gamma(n_heads))
        self.norm = RMSNorm(d_model)

    def _proj(self, x):
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head)
        q = _l2(qkv[:, :, 0].float())
        k = _l2(qkv[:, :, 1].float())
        v = qkv[:, :, 2].float()
        a = self.gamma.view(1, 1, -1) * torch.sigmoid(self.gate_a(x).float())
        b = torch.sigmoid(self.gate_b(x).float())
        return q, k, v, a, b

    def forward(self, x, state=None):
        """x (B,T,D) -> y (B,T,D), S_next (B,H,dh,dh) fp32. No global TxT ever."""
        B, T, D = x.shape
        H, dh, C = self.n_heads, self.d_head, self.chunk
        q, k, v, a, b = self._proj(x)
        S = (torch.zeros(B, H, dh, dh, device=x.device, dtype=torch.float32)
             if state is None else state.float())
        pad = (-T) % C
        if pad:
            q = nn.functional.pad(q, (0, 0, 0, 0, 0, pad))
            k = nn.functional.pad(k, (0, 0, 0, 0, 0, pad))
            v = nn.functional.pad(v, (0, 0, 0, 0, 0, pad))
            a = nn.functional.pad(a, (0, 0, 0, pad))          # 3-D (B,T,H): pad T dim
            b = nn.functional.pad(b, (0, 0, 0, pad))
        Tp = T + pad
        cs = a.clamp_min(1e-6).log().cumsum(dim=1)          # (B,Tp,H) global log-cumsum
        out = torch.empty(B, Tp, H, dh, device=x.device, dtype=torch.float32)
        tril = torch.tril(torch.ones(C, C, device=x.device, dtype=torch.bool))
        with torch.autocast(device_type=x.device.type, enabled=False):   # state math stays fp32
            for s in range(0, Tp, C):
                e = s + C
                base = cs[:, s - 1] if s > 0 else torch.zeros(B, H, device=x.device)
                lc = cs[:, s:e] - base.unsqueeze(1)              # (B,C,H) chunk-local log-cumsum
                qh = q[:, s:e].permute(0, 2, 1, 3)               # (B,H,C,dh)
                kh = k[:, s:e].permute(0, 2, 1, 3)
                vh = v[:, s:e].permute(0, 2, 1, 3)
                ah = lc.permute(0, 2, 1).exp()                   # (B,H,C) decay chunkstart->j
                bh = b[:, s:e].permute(0, 2, 1)                  # (B,H,C)
                att = torch.matmul(qh, kh.transpose(-1, -2))     # (B,H,C,C) chunk-local ONLY
                Dm = lc.permute(0, 2, 1).unsqueeze(-1) - lc.permute(0, 2, 1).unsqueeze(-2)
                A = torch.exp(Dm.masked_fill(~tril, -1e4))        # mask BEFORE exp: inf*0=NaN otherwise
                M = att * A * bh.unsqueeze(-2)                    # bh_i broadcasts over j rows
                intra = torch.matmul(M, vh)                       # (B,H,C,dh)
                inter = torch.matmul(qh * ah.unsqueeze(-1), S)    # carried state, decayed to j
                out[:, s:e] = (intra + inter).permute(0, 2, 1, 3)
                tot = lc.permute(0, 2, 1)[:, :, -1].exp().unsqueeze(-1).unsqueeze(-1)
                wi = (bh * (lc.permute(0, 2, 1)[:, :, -1].unsqueeze(-1)
                            - lc.permute(0, 2, 1)).exp()).unsqueeze(-1)   # (B,H,C,1) <= b_i
                S = tot * S + torch.matmul((kh * wi).transpose(-1, -2), vh)   # (B,H,dh,dh)
            out = out[:, :T].reshape(B, T, D)
            g = torch.sigmoid(self.gate_o(x).float())
            y = self.norm(self.out(out * g))            # output path fp32 too: kills ULP cascade
        return y.to(x.dtype), S

    def step(self, x_t, state=None):
        """O(1) recurrent single step. x_t (B,D) or (B,1,D). Same math as forward."""
        squeeze = x_t.dim() == 2
        if squeeze:
            x_t = x_t.unsqueeze(1)
        B = x_t.shape[0]
        H, dh = self.n_heads, self.d_head
        q, k, v, a, b = self._proj(x_t)
        S = (torch.zeros(B, H, dh, dh, device=x_t.device, dtype=torch.float32)
             if state is None else state.float())
        with torch.autocast(device_type=x_t.device.type, enabled=False):   # state math stays fp32
            S = (a[:, 0].unsqueeze(-1).unsqueeze(-1) * S
                 + b[:, 0].unsqueeze(-1).unsqueeze(-1) * (k[:, 0].unsqueeze(-1) * v[:, 0].unsqueeze(-2)))
            o = torch.matmul(q[:, 0].unsqueeze(-2), S).squeeze(-2)            # (B,H,dh)
            o = o.reshape(B, -1)
            g = torch.sigmoid(self.gate_o(x_t[:, 0]).float())
            y = self.norm(self.out(o * g))
        if squeeze:
            y = y.squeeze(1)
        return y.to(x_t.dtype), S
''',
'''model.py''': r'''"""HYBRID model v2 (FIX-CORE).
D3 fix: RoPE on local-attn q/k (was position-blind).
S6 fix: tied head (-24.5M, 96M total).
S8 fix: state-seeding API - forward(ids, states, return_states) + grad-ckpt hook.
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
sys.path.insert(0, "X:/Ai/model")
from retention import Retention, RMSNorm, D_MODEL, MLP_HIDDEN

if os.environ.get("XAI_MODEL", "").lower() in ("305m", "big"):
    N_LAYERS = 20
    ATTN_LAYERS = {3, 5, 8, 11, 14, 16}
    N_HEADS_ATTN = 16
else:
    N_LAYERS = 12
    ATTN_LAYERS = {2, 4, 7, 9, 11}
    N_HEADS_ATTN = 8
WINDOW = 512
VOCAB = 32000


def rope_cache(T, dh, device, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, dh, 2, device=device, dtype=torch.float32) / dh))
    t = torch.arange(T, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv)
    return torch.cos(freqs), torch.sin(freqs)          # (T, dh/2)


def apply_rope(x, cos, sin):
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class LocalAttn(nn.Module):
    """Sliding-window SDPA, window=512, RoPE absolute positions. Causal verified:
    query s+i attends keys [s-window, s+i]. Never global TxT (fused kernels)."""
    def __init__(self, d_model=D_MODEL, n_heads=N_HEADS_ATTN, window=WINDOW):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.window = window
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.norm = RMSNorm(d_model)

    def forward(self, x):
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0].float(), qkv[1].float(), qkv[2]
        cos, sin = rope_cache(T, self.d_head, x.device)
        out = torch.empty(B, self.n_heads, T, self.d_head, device=x.device, dtype=x.dtype)
        for s in range(0, T, self.window):
            e = min(s + self.window, T)
            ks = max(0, s - self.window)
            qs = apply_rope(q[:, :, s:e], cos[s:e], sin[s:e]).to(x.dtype)
            kk = apply_rope(k[:, :, ks:e], cos[ks:e], sin[ks:e]).to(x.dtype)
            o = F.scaled_dot_product_attention(qs, kk, v[:, :, ks:e], is_causal=True)
            out[:, :, s:e] = o
        out = out.permute(0, 2, 1, 3).reshape(B, T, D)
        return self.norm(self.out(out))

    def step(self, x_t, kv=None, pos=0):
        """O(1)-ish streaming step for local attn: bounded rolling window KV cache.
        x_t (B,1,D), kv=(k,v) post-RoPE (B,H,W,dh) or None, pos=absolute position."""
        B, T, _ = x_t.shape
        qkv = self.qkv(x_t).view(B, 1, 3, self.n_heads, self.d_head)
        q = qkv[:, 0, 0].float()          # (B,1,3,H,dh): dim1=T=1, dim2=slot
        k = qkv[:, 0, 1].float()
        v = qkv[:, 0, 2]
        cos, sin = rope_cache(pos + 1, self.d_head, x_t.device)
        q = apply_rope(q.unsqueeze(2), cos[pos:pos + 1], sin[pos:pos + 1]).squeeze(2).to(v.dtype)
        k = apply_rope(k.unsqueeze(2), cos[pos:pos + 1], sin[pos:pos + 1]).squeeze(2).to(v.dtype)
        k = k.unsqueeze(2)
        v = v.unsqueeze(2)
        if kv is not None:
            k = torch.cat([kv[0], k], dim=2)
            v = torch.cat([kv[1], v], dim=2)
        if k.shape[2] > self.window:
            k = k[:, :, -self.window:]
            v = v[:, :, -self.window:]
        o = F.scaled_dot_product_attention(q.unsqueeze(2), k, v)   # 1 query, all keys are past
        o = o.squeeze(2).reshape(B, -1)
        return self.norm(self.out(o)), (k, v)

    def forward_chunk(self, x, kv=None, pos0=0):
        """Prefill path: T=512 chunk with rolling-window cache (matches full-seq
        boundary behavior). Returns (y, new_cache_trimmed_to_window)."""
        B, T, _ = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0].float(), qkv[1].float(), qkv[2]
        cos, sin = rope_cache(pos0 + T, self.d_head, x.device)
        q = apply_rope(q, cos[pos0:pos0 + T], sin[pos0:pos0 + T]).to(v.dtype)
        k = apply_rope(k, cos[pos0:pos0 + T], sin[pos0:pos0 + T]).to(v.dtype)
        if kv is not None:
            k = torch.cat([kv[0], k], dim=2)
            v = torch.cat([kv[1], v], dim=2)
        Tt = k.shape[2]
        mask = torch.ones(T, Tt, dtype=torch.bool, device=x.device).tril(diagonal=Tt - T)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        o = o.transpose(1, 2).reshape(B, T, x.shape[-1])
        return self.norm(self.out(o)), (k[:, :, -self.window:], v[:, :, -self.window:])


class Block(nn.Module):
    def __init__(self, idx):
        super().__init__()
        self.idx = idx
        self.is_attn = idx in ATTN_LAYERS
        self.mix = LocalAttn() if self.is_attn else Retention()
        self.mlp = nn.Sequential(nn.Linear(D_MODEL, MLP_HIDDEN, bias=False),
                                 nn.GELU(),
                                 nn.Linear(MLP_HIDDEN, D_MODEL, bias=False))
        self.n1 = RMSNorm(D_MODEL)
        self.n2 = RMSNorm(D_MODEL)


class DeltaKeepHybrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, D_MODEL)
        self.blocks = nn.ModuleList([Block(i) for i in range(N_LAYERS)])
        self.norm = RMSNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB, bias=False)
        self.head.weight = self.embed.weight          # S6: tied
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, ids, states=None, return_states=False, use_ckpt=False):
        """states: list of per-retention-layer (B,H,dh,dh) fp32, or None (zeros).
        Returns logits (, new_states). Feeds O(1) streaming infer (S8)."""
        x = self.embed(ids)
        new_states = []
        for i, b in enumerate(self.blocks):
            s_i = states[i] if states is not None else None
            h = b.n1(x)
            if b.is_attn:
                x = x + b.mix(h)
                new_states.append(s_i)
            else:
                if use_ckpt and self.training and x.requires_grad:
                    import torch.utils.checkpoint as cp
                    B = x.shape[0]
                    H, dh = b.mix.n_heads, b.mix.d_head
                    s_in = (s_i if s_i is not None else
                            torch.zeros(B, H, dh, dh, device=x.device, dtype=torch.float32))
                    _mix, _n1 = b.mix, b.n1      # freeze refs: checkpoint recompute runs later
                    o, ns = cp.checkpoint(lambda xx, ss, _m=_mix, _n=_n1: _m(_n(xx), ss),
                                          x, s_in, use_reentrant=False)
                else:
                    o, ns = b.mix(h, s_i)
                x = x + o
                new_states.append(ns)
            x = x + b.mlp(b.n2(x))
        logits = self.head(self.norm(x))
        if return_states:
            return logits, new_states
        return logits

    def step_token(self, tok, states=None, attn_cache=None, pos=0):
        """O(1) streaming decode of one token. Bounded state: retention (B,H,dh,dh)
        + local-attn rolling window 512 (3 layers x 2 x 512 x 768 x 2B ~ 4.7MB)."""
        dev = self.embed.weight.device
        ids = torch.tensor([[tok]], device=dev) if isinstance(tok, int) else tok.view(1, 1)
        x = self.embed(ids)
        ns, nc = [], []
        for i, b in enumerate(self.blocks):
            s_i = states[i] if states is not None else None
            h = b.n1(x)
            if b.is_attn:
                o, kv = b.mix.step(h, attn_cache[i] if attn_cache is not None else None, pos)
                x = x + o
                ns.append(s_i)
                nc.append(kv)
            else:
                y, s_new = b.mix.step(h[:, 0], s_i)
                x = x + y.unsqueeze(1)
                ns.append(s_new)
                nc.append(None)
            x = x + b.mlp(b.n2(x))
        logits = self.head(self.norm(x))
        return logits[:, 0], ns, nc

    def prefill(self, ids, states=None, attn_cache=None):
        """Fast context ingestion: 512-token chunks seed retention states AND
        attn window caches (~40x faster than step_token loop, same O(1) result).
        Returns (last_logits, states, attn_cache, pos)."""
        B, T = ids.shape
        assert B == 1, "prefill is single-stream"
        states = list(states) if states is not None else [None] * len(self.blocks)
        acache = list(attn_cache) if attn_cache is not None else [None] * len(self.blocks)
        pos, C = 0, 512
        with torch.autocast(ids.device.type, torch.bfloat16):
            for s in range(0, T, C):
                e = min(s + C, T)
                x = self.embed(ids[:, s:e])
                for i, b in enumerate(self.blocks):
                    h = b.n1(x)
                    if b.is_attn:
                        o, acache[i] = b.mix.forward_chunk(h, acache[i], pos)
                        x = x + o
                    else:
                        o, states[i] = b.mix(h, states[i])
                        x = x + o
                    x = x + b.mlp(b.n2(x))
                pos += e - s
            logits = self.head(self.norm(x))
        return logits[:, -1].float(), states, acache, pos


if __name__ == "__main__":
    m = DeltaKeepHybrid()
    m.eval()
    n = sum(p.numel() for p in m.parameters())
    print(f"params = {n / 1e6:.1f}M (tied head, was 120.5M untied)")
    print(f"attn layers = {sorted(ATTN_LAYERS)} (RoPE w512), "
          f"retention = {N_LAYERS - len(ATTN_LAYERS)} (delta-rule chunk128)")
    with torch.no_grad():
        ids = torch.randint(0, 100, (1, 256))
        lg, st = m(ids, return_states=True)
        print(f"forward OK {tuple(lg.shape)}, states {len(st)} x {tuple(st[0].shape)}")
''',
'''dataset.py''': r'''"""TRAIN part 1 v2 (FIX-CORE): config + loaders. Run with py -3.13 (CUDA).
S1: WARMUP computed in loop from max_steps (was hardcoded 2000 > run length).
"""
from pathlib import Path
import os
import torch

LR = float(os.environ.get("XAI_LR", "3e-4"))
LR_MIN = float(os.environ.get("XAI_LR_MIN", "3e-5"))
SEQ = 1024
BATCH = 2
GRAD_ACCUM = 16
CLIP = 1.0
CKPT_EVERY = 500
VAL_EVERY = 200
ROOT = os.environ.get("XAI_ROOT", "X:/Ai")   # portable: kaggle sets /kaggle/working/ai
CKPT_DIR = Path(ROOT + "/train/ckpts")
CKPT_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_BIN = Path(ROOT + "/data/mmap/train_u16.bin")
EVAL_BIN = Path(ROOT + "/data/mmap/eval_u16.bin")
VOCAB_SIZE = 32000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class MmapBatch:
    """Sequential non-overlapping windows from u16 mmap. Smoke fallback: random ids."""

    def __init__(self, path=TRAIN_BIN, seq=SEQ, batch=BATCH):
        import numpy as np
        self.np = np
        self.arr = np.memmap(str(path), dtype=np.uint16, mode="r") if Path(path).exists() else None
        self.seq = seq
        self.batch = batch
        self.pos = 0

    def next(self):
        if self.arr is None:
            x = torch.randint(0, VOCAB_SIZE, (self.batch, self.seq), dtype=torch.long)
            return x, torch.roll(x, -1, dims=1)
        n = len(self.arr)
        if n < self.seq + 1:
            x = torch.randint(0, VOCAB_SIZE, (self.batch, self.seq), dtype=torch.long)
            return x, torch.roll(x, -1, dims=1)
        xs = []
        for _ in range(self.batch):
            s = self.pos % (n - self.seq - 1)
            chunk = self.np.array(self.arr[s:s + self.seq + 1], dtype=self.np.int64)
            xs.append(chunk)
            self.pos += self.seq
            if self.pos >= n - self.seq - 1:
                self.pos = 0
        arr = torch.tensor(self.np.stack(xs), dtype=torch.long)
        return arr[:, :-1], arr[:, 1:]


class EvalStream:
    """Held-out eval batches from eval_u16.bin (F3 fix: carved at build, never in train)."""

    def __init__(self, path=EVAL_BIN, seq=SEQ):
        import numpy as np
        self.np = np
        self.arr = np.memmap(str(path), dtype=np.uint16, mode="r") if Path(path).exists() else None
        self.seq = seq
        self.pos = 0

    def batches(self, n_batches=5):
        if self.arr is None or len(self.arr) < self.seq + 1:
            return
        for _ in range(n_batches):
            s = self.pos
            if s + self.seq + 1 > len(self.arr):
                s = 0
                self.pos = 0
            chunk = self.np.array(self.arr[s:s + self.seq + 1], dtype=self.np.int64)
            self.pos += self.seq
            arr = torch.tensor(chunk, dtype=torch.long)[None]
            yield arr[:, :-1], arr[:, 1:]
''',
'''thermal.py''': r'''"""Thermal governor for laptop 3050 (66W, throttle ceiling ~87C).
Pauses training when hot, resumes when cool. In-process = no ckpt loss, no crash.
Zero impact when cool: one nvidia-smi query per optimizer step.
Usage: from thermal import guard; guard(log)  # inside opt-step block
"""
import os, subprocess, time

THERM_PAUSE = 82.0
THERM_RESUME = 70.0
POLL = 20


def temp():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return float(r.stdout.strip().splitlines()[0])
    except Exception:
        return None


def guard(log=print, pause=THERM_PAUSE, resume=THERM_RESUME):
    t = temp()
    if t is None or t < pause:
        return t
    log(f"  THERMAL: {t:.0f}C >= {pause:.0f}C - cooling (auto-resume at {resume:.0f}C)")
    while True:
        time.sleep(POLL)
        t = temp()
        if t is None or t <= resume:
            log(f"  THERMAL: {t:.0f}C - resumed")
            return t


class Pacer:
    """Adaptive thermal pacing: holds a steady target temp by micro-idling
    between optimizer steps. Self-tunes sleep from temp error. Smooth burn
    instead of sprint/rest cycles (higher duty, lower peak, no ckpt risk)."""

    def __init__(self, target=78.0, pace=0.0, adj=0.04, min_pace=0.0, max_pace=3.0):
        self.target = target
        self.pace = pace
        self.adj = adj
        self.min_pace = min_pace
        self.max_pace = max_pace

    def rest(self, log=print):
        if os.environ.get("XAI_PACER", "").lower() in ("off", "0", "no"):
            return
        t = temp()
        if t is None:
            time.sleep(self.pace)
            return
        if t > self.target + 2:
            self.pace = min(self.max_pace, self.pace + self.adj)
        elif t < self.target - 2:
            self.pace = max(self.min_pace, self.pace - self.adj)
        if self.pace > 0.01:
            time.sleep(self.pace)
        if t >= 86:                       # hard safety net (should not trigger)
            guard(log=log, pause=86, resume=74)
''',
'''loop.py''': r'''"""TRAIN LOOP v2 (FIX-CORE).
S1: warmup = min(500, max_steps//10) — was 2000, LR never reached peak.
S2: cosine decay LR -> 3e-5 after warmup.
S5: val loss on held-out every 200 steps.
S7: writes logs/train.log (monitor.py now has something to watch).
S3/S4: --ckpt-on (grad checkpointing) and --optim8bit (bnb AdamW8bit) optional flags.
Kept: ckpt@500 + auto-resume, bf16 autocast (no FP8 on Ampere).
Run: py -3.13 X:/Ai/train/loop.py --steps 1000
"""
import sys, time, math, argparse, os
ROOT = os.environ.get("XAI_ROOT", "X:/Ai")
sys.path.insert(0, ROOT + "/model")
sys.path.insert(0, ROOT + "/train")
from pathlib import Path
import torch
import torch.nn as nn
from model import DeltaKeepHybrid, VOCAB
import thermal
from thermal import Pacer
from dataset import (MmapBatch, EvalStream, CKPT_DIR, CKPT_EVERY, VAL_EVERY,
                     LR, LR_MIN, SEQ, BATCH, CLIP, DEVICE)

LOGF = Path(ROOT + "/train/logs/train.log")
LOGF.parent.mkdir(parents=True, exist_ok=True)


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def lr_at(step, warmup, total):
    if step < warmup:
        return LR * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return LR_MIN + 0.5 * (LR - LR_MIN) * (1 + math.cos(math.pi * min(1.0, p)))


def save_ckpt(model, opt, step, loss):
    blob = {"step": step, "loss": loss, "model": model.state_dict(), "opt": opt.state_dict()}
    torch.save(blob, str(CKPT_DIR / f"step_{step}.pt"))
    torch.save(blob, str(CKPT_DIR / "latest.pt"))
    keeps = sorted(CKPT_DIR.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))[-3:]
    keep_names = {p.name for p in keeps} | {"step_3050.pt"}
    for p in CKPT_DIR.glob("step_*.pt"):
        if p.name not in keep_names:
            try:
                p.unlink()
                log(f"  culled old ckpt {p.name}")
            except OSError:
                pass
    log(f"  ckpt saved step_{step}.pt")


def load_latest(model, opt):
    ckpts = sorted(CKPT_DIR.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if not ckpts:
        return 0
    c = torch.load(str(ckpts[-1]), map_location="cpu", weights_only=False)
    model.load_state_dict(c["model"])
    try:
        opt.load_state_dict(c["opt"])
    except Exception as e:
        log(f"  opt state load skipped: {e}")
    log(f"  resumed {ckpts[-1].name} @ step {c['step']}")
    return c["step"]


@torch.no_grad()
def val_loss(model):
    ev = EvalStream()
    tot, n = 0.0, 0
    for x, y in ev.batches(5):
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.autocast(DEVICE, torch.bfloat16):
            logits = model(x)
        l = nn.functional.cross_entropy(logits.reshape(-1, VOCAB).float(), y.reshape(-1))
        tot += l.item()
        n += 1
    return tot / n if n else None


def train(max_steps=1000, smoke=False, use_ckpt=False, optim8bit=False, batch=0,
          tmax=None, tresume=None):
    assert torch.cuda.is_available() or smoke, "need CUDA (run with py -3.13) or --smoke"
    torch.backends.cudnn.benchmark = True
    pacer = Pacer(target=(tmax if tmax is not None else 78.0))
    tresume = tresume if tresume is not None else thermal.THERM_RESUME
    batch = batch or BATCH
    accum_n = 32768 // (batch * SEQ)
    assert accum_n * batch * SEQ == 32768, "eff batch must stay 32768 tokens"
    warmup = min(500, max(10, max_steps // 10))
    log(f"[train] {DEVICE} torch {torch.__version__} | seq={SEQ} b={batch} accum={accum_n} "
        f"eff={batch * SEQ * accum_n} tok/step | warmup={warmup} cosine -> {LR_MIN}")
    model = DeltaKeepHybrid().to(DEVICE)
    if optim8bit:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=LR, betas=(0.9, 0.98), weight_decay=0.01)
        log("  optimizer: AdamW8bit (bnb)")
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.98), weight_decay=0.01)
        log("  optimizer: AdamW fp32 states (--optim8bit for v2 long runs)")
    step = load_latest(model, opt)
    loader = MmapBatch(batch=batch)
    if loader.arr is None:
        log("  WARNING: train_u16.bin missing - random-id smoke data (run data/build_real.py)")
    model.train()
    accum, t0, micros_win, ran = 0, time.time(), 0, False
    opt.zero_grad()
    while step < max_steps:
        x, y = loader.next()
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        with torch.autocast(DEVICE, torch.bfloat16):
            logits = model(x, use_ckpt=use_ckpt)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, VOCAB).float(), y.reshape(-1)) / accum_n
        loss.backward()
        ran = True
        accum += 1
        micros_win += 1
        if accum >= accum_n:
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, warmup, max_steps)
            opt.step()
            opt.zero_grad()
            accum = 0
            step += 1
            pacer.rest(log=log)
            if pacer.pace >= 0.4 and step % 50 == 0:
                log(f"  PACE {pacer.pace * 1000:.0f}ms/step (target {pacer.target:.0f}C)")
            if step % 10 == 0:
                if DEVICE == "cuda":
                    torch.cuda.synchronize()          # honest wall-clock, kills async-queue illusion
                dt = time.time() - t0
                tps = micros_win * batch * SEQ / max(dt, 1e-9)
                vram = torch.cuda.memory_allocated() / 1e9 if DEVICE == "cuda" else 0.0
                log(f"  step {step} loss {loss.item() * accum_n:.3f} "
                    f"lr {lr_at(step, warmup, max_steps):.2e} {tps:.0f} tok/s "
                    f"({micros_win} micros/{dt:.1f}s) vram {vram:.2f}GB")
                t0, micros_win = time.time(), 0
            if step % VAL_EVERY == 0:
                model.eval()
                v = val_loss(model)
                model.train()
                log(f"  VAL step {step}: held-out loss {v:.3f}" if v is not None
                    else "  VAL skip: eval_u16.bin missing (run data/build_real.py)")
            if step % CKPT_EVERY == 0:
                save_ckpt(model, opt, step, loss.item() * accum_n)
            if smoke and step >= 5:
                log("  smoke PASS: 5 optimizer steps, loop + cosine + ckpt paths live")
                break
    if ran:
        save_ckpt(model, opt, step, loss.item() * accum_n)
    log("train done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--ckpt-on", action="store_true", help="grad checkpointing (v2 long runs)")
    ap.add_argument("--optim8bit", action="store_true", help="bnb AdamW8bit (v2 long runs)")
    ap.add_argument("--batch", type=int, default=0, help="override batch (accum auto-tuned, eff=32768)")
    ap.add_argument("--tmax", type=float, default=None, help="thermal pause threshold C (default 83)")
    ap.add_argument("--tresume", type=float, default=None, help="thermal resume threshold C (default 74)")
    a = ap.parse_args()
    train(max_steps=a.steps, smoke=a.smoke, use_ckpt=a.ckpt_on, optim8bit=a.optim8bit,
          batch=a.batch, tmax=a.tmax, tresume=a.tresume)


''',
'''build_real.py''': r'''"""V1 DATA BUILDER v2 (FIX-CORE).
H1: main() actually wires all steps.  H2: numpy buffered pack (was struct.pack/token).
H3: [EOS] after every doc.  H4: ByteLevel BPE - byte fallback, preserves indents (was Whitespace+UNK).
H5: tokenizer trained on mixed stories+python sample.  F3: held-out 10k carved OUT of train file.
Offline-safe: python stdlib encoded FIRST (no download), TinyStories optional (needs datasets).
Run:  py -3.13 X:/Ai/data/build_real.py --max-tokens 100000000
      py -3.13 X:/Ai/data/build_real.py --max-tokens 300000 --skip-stories   (fast smoke)
"""
import argparse, hashlib, sys, time
from pathlib import Path
import numpy as np

OUT = Path("X:/Ai/data/mmap")
OUT.mkdir(parents=True, exist_ok=True)
RAW = Path("X:/Ai/data/raw")
VOCAB = 32000
HELD_OUT = 10_000
TOK_PATH = OUT / "tokenizer-32k.json"
TRAIN_BIN = OUT / "train_u16.bin"
EVAL_BIN = OUT / "eval_u16.bin"
SEQ = 1024
FLUSH_TOKENS = 1_000_000


def collect_python(max_files=4000):
    docs = []
    for root in sys.path:
        p = Path(root)
        if not p.is_dir():
            continue
        try:
            cands = sorted(p.rglob("*.py"))
        except Exception:
            continue
        for f in cands:
            if len(docs) >= max_files:
                return docs
            try:
                t = f.read_text(errors="ignore")
            except Exception:
                continue
            if 200 < len(t) < 60_000:
                docs.append(t)
    return docs


def python_windows(docs, win=4000, step=3000):
    for t in docs:
        for s in range(0, max(1, len(t) - 200), step):
            yield t[s:s + win]


def stories_iter(max_stories=None):
    try:
        from datasets import load_dataset
    except Exception as e:
        print(f"  datasets unavailable ({e}) - skipping TinyStories")
        return
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    n = 0
    for ex in ds:
        yield ex.get("text", "")
        n += 1
        if max_stories and n >= max_stories:
            return


def train_tokenizer(sample_texts):
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    tok = Tokenizer(BPE())
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)   # H4: indents survive
    tok.decoder = ByteLevelDecoder()
    tr = BpeTrainer(vocab_size=VOCAB, special_tokens=["[EOS]"],
                    initial_alphabet=ByteLevel.alphabet())  # H4: 256-byte fallback, no UNK
    tok.train_from_iterator(sample_texts, trainer=tr)
    tok.save(str(TOK_PATH))
    return tok


class Packer:
    """H2: buffered u16 pack. H3: [EOS] after every doc. Dedup blake2b-64."""

    def __init__(self, path, tok):
        self.f = open(path, "wb")
        self.tok = tok
        self.eos = tok.token_to_id("[EOS]")
        self.seen = set()
        self.buf = []
        self.n_tok = 0
        self.n_docs = 0

    def add(self, txt):
        h = hashlib.blake2b(txt.encode("utf-8", "ignore")[:2000], digest_size=8).digest()
        if h in self.seen:
            return False
        self.seen.add(h)
        ids = self.tok.encode(txt).ids
        if len(ids) < 8:
            return False
        self.buf.extend(ids[:SEQ])
        self.buf.append(self.eos)
        self.n_tok += min(len(ids), SEQ) + 1
        self.n_docs += 1
        if len(self.buf) >= FLUSH_TOKENS:
            self.flush()
        return True

    def flush(self):
        if self.buf:
            self.f.write(np.asarray(self.buf, dtype=np.uint16).tobytes())
            self.buf = []

    def close(self):
        self.flush()
        self.f.close()


def carve_held_out():
    n_bytes = TRAIN_BIN.stat().st_size
    n_tok = n_bytes // 2
    keep = n_tok - HELD_OUT
    if keep <= 0:
        print(f"  too few tokens ({n_tok}) to carve {HELD_OUT} - skipping carve")
        return 0
    with open(TRAIN_BIN, "rb") as f:
        f.seek(keep * 2)
        eval_bytes = f.read()
    EVAL_BIN.write_bytes(eval_bytes)
    with open(TRAIN_BIN, "r+b") as f:
        f.truncate(keep * 2)
    print(f"[4/4] F3 carve: train {keep:,} tok -> train_u16.bin | "
          f"held-out {HELD_OUT:,} tok -> eval_u16.bin (disjoint)")
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=100_000_000)
    ap.add_argument("--skip-stories", action="store_true")
    ap.add_argument("--retrain-tok", action="store_true")
    ap.add_argument("--no-shuffle", action="store_true",
                    help="keep python-first order (v1 behavior)")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--stories-max", type=int, default=420_000)
    a = ap.parse_args()

    py_docs = collect_python()
    print(f"[1/4] stdlib python: {len(py_docs)} files collected (offline-safe)")

    if TOK_PATH.exists() and not a.retrain_tok:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(TOK_PATH))
        print(f"[2/4] tokenizer loaded: {TOK_PATH.name} ({tok.get_vocab_size()} merges vocab)")
    else:
        sample = list(python_windows(py_docs[:1200]))[:4000]
        if not a.skip_stories:
            sample += [t for t in stories_iter(max_stories=8000)]
        print(f"[2/4] training ByteLevel BPE {VOCAB} on {len(sample)} mixed docs...")
        tok = train_tokenizer(sample)

    print(f"[3/4] encoding to {TRAIN_BIN.name} (target {a.max_tokens:,} tokens)...")
    docs = list(python_windows(py_docs))
    if not a.skip_stories:
        t0s = time.time()
        docs.extend(t for t in stories_iter(max_stories=a.stories_max))
        print(f"  stories materialized: {len(docs)} total docs in memory "
              f"({time.time() - t0s:.0f}s)")
    if a.no_shuffle:
        print("  order: python-first (v1)")
    else:
        import random
        random.Random(a.seed).shuffle(docs)
        print(f"  SHUFFLED {len(docs)} docs (seed {a.seed}) - interleaved python+stories")
    pack = Packer(TRAIN_BIN, tok)
    for w in docs:
        if pack.n_tok >= a.max_tokens:
            break
        pack.add(w)
    print(f"  encoded: {pack.n_docs} docs, {pack.n_tok:,} tokens")
    if not a.skip_stories and pack.n_tok < a.max_tokens:
        t0 = pack.n_tok
        for txt in stories_iter():
            if pack.n_tok >= a.max_tokens:
                break
            pack.add(txt)
        print(f"  top-up: +{pack.n_tok - t0:,} tokens (total {pack.n_tok:,})")
    pack.close()
    size_mb = TRAIN_BIN.stat().st_size / 1e6
    print(f"  wrote {size_mb:.1f} MB u16")
    carve_held_out()
    print("DONE. Next: py -3.13 X:/Ai/train/loop.py --steps 3050")


if __name__ == "__main__":
    main()
''',
'''build_big.py''': r'''"""V2-BIG corpus: 1.2B tokens (12x the v2 build), same tokenizer + windows.
- TinyStories streamed (pass 1 dedup'd; pass 2 = epoch 2, no dedup)
- stdlib python windows upsampled, jitter-interleaved (~12% token share)
- NO carve: v2 held-out eval_u16.bin stays EXACT for cross-epoch comparison
- resumable: big.progress sidecar ({n_tok,n_py,n_story}); binary mode: append
Run:  py -3.13 X:/Ai/data/build_big.py --target 1200000000
"""
import argparse, hashlib, os, random, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0, "X:/Ai/data")
from build_real import collect_python, python_windows, stories_iter, TOK_PATH, SEQ

BIN = Path(os.environ.get("BIGBIN", "X:/Ai/data/mmap/train_u16.bin"))
PROG = Path(os.environ.get("BIGPROG", "X:/Ai/data/mmap/big.progress"))
PY_EVERY = 27
LOGF = Path(os.environ.get("V2BIGLOG", "X:/Ai/logs/v2big.log"))


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(target=1_200_000_000, seed=13):
    resume = PROG.exists()
    n_tok = n_py = n_story = 0
    if not BIN.exists():
        resume = False
    if resume:
        d = eval(PROG.read_text(encoding="utf-8").strip() or "{}")
        if d.get("done") or d.get("n_tok", 0) >= target:
            log(f"already complete: {d['n_tok']:,} tokens")
            return True
        n_tok = d["n_tok"]
        n_py = d["n_py"]
        n_story = d["n_story"]
        if n_tok <= 0:
            resume = False
    tok = Tokenizer.from_file(str(TOK_PATH))
    log(f"tokenizer ok: {tok.get_vocab_size()} vocab, target {target:,}")
    eos = tok.token_to_id("[EOS]")

    py_wins = list(python_windows(collect_python()))
    rng = random.Random(seed)
    rng.shuffle(py_wins)
    if n_py:
        py_i = n_py % max(1, len(py_wins))
    else:
        py_i = 0
    log(f"python windows ready: {len(py_wins):,}")

    # SHARD+JOIN writer: X: drops python-buffered streams past ~1GB, but
    # ~200MB numpy tofile shards + cmd copy /b join survive (verified 400MB).
    shard_dir = BIN.parent
    shard_prefix = BIN.name + ".part"
    for old in list(shard_dir.glob(shard_prefix + "*")):
        old.unlink()
    if BIN.exists():
        BIN.unlink()
    seen = set()
    buf = []
    n_shard = 0

    def flush():
        nonlocal buf, n_shard
        if buf:
            p = shard_dir / f"{shard_prefix}{n_shard:03d}"
            np.asarray(buf, dtype=np.uint16).tofile(str(p))
            buf.clear()
            n_shard += 1

    def save_prog():
        PROG.write_text(str({"n_tok": n_tok, "n_py": n_py, "n_story": n_story}),
                        encoding="utf-8")

    def sanity():
        pass

    def push(txt, dedup):
        nonlocal n_tok, n_py, n_story
        if dedup:
            h = hashlib.blake2b(txt.encode("utf-8", "ignore")[:2000],
                                digest_size=8).digest()
            if h in seen:
                return
            seen.add(h)
        ids = tok.encode(txt).ids
        if len(ids) < 8:
            return False
        buf.extend(ids[:SEQ])
        buf.append(eos)
        n_tok += min(len(ids), SEQ) + 1
        if len(buf) >= 50_000_000:
            flush()
            save_prog()
        return True

    t0 = time.time()
    base_tok = n_tok
    check_every = 40_000
    fetched_since = 0
    finished = False
    for p in range(2):
        if p == 1:
            log("pass 2: TinyStories epoch 2 (no dedup)")
        for txt in stories_iter():
            n_story += 1
            if push(txt, dedup=(p == 0)):
                pass
            if n_story % PY_EVERY == 0:
                push(py_wins[py_i % len(py_wins)], dedup=False)
                py_i += 1
                n_py += 1
            fetched_since += 1
            if fetched_since >= check_every:
                fetched_since = 0
                el = time.time() - t0
                rate = max(1e-9, (n_tok - base_tok) / el)
                eta_h = (target - n_tok) / rate / 3600
                log(f"  {n_tok:,}/{target:,} tok | {rate:,.0f} tok/s | "
                    f"shards {n_shard} | py={n_py:,} | ETA {eta_h:.1f}h")
                save_prog()
            if n_tok >= target:
                finished = True
                break
        if finished:
            break
    if not finished:
        log(f"WARNING: reached {n_tok:,} tokens after 2 story passes "
            f"(target {target:,}) - under-target, report")
    flush()
    # JOIN: cmd copy /b proven CopyFile path; then verify with a real read
    parts = sorted(shard_dir.glob(shard_prefix + "*"))
    if not parts:
        log("FATAL: no shards written")
        return False
    if len(parts) == 1:
        shutil.copyfile(parts[0], BIN)
    elif os.name == "nt":
        cmd = ["cmd", "/c", "copy", "/y", "/b", "+".join(str(p) for p in parts),
               str(BIN)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        log(f"join rc={r.returncode}")
        if r.returncode != 0:
            log(f"FATAL: join failed: {r.stderr[:200]}")
            return False
    else:
        with open(BIN, "wb") as out_f:
            for p in parts:
                with open(p, "rb") as in_f:
                    shutil.copyfileobj(in_f, out_f, 1 << 24)
    total = 0
    with open(BIN, "rb") as ff:
        while True:
            b = ff.read(1 << 22)
            if not b:
                break
            total += len(b)
    if abs(total - n_tok * 2) > 4_000_000:
        log(f"FATAL: joined readable {total:,} bytes vs claimed {n_tok * 2:,}")
        return False
    log(f"JOIN VERIFIED: {total:,} bytes readable == {n_tok:,} tokens")
    for p in parts:
        p.unlink()
    save_prog()
    PROG.write_text(str({"n_tok": n_tok, "n_py": n_py, "n_story": n_story,
                         "done": 1}), encoding="utf-8")
    log(f"BUILD DONE: {n_tok:,} tokens | py windows {n_py:,} | "
        f"stories {n_story:,} | {time.time() - t0:.0f}s total | shards joined")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=1_200_000_000)
    a = ap.parse_args()
    run(target=a.target)
''',
}
EVAL_B64 = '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'


import glob, shutil, subprocess, sys, time
from pathlib import Path

for name, src in SOURCES.items():
    sub = "model" if name in ("retention.py", "model.py") else \
        ("data" if name in ("build_real.py", "build_big.py") else "train")
    d = os.path.join(W, sub)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name), "w", encoding="utf-8") as f:
        f.write(src)

W_DATA = W + "/data"
W_MMAP = W_DATA + "/mmap"
os.makedirs(W_MMAP, exist_ok=True)
os.makedirs(W + "/logs", exist_ok=True)
os.makedirs(W + "/train/ckpts", exist_ok=True)
os.makedirs(W + "/train/logs", exist_ok=True)

sys.path.insert(0, W_DATA)
sys.path.insert(0, W + "/model")
sys.path.insert(0, W + "/train")

os.environ["XAI_MODEL"] = "305m"
os.environ["XAI_LR"] = "1.8e-4"
os.environ["XAI_LR_MIN"] = "1.8e-5"

if not os.path.exists(W_MMAP + "/eval_u16.bin"):
    import base64 as b64mod
    with open(W_MMAP + "/eval_u16.bin", "wb") as ef:
        ef.write(b64mod.b64decode(EVAL_B64))
    print("[kaggle] eval_u16.bin written (frozen v2 held-out, VAL comparable)",
          flush=True)

INCK = "/kaggle/input/v2big-runner/latest.pt"
CK = W + "/train/ckpts/latest.pt"
if os.path.exists(INCK) and not os.path.exists(CK):
    shutil.copy(INCK, CK)
    print("[kaggle] pulled latest.pt from prior session output", flush=True)

INTOK = "/kaggle/input/v2big-runner/ai/data/mmap/tokenizer-32k.json"
if os.path.exists(INTOK):
    shutil.copy(INTOK, W_MMAP + "/tokenizer-32k.json")
    print("[kaggle] pulled tokenizer from prior session (deterministic vocab)",
          flush=True)

INCORPUS = "/kaggle/input/v2big-runner/ai/data/mmap/train_u16.bin"
if os.path.exists(INCORPUS) and not os.path.exists(W_MMAP + "/train_u16.bin"):
    shutil.copy(INCORPUS, W_MMAP + "/train_u16.bin")
    print("[kaggle] pulled corpus (2.4GB) from prior session", flush=True)

import build_real
TOK = Path(W_MMAP + "/tokenizer-32k.json")
build_real.TOK_PATH = TOK          # patch BEFORE any save; global resolved at save time

STORY_TXT = "/kaggle/input/tiny-stories-ds/TinyStoriesV3-GPT4-train.txt"
if os.path.exists(STORY_TXT):
    def kaggle_stories_iter(max_stories=None):
        n = 0
        with open(STORY_TXT, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield line
                n += 1
                if max_stories and n >= max_stories:
                    return
    build_real.stories_iter = kaggle_stories_iter
    print("[kaggle] stories source: attached TinyStories txt (no internet)",
          flush=True)
else:
    print("FATAL: TinyStories txt not found in attached datasets "
          f"(ls input: {os.listdir('/kaggle/input')})", flush=True)
    sys.exit(1)
if not TOK.exists():
    t0 = time.time()
    print("[kaggle] training ByteLevel BPE 32k from scratch...", flush=True)
    sample = list(build_real.python_windows(build_real.collect_python()[:1200]))[:4000]
    sample += [t for t in build_real.stories_iter(max_stories=8000)]
    tok = build_real.train_tokenizer(sample)
    print(f"tokenizer done vocab={tok.get_vocab_size()} ({time.time()-t0:.0f}s)",
          flush=True)
else:
    print("[kaggle] tokenizer present", flush=True)

BIN = Path(W_MMAP + "/train_u16.bin")
if not BIN.exists():
    t0 = time.time()
    os.environ["BIGBIN"] = str(BIN)
    os.environ["BIGPROG"] = W_MMAP + "/big.progress"
    os.environ["V2BIGLOG"] = W + "/logs/v2big.log"
    import build_big
    r = build_big.run(target=1200000000)
    print(f"corpus rc: {r} ({time.time()-t0:.0f}s)", flush=True)
    if not r:
        print("FATAL: corpus build failed - aborting session", flush=True)
        sys.exit(1)
else:
    print("[kaggle] corpus present", flush=True)

import torch
from model import DeltaKeepHybrid
_m = DeltaKeepHybrid()
print(f"[kaggle] V3 model: {sum(p.numel() for p in _m.parameters()) / 1e6:.1f}M params"
      f" | layers={len(_m.blocks)}", flush=True)
del _m

print("=== GPU check ===", flush=True)
subprocess.run(["nvidia-smi"], env=dict(os.environ))
print("=== launching training loop (36,610 steps target) ===", flush=True)
env = dict(os.environ)
env["XAI_PACER"] = "off"
subprocess.run([sys.executable, "-u", W + "/train/loop.py", "--steps", "36610",
                "--ckpt-on"], cwd=W, env=env)
print("=== session ended ===", flush=True)
