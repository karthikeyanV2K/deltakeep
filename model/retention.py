"""Retention core v2 (FIX-CORE).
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
        """x (B,T,D) -> y (B,T,D), S_next (B,H,dh,dh) fp32. No global TxT ever.
        Segmented into 512-token blocks with explicit state carry - block sizes
        mirror the prefill path exactly (incl. short tail chunks) and _proj runs
        per segment so the cuBLAS GEMM M-dim matches, keeping parity at the
        quantization floor of the fp16 intra path instead of worse."""
        B, T, D = x.shape
        H, dh, C, R = self.n_heads, self.d_head, self.chunk, 512
        S = (torch.zeros(B, H, dh, dh, device=x.device, dtype=torch.float32)
             if state is None else state.float())
        padG = (-T) % C
        out = torch.empty(B, T + padG, H, dh, device=x.device, dtype=torch.float32)
        tril = torch.tril(torch.ones(C, C, device=x.device, dtype=torch.bool))
        fp64_zero = torch.zeros(B, H, device=x.device, dtype=torch.float64)
        with torch.autocast(device_type=x.device.type, enabled=False):   # state math stays fp32
            for seg in range(0, T, R):
                e = min(seg + R, T)
                q, k, v, a, b = self._proj(x[:, seg:e])                  # M-dim == prefill path
                Tq = e - seg
                pad = (-Tq) % C
                if pad:
                    q = nn.functional.pad(q, (0, 0, 0, 0, 0, pad))
                    k = nn.functional.pad(k, (0, 0, 0, 0, 0, pad))
                    v = nn.functional.pad(v, (0, 0, 0, 0, 0, pad))
                    a = nn.functional.pad(a, (0, 0, 0, pad))           # 3-D (B,T,H): pad T dim
                    b = nn.functional.pad(b, (0, 0, 0, pad))
                Tp = Tq + pad
                cs = a.clamp_min(1e-6).log().cumsum(dim=1, dtype=torch.float64)
                for s in range(0, Tp, C):
                    e2 = s + C
                    base = cs[:, s - 1] if s > 0 else fp64_zero
                    lc = (cs[:, s:e2] - base.unsqueeze(1)).float()     # (B,C,H)
                    qh = q[:, s:e2].permute(0, 2, 1, 3)                # (B,H,C,dh)
                    kh = k[:, s:e2].permute(0, 2, 1, 3)
                    vh = v[:, s:e2].permute(0, 2, 1, 3)
                    ah = lc.permute(0, 2, 1).exp()                     # (B,H,C) decay chunkstart->j
                    bh = b[:, s:e2].permute(0, 2, 1)                   # (B,H,C)
                    # V6 TUNING: att+intra in fp16 (T4/3050 tensor cores 8x fp32;
                    # q,k are l2-normalized -> |att|<=1, fp16-safe). State math fp32.
                    qh16 = qh.to(torch.float16)
                    kh16 = kh.to(torch.float16)
                    vh16 = vh.to(torch.float16)
                    att = torch.matmul(qh16, kh16.transpose(-1, -2)).float()  # (B,H,C,C)
                    Dm = lc.permute(0, 2, 1).unsqueeze(-1) - lc.permute(0, 2, 1).unsqueeze(-2)
                    A = torch.exp(Dm.masked_fill(~tril, -1e4))        # mask BEFORE exp: inf*0=NaN otherwise
                    M = (att * A * bh.unsqueeze(-2)).to(torch.float16)
                    intra = torch.matmul(M, vh16).float()             # (B,H,C,dh)
                    inter = torch.matmul(qh * ah.unsqueeze(-1), S)    # carried state, decayed to j (fp32)
                    out[:, seg + s:seg + e2] = (intra + inter).permute(0, 2, 1, 3)
                    tot = lc.permute(0, 2, 1)[:, :, -1].exp().unsqueeze(-1).unsqueeze(-1)
                    wi = (bh * (lc.permute(0, 2, 1)[:, :, -1].unsqueeze(-1)
                                - lc.permute(0, 2, 1)).exp()).unsqueeze(-1)   # (B,H,C,1) <= b_i
                    S = tot * S + torch.matmul((kh * wi).transpose(-1, -2), vh)   # (B,H,dh,dh) fp32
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
