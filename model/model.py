"""HYBRID model v2 (FIX-CORE).
D3 fix: RoPE on local-attn q/k (was position-blind).
S6 fix: tied head (-24.5M, 96M total).
S8 fix: state-seeding API - forward(ids, states, return_states) + grad-ckpt hook.
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
# THE PATH MUST BE RELATIVE TO THIS FILE.
#
# It used to be `sys.path.insert(0, "X:/Ai/model")` - a path that DOES NOT
# EXIST. The consequence was measured, not assumed:
#
#     ModuleNotFoundError: No module named 'retention'
#
# so `import model.model` failed from the repo root AND from anywhere else,
# and `model/check_real.py` - the LIVE-MODEL PARITY GATE, the one check that
# the model actually works - could not run at all.
#
# `model/retention.py` sits NEXT TO this file, so the directory that has to
# be on sys.path is this file's own directory.
#
# NOTE: this line is STRIPPED from the Kaggle kernel by
# scripts/build_train_kernels.py, which removes every `sys.path.insert(...)`
# line from this source (the retention module is inlined above it there).
# So this fix cannot change the kernel.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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


def rope_cache(pos0, T, dh, device, base=10000.0):
    """cos/sin rows for absolute positions [pos0, pos0+T): O(T) build.
    FIX: the old signature built a full O(pos0+T) table then sliced
    [pos0:pos0+T] - an O(pos) alloc on EVERY decode step / prefill chunk,
    which breaks constant-cost ingest over 100k+-token streams."""
    inv = 1.0 / (base ** (torch.arange(0, dh, 2, device=device, dtype=torch.float32) / dh))
    t = torch.arange(pos0, pos0 + T, device=device, dtype=torch.float32)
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
        cos, sin = rope_cache(0, T, self.d_head, x.device)
        out = torch.empty(B, self.n_heads, T, self.d_head, device=x.device, dtype=x.dtype)
        for s in range(0, T, self.window):
            e = min(s + self.window, T)
            ks = max(0, s - self.window)
            qs = apply_rope(q[:, :, s:e], cos[s:e], sin[s:e]).to(x.dtype)
            kk = apply_rope(k[:, :, ks:e], cos[ks:e], sin[ks:e]).to(x.dtype)
            Tq, Tk = e - s, e - ks
            mask = torch.ones(Tq, Tk, dtype=torch.bool, device=x.device).tril(diagonal=Tk - Tq)
            o = F.scaled_dot_product_attention(qs, kk, v[:, :, ks:e], attn_mask=mask)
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
        cos, sin = rope_cache(pos, 1, self.d_head, x_t.device)
        q = apply_rope(q.unsqueeze(2), cos, sin).squeeze(2).to(v.dtype)
        k = apply_rope(k.unsqueeze(2), cos, sin).squeeze(2).to(v.dtype)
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
        cos, sin = rope_cache(pos0, T, self.d_head, x.device)
        q = apply_rope(q, cos, sin).to(v.dtype)
        k = apply_rope(k, cos, sin).to(v.dtype)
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
    def __init__(self, seat: bool = False):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, D_MODEL)
        self.blocks = nn.ModuleList([Block(i) for i in range(N_LAYERS)])
        self.norm = RMSNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB, bias=False)
        self.head.weight = self.embed.weight          # S6: tied
        # SEAT ADDRESS (ARM 4): optional learned position-of-digit signal.
        # Off by default, so the default model is bit-identical to the
        # pre-seat model. See model/seat.py for the full rationale.
        self.seat = None
        if seat:
            from seat import SeatAddress
            self.seat = SeatAddress(D_MODEL)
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
        # SEAT ADDRESS: the learned position-of-digit signal, added to the
        # embedding. With seat_scale = 0 this is bit-identical to no-seat
        # (asserted by model/seat.py verify_off_parity).
        if self.seat is not None:
            x = self.seat(x, ids)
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

    def prefill(self, ids, states=None, attn_cache=None, pos0=0):
        """Fast context ingestion: 512-token chunks seed retention states AND
        attn window caches (~40x faster than step_token loop, same O(1) result).
        pos0 = absolute stream position of ids[0]; thread the RETURNED pos into
        the next prefill call, otherwise cached k (rotated at old positions)
        mis-aligns against re-based q/k and attention between calls scrambles.
        Returns (last_logits, states, attn_cache, pos)."""
        B, T = ids.shape
        assert B == 1, "prefill is single-stream"
        states = list(states) if states is not None else [None] * len(self.blocks)
        acache = list(attn_cache) if attn_cache is not None else [None] * len(self.blocks)
        pos = pos0
        C = 512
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
