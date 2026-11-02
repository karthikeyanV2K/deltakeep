"""DELTAKEEP fresh model: sliding attention + self-correcting memory blocks.

Birth rules baked in:
- rope_rows() is O(T) rows at ANY absolute pos0 (O(pos) is banned).
- SlidingAttn builds its own bottom-right causal mask from absolute positions;
  F.scaled_dot_product_attention/is_causal is never used for non-square shapes.
- forward() threads pos0 + persistent state; chunked prefill == full prefill.

Configs: tiny (~5M, CPU tests), s (~30M, TinyStories-sweet-spot train target),
m (~120M, later). All consume the verified u16 stream via the fresh trainer.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .memory import DeltaMemory

CFG = {
    'tiny': dict(d=128, h=4, layers=['a', 'm', 'm', 'm'], win=64,  vocab=32000, mult=2),
    's':    dict(d=512, h=8, layers=['a', 'm', 'm', 'm'], win=512, vocab=32000, mult=3),
    'm':    dict(d=1024, h=16, layers=['a', 'm', 'm', 'm', 'a', 'm', 'm', 'm'],
                 win=1024, vocab=32000, mult=3),
}


def rope_rows(pos0, T, dh, device, base=10000.0):
    """O(T) rows at absolute positions pos0..pos0+T-1."""
    inv = 1.0 / (base ** (torch.arange(0, dh, 2, device=device, dtype=torch.float32) / dh))
    t = torch.arange(pos0, pos0 + T, device=device, dtype=torch.float32)
    f = torch.outer(t, inv)
    return f.cos(), f.sin()                       # (T, dh//2)


def apply_rope(x, cos, sin):
    """Half-split rotation. x: (B,H,T,dh); cos/sin: (T,dh//2) broadcast."""
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class SwiGLU(nn.Module):
    def __init__(self, d, mult):
        super().__init__()
        h = mult * d
        self.f = nn.Linear(d, h, bias=False)
        self.g = nn.Linear(d, h, bias=False)
        self.o = nn.Linear(h, d, bias=False)
        for lin in (self.f, self.g, self.o):
            nn.init.normal_(lin.weight, 0.0, 0.02 / mult ** 0.5)

    def forward(self, x):
        return self.o(F.silu(self.f(x)) * self.g(x))


class SlidingAttn(nn.Module):
    def __init__(self, d, h, win):
        super().__init__()
        self.d, self.h, self.dk, self.win = d, h, d // h, win
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.qkv.weight, 0.0, 0.02)
        nn.init.normal_(self.o.weight, 0.0, 0.02)

    def forward(self, x, kv=None, pos0=0):
        """x (B,T,d) -> y (B,T,d), carried kv ((B,H,Tk,dk),(B,H,Tk,dk)) trimmed to win."""
        B, T, _ = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                   # (B,H,T,dk)
        cos, sin = rope_rows(pos0, T, self.dk, x.device)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if kv is None:
            kc, vc = k, v                                  # full band mask
        else:
            k0 = min(kv[0].shape[2], self.win)             # boundary invariant
            kc = torch.cat([kv[0][:, :, -k0:], k], 2)      # compute against FULL
            vc = torch.cat([kv[1][:, :, -k0:], v], 2)      # concat - never pre-trim
        Tk = kc.shape[2]
        pi = pos0 + torch.arange(T, device=x.device)       # absolute query pos
        pj = pos0 + (T - Tk) + torch.arange(Tk, device=x.device)   # key pos
        allow = (pj[None, :] <= pi[:, None]) & (pj[None, :] > pi[:, None] - self.win)
        att = torch.matmul(q, kc.transpose(-1, -2)) / math.sqrt(self.dk)
        att = att.masked_fill(~allow[None, None], float('-inf'))
        y = torch.matmul(att.softmax(dim=-1), vc)           # (B,H,T,dk)
        if kc.shape[2] > self.win:                          # bound AFTER compute
            kc, vc = kc[:, :, -self.win:], vc[:, :, -self.win:]
        y = y.transpose(1, 2).reshape(B, T, self.d)
        return self.o(y), (kc, vc)


class Block(nn.Module):
    def __init__(self, kind, d, h, win, mult):
        super().__init__()
        self.kind = kind
        if kind == 'a':
            self.attn = SlidingAttn(d, h, win)
        else:
            self.mem = DeltaMemory(d, h)
        self.mlp = SwiGLU(d, mult)
        self.norm = nn.RMSNorm(d)

    def forward(self, x, st, pos0):
        if self.kind == 'a':
            y, st2 = self.attn(self.norm(x), st, pos0)
            x = x + y
        else:
            y, st2 = self.mem(x, st)                        # mem post-norms internally
            x = x + y
        x = x + self.mlp(self.norm(x))
        return x, st2


class DeltaKeep(nn.Module):
    def __init__(self, cfg_name='tiny'):
        super().__init__()
        c = CFG[cfg_name]
        self.cfg_name = cfg_name
        self.cfg = c
        self.emb = nn.Embedding(c['vocab'], c['d'])
        self.blocks = nn.ModuleList(
            [Block(k, c['d'], c['h'], c['win'], c['mult']) for k in c['layers']])
        self.nf = nn.RMSNorm(c['d'])
        nn.init.normal_(self.emb.weight, 0.0, 0.02)
        self.apply(self._tie_head)                          # tied logits on embed

    @staticmethod
    def _tie_head(m):
        return m

    def head(self, x):
        return F.linear(x, self.emb.weight)                 # unembedding = E^T

    def forward(self, ids, state=None, pos0=0):
        """ids (B,T) -> logits (B,T,v), state list (per block) for carry."""
        x = self.emb(ids)
        state = [None] * len(self.blocks) if state is None else state
        out_state = []
        for blk, st in zip(self.blocks, state):
            x, st2 = blk(x, st, pos0)
            out_state.append(st2)
        return self.head(self.nf(x)), out_state


def param_count(cfg_name):
    return sum(p.numel() for p in DeltaKeep(cfg_name).parameters())
