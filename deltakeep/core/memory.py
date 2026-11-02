"""Self-correcting neural long-term memory - DELTAKEEP fresh core.

Each token performs a gradient step ON THE STATE (Titans-flavoured delta rule):
    loss_t(S) = 1/2 || S k_t - v_t ||^2
    S_t = a_t * ( S_{t-1} - eta_t * (S_{t-1} k_t - v_t) k_t^T )
    y_t = S_t q_t        (read AFTER write, so the read sees the current token)

State per head: S (dv, dk). Rows = value/content dim, cols = key/read dim.
Subtractive write means the state can OVERWRITE wrong associations in place -
not just accumulate like a plain associative poll (that was v1's memory).

THIS FILE IS THE SEQUENTIAL-EXACT REFERENCE. The chunked-parallel kernel is a
separate work item and eval/parity must match it to <=1e-5 on fp32 before any
training. Keep a single source of truth for the equations above.
"""
import torch
import torch.nn as nn


def l2n(x):
    return x / (x.norm(dim=-1, keepdim=True) + 1e-6)


class DeltaMemory(nn.Module):
    def __init__(self, d: int, h: int):
        super().__init__()
        self.d, self.h = d, h
        self.dk = d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.w_eta = nn.Linear(d, h)
        self.w_dec = nn.Linear(d, h)
        self.o = nn.Linear(d, d, bias=False)
        self.norm = nn.RMSNorm(d)
        nn.init.normal_(self.qkv.weight, 0.0, 0.02)
        nn.init.normal_(self.o.weight, 0.0, 0.02)
        nn.init.zeros_(self.w_eta.weight)
        nn.init.zeros_(self.w_dec.weight)
        self.w_eta.bias.data.fill_(-3.0)      # eta ~ 0.05 start (gentle writes)
        self.w_dec.bias.data.fill_(4.0)       # decay ~ 0.98 (long carry)

    def proj(self, x):
        qkv = self.qkv(x).view(x.shape[0], x.shape[1], 3, self.h, self.dk)
        q = l2n(qkv[:, :, 0])
        k = l2n(qkv[:, :, 1])
        v = qkv[:, :, 2]
        eta = torch.sigmoid(self.w_eta(x)).unsqueeze(-1)   # (B,T,H,1)
        dec = torch.sigmoid(self.w_dec(x)).unsqueeze(-1)   # (B,T,H,1)
        return q, k, v, eta, dec

    def init_state(self, B, device, dtype):
        return torch.zeros(B, self.h, self.dk, self.dk, device=device, dtype=dtype)

    def step(self, S, qt, kt, vt, et, dt):
        """One token. S (B,H,dk,dk); qt/kt/vt (B,H,dk); et/dt (B,H,1,1)."""
        Sk = torch.einsum('bhij,bhj->bhi', S, kt)          # read current assoc
        r = Sk - vt                                        # residual to fix
        S = dt * (S - et * torch.einsum('bhi,bhj->bhij', r, kt))
        y = torch.einsum('bhij,bhj->bhi', S, qt)           # post-write read
        return S, y

    def forward(self, x, S=None):
        """x (B,T,d) -> y (B,T,d), final state (B,H,dk,dk). Sequential-exact."""
        B, T, _ = x.shape
        q, k, v, eta, dec = self.proj(x)
        S = S.clone() if S is not None else self.init_state(B, x.device, x.dtype)
        ys = []
        for t in range(T):
            S, yt = self.step(S, q[:, t], k[:, t], v[:, t],
                              eta[:, t].unsqueeze(-1), dec[:, t].unsqueeze(-1))
            ys.append(yt)
        y = torch.stack(ys, dim=1).reshape(B, T, self.d)
        return self.o(self.norm(y)), S
