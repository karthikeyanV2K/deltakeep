"""SDPA TRANSFORMER BASELINE for the fair fight + train CLI (FIX-CORE item 5).
Param parity vs hybrid: d768 L12 H12, MLP 2304 (bumped from 2048), tied head, RoPE
  = ~95.4M vs hybrid 96.1M (within 1%). Same tokenizer, same data, same recipe
  (MmapBatch/EvalStream, bf16 autocast, cosine, ckpt@500 + resume, val@200).
Full-causal SDPA = FlashAttention, never materializes n x n (honest baseline).
KV-cache decode path included for latency/stream metrics.
Run: py -3.13 X:/Ai/eval/baseline.py --steps 3050
"""
import sys, time, math, argparse
sys.path.insert(0, "X:/Ai/model")
sys.path.insert(0, "X:/Ai/train")
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from retention import RMSNorm
import thermal
from thermal import Pacer
pacer = Pacer()
from model import rope_cache, apply_rope
from dataset import (MmapBatch, EvalStream, LR, LR_MIN, SEQ, BATCH, GRAD_ACCUM,
                     CLIP, CKPT_EVERY, VAL_EVERY, DEVICE, VOCAB_SIZE)

D, L, H, DH = 768, 12, 12, 64
MLP = 2304
CKPT_DIR = Path("X:/Ai/eval/ckpts_baseline")
CKPT_DIR.mkdir(parents=True, exist_ok=True)
LOGF = Path("X:/Ai/eval/logs/baseline.log")
LOGF.parent.mkdir(parents=True, exist_ok=True)


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(line + "\n")


class Blk(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out = nn.Linear(D, D, bias=False)
        self.mlp = nn.Sequential(nn.Linear(D, MLP, bias=False), nn.GELU(),
                                 nn.Linear(MLP, D, bias=False))
        self.n1 = RMSNorm(D)
        self.n2 = RMSNorm(D)

    def forward(self, x, cache=None):
        B, T, _ = x.shape
        qkv = self.qkv(self.n1(x)).view(B, T, 3, H, DH).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0].float(), qkv[1].float(), qkv[2]
        off = cache[0].shape[2] if cache is not None else 0
        cos, sin = rope_cache(off + T, DH, x.device)
        q = apply_rope(q, cos[off:off + T], sin[off:off + T]).to(v.dtype)
        k = apply_rope(k, cos[off:off + T], sin[off:off + T]).to(v.dtype)
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        Tt = k.shape[2]
        if T == Tt:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            mask = torch.ones(T, Tt, dtype=torch.bool, device=x.device).tril(diagonal=Tt - T)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        o = o.transpose(1, 2).reshape(B, T, D)
        x = x + self.out(o)
        x = x + self.mlp(self.n2(x))
        return x, k.to(torch.bfloat16), v.to(torch.bfloat16)


class KarthBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB_SIZE, D)
        self.blocks = nn.ModuleList([Blk() for _ in range(L)])
        self.norm = RMSNorm(D)
        self.head = nn.Linear(D, VOCAB_SIZE, bias=False)
        self.head.weight = self.embed.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, ids, cache=None):
        x = self.embed(ids)
        new_cache = []
        for i, blk in enumerate(self.blocks):
            x, k, v = blk(x, cache[i] if cache is not None else None)
            new_cache.append((k, v))
        return self.head(self.norm(x)), new_cache


def lr_at(step, warmup, total):
    if step < warmup:
        return LR * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return LR_MIN + 0.5 * (LR - LR_MIN) * (1 + math.cos(math.pi * min(1.0, p)))


def save_ckpt(model, opt, step, loss):
    blob = {"step": step, "loss": loss, "model": model.state_dict(), "opt": opt.state_dict()}
    torch.save(blob, str(CKPT_DIR / f"step_{step}.pt"))
    torch.save(blob, str(CKPT_DIR / "latest.pt"))
    log(f"  ckpt saved step_{step}.pt")


def load_latest(model, opt):
    cks = sorted(CKPT_DIR.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if not cks:
        return 0
    c = torch.load(str(cks[-1]), map_location="cpu", weights_only=False)
    model.load_state_dict(c["model"])
    try:
        opt.load_state_dict(c["opt"])
    except Exception as e:
        log(f"  opt state skipped: {e}")
    log(f"  resumed {cks[-1].name} @ step {c['step']}")
    return c["step"]


@torch.no_grad()
def val_loss(model):
    ev = EvalStream()
    tot, n = 0.0, 0
    for x, y in ev.batches(5):
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.autocast(DEVICE, torch.bfloat16):
            logits, _ = model(x)
        tot += nn.functional.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE).float(), y.reshape(-1)).item()
        n += 1
    return tot / n if n else None


def train(max_steps=1000, smoke=False, batch=0):
    assert torch.cuda.is_available() or smoke, "need CUDA (py -3.13) or --smoke"
    torch.backends.cudnn.benchmark = True
    batch = batch or BATCH
    accum_n = 32768 // (batch * SEQ)
    assert accum_n * batch * SEQ == 32768, "eff batch must stay 32768 tokens"
    warmup = min(500, max(10, max_steps // 10))
    log(f"[baseline-train] {DEVICE} seq={SEQ} b={batch} accum={accum_n} warmup={warmup}")
    model = KarthBaseline().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.98), weight_decay=0.01)
    step = load_latest(model, opt)
    loader = MmapBatch(batch=batch)
    model.train()
    accum, t0, micros, ran = 0, time.time(), 0, False
    opt.zero_grad()
    while step < max_steps:
        x, y = loader.next()
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        with torch.autocast(DEVICE, torch.bfloat16):
            logits, _ = model(x)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE).float(), y.reshape(-1)) / GRAD_ACCUM
        loss.backward()
        ran = True
        accum += 1
        micros += 1
        if accum >= accum_n:
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, warmup, max_steps)
            opt.step()
            opt.zero_grad()
            accum = 0
            step += 1
            pacer.rest(log=log)
            if step % 10 == 0:
                if DEVICE == "cuda":
                    torch.cuda.synchronize()
                dt = time.time() - t0
                log(f"  step {step} loss {loss.item() * accum_n:.3f} "
                    f"{micros * batch * SEQ / max(dt, 1e-9):.0f} tok/s ({micros} micros/{dt:.1f}s)")
                t0, micros = time.time(), 0
            if step % VAL_EVERY == 0:
                model.eval()
                v = val_loss(model)
                model.train()
                log(f"  VAL step {step}: {v:.3f}" if v else "  VAL skip (no eval bin)")
            if step % CKPT_EVERY == 0:
                save_ckpt(model, opt, step, loss.item() * accum_n)
            if smoke and step >= 5:
                log("  smoke PASS")
                break
    if ran:
        save_ckpt(model, opt, step, loss.item() * accum_n)
    log("baseline train done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--batch", type=int, default=0)
    a = ap.parse_args()
    train(max_steps=a.steps, smoke=a.smoke, batch=a.batch)


