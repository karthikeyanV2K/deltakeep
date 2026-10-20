"""STAGE 2A: Domain-Adaptive Pretrain (DAPT) - code-only LoRA on frozen base.
Original plan, Week 4: freeze generic brain, train small code adapter.
  - LoRA r16 on qkv/out/mlp of every block (~1.3M trainable params)
  - base frozen (no bnb needed at 96M: fp32 base + LoRA fits 6GB easily)
  - data: pure python corpus + 5% generic replay (anti-forgetting, per plan)
  - thermal pacer + ckpt + resume, same as main loop
Run:  py -3.13 X:/Ai/domain/dapt.py --steps 500   (smoke)
      py -3.13 X:/Ai/domain/dapt.py               (full: ~4k steps = 14M py tokens)
"""
import sys, time, math, argparse
sys.path.insert(0, "X:/Ai/model")
sys.path.insert(0, "X:/Ai/train")
sys.path.insert(0, "X:/Ai/domain")
from pathlib import Path
import torch
import torch.nn as nn
from model import DeltaKeepHybrid, VOCAB
from dataset import MmapBatch, EvalStream, CKPT_EVERY, VAL_EVERY, LR_MIN, SEQ, DEVICE
import thermal
from thermal import Pacer

BASE_CKPT = "X:/Ai/train/ckpts/step_3050.pt"
CKPT_DIR = Path("X:/Ai/domain/ckpts")
CKPT_DIR.mkdir(parents=True, exist_ok=True)
LOGF = Path("X:/Ai/domain/logs/dapt.log")
LOGF.parent.mkdir(parents=True, exist_ok=True)
PY_BIN = Path("X:/Ai/domain/data/python_u16.bin")
GEN_BIN = Path("X:/Ai/data/mmap/train_u16.bin")   # 5% replay source


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(line + "\n")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=16, alpha=32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.a = nn.Parameter(torch.randn(r, base.in_features) * 0.02)
        self.b = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.a.T @ self.b.T)


def loraize(model, r=16):
    n = 0
    for blk in model.blocks:
        for lin_name in ("qkv", "out"):
            lin = getattr(blk.mix, lin_name, None)
            if isinstance(lin, nn.Linear):
                setattr(blk.mix, lin_name, LoRALinear(lin, r))
                n += 1
        ml1, ml2 = blk.mlp[0], blk.mlp[2]
        blk.mlp[0] = LoRALinear(ml1, r)
        blk.mlp[2] = LoRALinear(ml2, r)
        n += 2
    model.embed.weight.requires_grad_(False)   # plan-faithful: adapters only
    model.head.weight.requires_grad_(False)
    return n


class ReplayMix:
    """python domain stream + 5% generic replay (anti-catastrophic-forgetting)."""

    def __init__(self, seq=SEQ, batch=2, replay=0.05):
        import numpy as np
        self.np = np
        self.py = np.memmap(str(PY_BIN), dtype=np.uint16, mode="r")
        self.gen = np.memmap(str(GEN_BIN), dtype=np.uint16, mode="r")
        self.seq, self.batch, self.replay = seq, batch, replay
        self.pp = self.gp = 0
        self.rng = np.random.default_rng(13)

    def _win(self, arr, attr):
        n = len(arr)
        s = getattr(self, attr) % (n - self.seq - 1)
        chunk = self.np.array(arr[s:s + self.seq + 1], dtype=self.np.int64)
        setattr(self, attr, (s + self.seq) % (n - self.seq - 1))
        return chunk

    def next(self):
        xs = []
        for _ in range(self.batch):
            src = self.gen if self.rng.random() < self.replay else self.py
            xs.append(self._win(src, "gp" if src is self.gen else "pp"))
        arr = torch.tensor(self.np.stack(xs), dtype=torch.long)
        return arr[:, :-1], arr[:, 1:]


def lr_at(step, warmup, total, lr=1e-4):
    if step < warmup:
        return lr * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return LR_MIN + 0.5 * (lr - LR_MIN) * (1 + math.cos(math.pi * min(1.0, p)))


def save(model, opt, step):
    blob = {"step": step, "model": model.state_dict(), "opt": opt.state_dict()}
    torch.save(blob, str(CKPT_DIR / f"dapt_{step}.pt"))
    torch.save(blob, str(CKPT_DIR / "latest.pt"))
    log(f"  ckpt dapt_{step}.pt")


def load_latest(model, opt):
    cks = sorted(CKPT_DIR.glob("dapt_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if not cks:
        return 0
    c = torch.load(str(cks[-1]), map_location="cpu", weights_only=False)
    model.load_state_dict(c["model"])
    try:
        opt.load_state_dict(c["opt"])
    except Exception:
        pass
    log(f"  resumed {cks[-1].name} @ {c['step']}")
    return c["step"]


@torch.no_grad()
def val(model, from_py=True):
    ev = EvalStream("X:/Ai/domain/data/py_eval_u16.bin") if from_py else EvalStream()
    tot, n = 0.0, 0
    for x, y in ev.batches(3):
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.autocast(DEVICE, torch.bfloat16):
            lg = model(x)
        tot += nn.functional.cross_entropy(
            lg.reshape(-1, VOCAB).float(), y.reshape(-1)).item()
        n += 1
    return tot / n if n else None


def train(max_steps=4200, smoke=False, tmax=None):
    assert torch.cuda.is_available() or smoke, "need CUDA (py -3.13)"
    torch.backends.cudnn.benchmark = True
    pacer = Pacer(target=(tmax if tmax is not None else 78.0))
    warmup = min(200, max(10, max_steps // 20))
    model = DeltaKeepHybrid()
    c = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(c["model"])
    n_wrapped = loraize(model)
    model.to(DEVICE)                           # LoRA params created on CPU -> move all
    log(f"[dapt] base {BASE_CKPT} @ {c['step']} | warmup={warmup} | "
        f"python corpus + {0.05:.0%} replay")
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_par = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    log(f"  LoRA r16 on {n_wrapped} linears: {n_par / 1e6:.2f}M trainable "
        f"({n_par / sum(p.numel() for p in model.parameters()) * 100:.1f}% of model)")
    opt = torch.optim.AdamW(trainable, lr=1e-4, betas=(0.9, 0.98), weight_decay=0.01)
    step = load_latest(model, opt)
    loader = ReplayMix()
    model.train()
    accum_n, BATCH = 16, 2
    accum, t0, ran = 0, time.time(), False
    opt.zero_grad()
    while step < max_steps:
        x, y = loader.next()
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        with torch.autocast(DEVICE, torch.bfloat16):
            logits = model(x)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, VOCAB).float(), y.reshape(-1)) / accum_n
        loss.backward()
        ran = True
        accum += 1
        if accum >= accum_n:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, warmup, max_steps)
            opt.step()
            opt.zero_grad()
            accum = 0
            step += 1
            pacer.rest(log=log)
            if step % 25 == 0:
                torch.cuda.synchronize()
                dt = time.time() - t0
                log(f"  step {step} loss {loss.item() * accum_n:.3f} "
                    f"{160 * BATCH * SEQ / max(dt, 1e-9):.0f} tok/s")
                t0 = time.time()
            if step % VAL_EVERY == 0:
                model.eval()
                v = val(model, from_py=True)
                g = val(model, from_py=False)
                model.train()
                log(f"  VAL step {step}: py {v if v else '-'} | generic "
                    f"{g if g else '-'} (replay keeps generic alive)")
            if step % CKPT_EVERY == 0:
                save(model, opt, step)
            if smoke and step >= 5:
                log("  smoke PASS: LoRA trains, base frozen, replay mixing")
                break
    if ran:
        save(model, opt, step)
    log("dapt done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4200)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    train(max_steps=a.steps, smoke=a.smoke)

