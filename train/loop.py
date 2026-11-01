"""TRAIN LOOP v2 (FIX-CORE).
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

# AMP: T4 (Turing) has no bf16 tensor cores - set XAI_AMP=fp16 there.
AMP_DTYPE = torch.float16 if os.environ.get("XAI_AMP") == "fp16" else torch.bfloat16
SCALER = (torch.amp.GradScaler("cuda") if AMP_DTYPE is torch.float16
          and DEVICE == "cuda" else None)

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


def save_ckpt(net, opt, step, loss):
    m = net.module if hasattr(net, "module") else net
    blob = {"step": step, "loss": loss, "model": m.state_dict(), "opt": opt.state_dict()}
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
        latest = CKPT_DIR / "latest.pt"
        if latest.exists():
            c = torch.load(str(latest), map_location="cpu", weights_only=False)
            torch.save(c, str(CKPT_DIR / f"step_{c['step']}.pt"))
            ckpts = [CKPT_DIR / f"step_{c['step']}.pt"]
            log(f"  materialized latest.pt -> step_{c['step']}.pt")
        else:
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
        with torch.autocast(DEVICE, AMP_DTYPE):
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
        f"eff={batch * SEQ * accum_n} tok/step | warmup={warmup} cosine -> {LR_MIN} | "
        f"amp={'fp16+scaler' if SCALER is not None else str(AMP_DTYPE)}")
    model = DeltaKeepHybrid().to(DEVICE)
    n_gpu = torch.cuda.device_count() if DEVICE == "cuda" else 1
    net = torch.nn.DataParallel(model) if n_gpu > 1 else model
    if n_gpu > 1:
        log(f"  DataParallel across {n_gpu} GPUs")
        try:
            _x = torch.zeros(2, SEQ, dtype=torch.long, device=DEVICE)
            _y = torch.zeros(2, SEQ, dtype=torch.long, device=DEVICE)
            with torch.autocast(DEVICE, AMP_DTYPE):
                _l = nn.functional.cross_entropy(
                    net(_x).reshape(-1, VOCAB).float(), _y.reshape(-1))
            _l.backward()
            model.zero_grad(set_to_none=True)
        except Exception as e:
            log(f"  DataParallel selftest failed ({e}) - single-GPU fallback")
            net = model
    if optim8bit:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=LR, betas=(0.9, 0.98), weight_decay=0.01)
        log("  optimizer: AdamW8bit (bnb)")
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.98), weight_decay=0.01)
        log("  optimizer: AdamW fp32 states (--optim8bit for v2 long runs)")
    step = load_latest(model, opt)
    min_resume = int(os.environ.get("XAI_MIN_RESUME", "0") or 0)
    if min_resume and step < min_resume:
        log(f"FATAL: resumed step {step} < XAI_MIN_RESUME {min_resume} - "
            f"stale/broken chain state; aborting instead of re-treading "
            f"{(min_resume - step) * 32768 / 1e9:.2f}B tokens")
        sys.exit(1)
    loader = MmapBatch(batch=batch)
    if loader.arr is None:
        log("  WARNING: train_u16.bin missing - random-id smoke data (run data/build_real.py)")
    model.train()
    accum, t0, micros_win, ran = 0, time.time(), 0, False
    opt.zero_grad()
    while step < max_steps:
        x, y = loader.next()
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        with torch.autocast(DEVICE, AMP_DTYPE):
            logits = net(x, use_ckpt=use_ckpt)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, VOCAB).float(), y.reshape(-1)) / accum_n
        if SCALER is not None:
            SCALER.scale(loss).backward()
        else:
            loss.backward()
        ran = True
        accum += 1
        micros_win += 1
        if accum >= accum_n:
            if SCALER is not None:
                SCALER.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, warmup, max_steps)
            if SCALER is not None:
                SCALER.step(opt)
                SCALER.update()
            else:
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
                v = val_loss(net)
                model.train()
                log(f"  VAL step {step}: held-out loss {v:.3f}" if v is not None
                    else "  VAL skip: eval_u16.bin missing (run data/build_real.py)")
            if step % CKPT_EVERY == 0:
                save_ckpt(net, opt, step, loss.item() * accum_n)
            if smoke and step >= 5:
                log("  smoke PASS: 5 optimizer steps, loop + cosine + ckpt paths live")
                break
    if ran:
        save_ckpt(net, opt, step, loss.item() * accum_n)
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


