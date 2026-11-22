"""SFT — the life stage. Completion-only cross-entropy over instruction pairs.

WHY THIS FILE EXISTS
--------------------
No model in this project has ever had SFT. `HARD_TRUTHS.md` STONE 2 calls it
"the single biggest missing life stage": a base LM is an autocompleter with no
assistant behaviour. Every downstream eval was measuring a base LM trying to
do an assistant's job.

WHY WE WRITE OUR OWN INSTEAD OF USING `trl`
--------------------------------------------
`trl` is not guaranteed on Kaggle's image and its version churn has burned
Kaggle sessions before. This is ~200 lines on top of the existing
`train/loop.py`, and it gives exact control over the three things that matter:
masking, replay, and gates.

THE LOSS
--------
Cross-entropy over COMPLETION tokens only. The prompt (everything up to and
including the `\n### Response:\n` marker) is masked to -100, so the model is
never trained to predict the instruction — only to produce the answer.

    tokens:  ### Instruction:\n{prompt}\n### Response:\n{completion}
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^  ^^^^^^^^^^^^^^^^^^^^^^^^^^^
             MASKED (-100)                 LOSS-BEARING

This is the difference between learning to ANSWER and learning to CONTINUE.
With no masking, SFT teaches the model to write more instructions, which is
exactly the "coma" symptom HARD_TRUTHS describes.

REPLAY
------
10% of the batch is generic pretrain data (unmasked, full CE). This is the
anti-forgetting mechanism, and it is PROVEN in this repo: `domain/dapt.py`
measured LoRA r16 + 5% replay giving py 3.76 -> 3.72 and generic 1.74 -> 1.66
— i.e. zero catastrophic forgetting.

Kill condition: if the generic held-out loss rises more than +0.15 nats over
the base model, the replay is insufficient. Raise it to 25% and re-run. Never
ship a model that traded knowledge for behaviour.

THE MASK IS ASSERTED
--------------------
Before training we verify that >=60% of the loss-bearing tokens are
completion tokens. If the marker detection breaks (a tokenizer change, a
truncation bug), the assert fires instead of the model quietly learning to
predict prompts. This is the same discipline as dfvm's `load_gate`
kill-switch: the feature must be able to FAIL LOUDLY.

Run:
    py -3.13 train/sft.py --smoke --corpus data/v3_smoke
    py -3.13 train/sft.py --steps 4000 --corpus /kaggle/working/v3 \
        --base ckpt/step_36000.pt --lr 1e-4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = os.environ.get("XAI_ROOT", "X:/Ai")
sys.path.insert(0, ROOT + "/model")
sys.path.insert(0, ROOT + "/train")

from model import DeltaKeepHybrid, VOCAB  # noqa: E402
from dataset import ShardCorpus, EvalStream, SEQ  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP_DTYPE = torch.float16 if os.environ.get("XAI_AMP") == "fp16" else torch.bfloat16
SCALER = (torch.amp.GradScaler("cuda")
          if AMP_DTYPE is torch.float16 and DEVICE == "cuda" else None)

LOGF = Path(ROOT + "/train/logs/sft.log")
LOGF.parent.mkdir(parents=True, exist_ok=True)

# the SFT hyper-parameters (MASTER_PLAN.md 2.2)
LR = float(os.environ.get("XAI_SFT_LR", "1e-4"))
LR_MIN = float(os.environ.get("XAI_SFT_LR_MIN", "1e-5"))
REPLAY_FRAC = float(os.environ.get("XAI_SFT_REPLAY", "0.10"))
CLIP = 1.0
CKPT_EVERY = 500
VAL_EVERY = 200
MASK_MARKER = "\n### Response:\n"
MIN_COMPLETION_FRACTION = 0.60   # the mask assert


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def lr_at(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return LR * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return LR_MIN + 0.5 * (LR - LR_MIN) * (1 + math.cos(math.pi * min(1.0, p)))


# --------------------------------------------------------------------------
# MASKING — imported from the shared module so the trainer and the gate
# cannot disagree. See train/sft_masking.py for why it is separate.
# --------------------------------------------------------------------------
from sft_masking import (  # noqa: E402
    MASK_MARKER as _MASK_MARKER,
    MIN_COMPLETION_FRACTION as _MIN_COMP_FRAC,
    assert_mask_healthy,
    build_masks,
    find_marker,
    unmark_replay_windows,
)

MASK_MARKER = _MASK_MARKER
MIN_COMPLETION_FRACTION = _MIN_COMP_FRAC


# --------------------------------------------------------------------------
# EVAL
# --------------------------------------------------------------------------

@torch.no_grad()
def per_source_val(model, corpus_dir: Path, tag: str = "") -> dict:
    """Per-source held-out loss + the instruction-only completion loss.

    The completion loss is the SFT objective itself, measured on held-out
    instruction pairs. It is the number that says whether SFT worked.
    """
    ev = EvalStream(corpus_dir)
    model.eval()
    out: dict = {}
    for s in ev.sources:
        tot, n = 0.0, 0
        for x, y in ev.batches(3, source=s.name):
            xt = torch.from_numpy(x).to(DEVICE).unsqueeze(0)
            yt = torch.from_numpy(y).to(DEVICE).unsqueeze(0)
            with torch.autocast(DEVICE, AMP_DTYPE):
                logits = model(xt)
            l = nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(), yt.reshape(-1))
            tot += l.item()
            n += 1
        if n:
            out[s.name] = round(tot / n, 4)
    model.train()
    if tag:
        log(f"  VAL {tag}: {json.dumps(out)}")
    return out


@torch.no_grad()
def sft_val_loss(model, corpus_dir: Path, tok, n_batches: int = 20) -> float | None:
    """Loss on COMPLETION tokens only, over held-out instruction pairs.

    This is the SFT objective measured on data the model has not seen. If
    this does not go DOWN, SFT is not working, no matter what the blended
    number says.
    """
    marker = tok.encode(MASK_MARKER).ids
    ev = EvalStream(corpus_dir)
    if not any(s.name == "instructions" for s in ev.sources):
        return None
    tot, n = 0.0, 0
    for x, y in ev.batches(n_batches, source="instructions"):
        win = np.concatenate([x, y[-1:]], axis=0) if y.shape[0] else x
        labels, _ = build_masks(x, marker)
        if (labels != -100).sum() == 0:
            continue
        xt = torch.from_numpy(x).to(DEVICE).unsqueeze(0)
        yt = torch.from_numpy(labels).to(DEVICE).unsqueeze(0)
        with torch.autocast(DEVICE, AMP_DTYPE):
            logits = model(xt)
        l = nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(),
            yt.reshape(-1), ignore_index=-100)
        tot += l.item()
        n += 1
    return round(tot / n, 4) if n else None


# --------------------------------------------------------------------------
# TRAIN
# --------------------------------------------------------------------------

def save_ckpt(net, opt, step, loss, out_dir: Path):
    m = net.module if hasattr(net, "module") else net
    blob = {"step": step, "loss": loss, "model": m.state_dict(),
            "opt": opt.state_dict(), "stage": "sft"}
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(blob, str(out_dir / f"step_{step}.pt"))
    torch.save(blob, str(out_dir / "latest.pt"))
    keeps = sorted(out_dir.glob("step_*.pt"),
                   key=lambda p: int(p.stem.split("_")[1]))[-3:]
    keep_names = {p.name for p in keeps}
    for p in out_dir.glob("step_*.pt"):
        if p.name not in keep_names:
            try:
                p.unlink()
            except OSError:
                pass
    log(f"  ckpt saved {out_dir / f'step_{step}.pt'}")


def load_base(model, path: str | None) -> int:
    if not path:
        return 0
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"base checkpoint not found: {p}")
    c = torch.load(str(p), map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(c["model"], strict=False)
    if missing:
        raise SystemExit(f"base checkpoint does not fit the model: "
                         f"missing {list(missing)[:5]}")
    log(f"  base loaded {p.name} @ step {c.get('step')} "
        f"(loss {c.get('loss')})")
    return int(c.get("step", 0))


def train(args):
    corpus_dir = Path(args.corpus)
    out_dir = Path(args.out or (ROOT + "/train/ckpts_sft"))

    # ---- tokenizer (needed for the marker) -----------------------------
    tok_path = corpus_dir / "tokenizer-32k-digit.json"
    if not tok_path.exists():
        raise SystemExit(f"tokenizer not found: {tok_path}")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_path))
    marker = tok.encode(MASK_MARKER).ids
    log(f"[sft] marker {MASK_MARKER!r} -> {marker}")

    # ---- data -----------------------------------------------------------
    corpus = ShardCorpus(corpus_dir, split="train")
    log(f"[sft] corpus: {json.dumps(corpus.mix_report()['sources'])}")

    # ---- model ----------------------------------------------------------
    model = DeltaKeepHybrid().to(DEVICE)
    n_gpu = torch.cuda.device_count() if DEVICE == "cuda" else 1
    net = torch.nn.DataParallel(model) if n_gpu > 1 else model
    if n_gpu > 1:
        log(f"  DataParallel across {n_gpu} GPUs")
    base_step = load_base(model, args.base)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.98),
                            weight_decay=0.01)

    seq = SEQ
    batch = args.batch
    accum_n = max(1, 32768 // (batch * seq))
    warmup = min(200, max(10, args.steps // 20))
    log(f"[sft] {DEVICE} | seq={seq} b={batch} accum={accum_n} "
        f"eff={batch * seq * accum_n} tok/step | LR {LR:.1e} -> {LR_MIN:.1e} "
        f"warmup={warmup} | replay={REPLAY_FRAC:.0%} | "
        f"amp={AMP_DTYPE} | base_step={base_step}")

    # ---- the mask assert, BEFORE any training --------------------------
    # The check MUST sample from the instructions shard. The corpus mix is
    # mostly fineweb (39%), which has no response markers — sampling from
    # the mix made the assert fire on a healthy corpus. That is the assert
    # doing its job (refusing to train on all-masked data), but the CHECK
    # was sampling the wrong population.
    rng = random.Random(0)
    xb, _ = corpus.next_mixed(batch, instruction_frac=1.0, rng=rng)
    labels, stats = build_masks(xb, marker, seq)
    log(f"[sft] MASK CHECK (instructions shard): {stats}")
    assert_mask_healthy(stats)
    frac = stats["fraction"]
    if frac < MIN_COMPLETION_FRACTION:
        log(f"  WARNING: loss-bearing fraction {frac:.1%} < "
            f"{MIN_COMPLETION_FRACTION:.0%} - the windows are mostly prompt")

    step = base_step
    t0 = time.time()
    micros = 0
    accum = 0
    opt.zero_grad()
    model.train()
    rng = random.Random(args.seed)

    while step - base_step < args.steps:
        # ---- build the batch: instruction windows + replay --------------
        n_replay = int(batch * REPLAY_FRAC)
        n_sft = batch - n_replay
        if n_sft > 0:
            xs, _ = corpus.next_mixed(n_sft, instruction_frac=1.0, rng=rng)
        else:
            xs = None
        if n_replay > 0:
            xr, _ = corpus.next_batch(n_replay, rng)
            if xs is None:
                xs = xr
            else:
                xs = np.concatenate([xs, xr], axis=0)

        labels, st = build_masks(xs, marker, seq)
        # A REPLAY window is one with no response marker at all (it came
        # from the generic corpus, not the instructions shard). Such a window
        # is fully masked by build_masks, so we un-mask it: the replay stream
        # is plain LM training on the next token, which is the whole point
        # of replay — it keeps the generic knowledge alive.
        n_replay_seen = unmark_replay_windows(xs, labels, marker)

        xt = torch.from_numpy(xs).to(DEVICE)
        yt = torch.from_numpy(labels).to(DEVICE)

        with torch.autocast(DEVICE, AMP_DTYPE):
            logits = net(xt, use_ckpt=args.ckpt_on)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                yt.reshape(-1), ignore_index=-100) / accum_n
        if SCALER is not None:
            SCALER.scale(loss).backward()
        else:
            loss.backward()
        micros += 1
        accum += 1

        if accum >= accum_n:
            if SCALER is not None:
                SCALER.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            for g in opt.param_groups:
                g["lr"] = lr_at(step - base_step, warmup, args.steps)
            if SCALER is not None:
                SCALER.step(opt)
                SCALER.update()
            else:
                opt.step()
            opt.zero_grad()
            accum = 0
            step += 1

            if step % 10 == 0:
                if DEVICE == "cuda":
                    torch.cuda.synchronize()
                dt = time.time() - t0
                tps = micros * batch * seq / max(dt, 1e-9)
                vram = (torch.cuda.memory_allocated() / 1e9
                        if DEVICE == "cuda" else 0.0)
                log(f"  step {step} loss {loss.item() * accum_n:.3f} "
                    f"lr {lr_at(step - base_step, warmup, args.steps):.2e} "
                    f"{tps:.0f} tok/s vram {vram:.2f}GB")
                t0, micros = time.time(), 0

            if step % VAL_EVERY == 0:
                ps = per_source_val(net, corpus_dir, f"step {step}")
                sl = sft_val_loss(net, corpus_dir, tok)
                log(f"  VAL step {step}: sft_completion_loss={sl} "
                    f"per_source={json.dumps(ps)}")
                with open(out_dir.parent / "sft_val.jsonl", "a",
                          encoding="utf-8") as f:
                    f.write(json.dumps({"step": step, "sft_loss": sl,
                                        "per_source": ps}) + "\n")

            if step % CKPT_EVERY == 0:
                save_ckpt(net, opt, step, loss.item() * accum_n, out_dir)

            if args.smoke and (step - base_step) >= 5:
                log("  smoke PASS: 5 optimizer steps, mask + replay + "
                    "ckpt paths live")
                break

    save_ckpt(net, opt, step, loss.item() * accum_n, out_dir)
    log(f"sft done at step {step}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--corpus", default=os.environ.get(
        "XAI_CORPUS", ROOT + "/data/v3"))
    ap.add_argument("--base", default="", help="base LM checkpoint to start from")
    ap.add_argument("--out", default="")
    ap.add_argument("--ckpt-on", action="store_true",
                    help="gradient checkpointing")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
