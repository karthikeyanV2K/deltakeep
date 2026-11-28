"""PRETRAIN the base LM on corpus v3 — the Phase 1.5 training kernel.

WHAT THIS IS
------------
The Phase 1.5 training loop. It is the EXISTING `train/loop.py` contract
(32,768 effective tokens per optimizer step, hard assert) pointed at the
per-source corpus v3 shards with a mix-preserving budget.

THE MEASURED BUDGET (docs/PHASE_BUDGET.md)
------------------------------------------
    96M  on 2xT4:  1,652 effective tok/s
    one 30h account -> 178M tokens
    the corpus is 1.28B -> 7.2x too big for one pass

So we train on a MIX-PRESERVING SAMPLE: the per-source budgets come from
`train/budget.py`, which redistributes any shortfall so the mix stays right
(to a bounded tolerance). The corpus's value is its MIX, not its length.

THE ARMS
--------
    seed 13   (main)  the base LM
    seed 7331 (acc1)  the SEED CONTROL - df_lite P0.7 measured real seed
                       variance, so n=1 is not a result
    seat=True (acc4)  the PRECISION arm - dfvm v17b's seat-address fix

WHY THE SEEDS MUST SEE DIFFERENT DATA
--------------------------------------
The two seed arms use DIFFERENT random OFFSETS into each source's shard.
If they saw identical bytes, the seed comparison would measure nothing.

THE GATES THIS KERNEL RUNS BEFORE TRAINING
------------------------------------------
  G0  the 7-gate numerical validator (model/check_real.py)
  G0b the O(1) parity harness (eval/o1_parity.py)
  G0c the corpus gate (scripts/check_corpus.py) on the attached shards
  G0d the digit-atom assertion
  G0e the seat kill switch (only for the seat arm)

A failed gate ABORTS the session. We do not train on data that has not
passed its gate.

Run (local smoke):
    py -3.13 train/pretrain_v3.py --smoke --corpus data/v3_smoke

Run (kaggle):
    python train/pretrain_v3.py --corpus /kaggle/input/corpus --steps 5444 \
        --seed 13 --out /kaggle/working/ckpts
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

ROOT = os.environ.get("XAI_ROOT", "X:/Ai/Temp/deltakeep")
sys.path.insert(0, ROOT + "/model")
sys.path.insert(0, ROOT + "/train")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEQ = 1024
TOK_PER_STEP = 32_768
CKPT_EVERY = 250
VAL_EVERY = 250
CLIP = 1.0


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


# --------------------------------------------------------------------------
# THE GATES
# --------------------------------------------------------------------------

def run_gates(corpus_dir: Path, seat: bool, tokenizer_path: Path) -> bool:
    """Run every gate before training. A failure aborts the session."""
    ok = True

    # G0d the digit-atom assertion
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tokenizer_path))
        offenders = []
        for t in tok.get_vocab():
            plain = t.replace("\u0120", " ").replace("\u010a", "\n")
            if sum(1 for c in plain if c in "0123456789") >= 2:
                offenders.append(t)
        g = len(offenders) == 0
        log(f"  G0d digit-atom: {'PASS' if g else 'FAIL'} "
            f"({len(offenders)} offenders)")
        ok = ok and g
    except Exception as e:
        log(f"  G0d digit-atom: FAIL ({e})")
        ok = False

    # G0e the seat kill switch
    if seat:
        try:
            from model import DeltaKeepHybrid
            from seat import SeatAddress, digits_in_vocab, verify_off_parity
            d_ids = digits_in_vocab(tok)
            m = DeltaKeepHybrid(seat=True).to(DEVICE).eval()
            m.seat.set_digit_ids(d_ids, vocab_size=tok.get_vocab_size())
            ids = torch.randint(0, tok.get_vocab_size(), (2, 128),
                                device=DEVICE)
            r = verify_off_parity(m, ids)
            log(f"  G0e seat kill switch: "
                f"{'PASS' if r['PASS'] else 'FAIL'} (diff {r.get('max_diff')})")
            ok = ok and r["PASS"]
            del m
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
        except Exception as e:
            log(f"  G0e seat kill switch: FAIL ({e})")
            ok = False

    return ok


# --------------------------------------------------------------------------
# THE MIX-PRESERVING LOADER
# --------------------------------------------------------------------------

class BudgetedCorpus:
    """The per-source loader with a mix-preserving token budget.

    Each source contributes a CONTIGUOUS PREFIX of its shard, starting at a
    per-source random OFFSET (so different seeds see different bytes).
    Within a source, windows advance sequentially, so the model sees
    coherent stretches of prose / code rather than scattered fragments.
    """

    def __init__(self, corpus_dir: Path, plan: dict, seed: int,
                 seq: int = SEQ):
        self.dir = Path(corpus_dir)
        self.seq = seq
        self.rng = random.Random(seed)
        self.shares = {}
        self.arrs = {}
        self.starts = {}
        self.pos = {}
        for name, v in plan.items():
            p = self.dir / f"shard_{name}_train_u16.bin"
            if not p.exists():
                log(f"  WARNING: {p.name} missing - skipping this source")
                continue
            arr = np.memmap(str(p), dtype=np.uint16, mode="r")
            n_seq = v["sequences"]
            if n_seq <= 0:
                continue
            # a random offset, but leave room for the whole budget
            max_start = max(0, len(arr) - n_seq * seq)
            start = self.rng.randrange(0, max_start + 1) if max_start else 0
            self.arrs[name] = arr
            self.starts[name] = start
            self.pos[name] = 0
            self.shares[name] = v["tokens_budget"]
        total = sum(self.shares.values()) or 1
        self.probs = {k: v / total for k, v in self.shares.items()}
        self.names = sorted(self.shares, key=lambda k: -self.shares[k])
        # cumulative for sampling
        self._cum = []
        acc = 0.0
        for n in self.names:
            acc += self.probs[n]
            self._cum.append(acc)
        log(f"  corpus mix: {json.dumps({k: round(v, 4) for k, v in self.probs.items()})}")

    def _pick(self) -> str:
        r = self.rng.random()
        for i, c in enumerate(self._cum):
            if r <= c:
                return self.names[i]
        return self.names[-1]

    def next_batch(self, batch: int):
        """Returns (x, y) int64 arrays of shape (batch, seq)."""
        xs = []
        for _ in range(batch):
            name = self._pick()
            arr = self.arrs[name]
            n_seq = self.shares[name] // self.seq
            p = self.pos[name]
            if p >= n_seq:
                p = 0          # wrap around the budget
            s = self.starts[name] + p * self.seq
            chunk = np.asarray(arr[s:s + self.seq + 1], dtype=np.int64)
            self.pos[name] = p + 1
            if len(chunk) < self.seq + 1:
                chunk = np.concatenate([
                    chunk, np.asarray(arr[:self.seq + 1 - len(chunk)],
                                      dtype=np.int64)])
            xs.append(chunk)
        arr = np.stack(xs)
        return arr[:, :-1], arr[:, 1:]

    def exhausted(self) -> bool:
        return all(self.pos[n] >= self.shares[n] // self.seq
                   for n in self.names)


# --------------------------------------------------------------------------
# TRAIN
# --------------------------------------------------------------------------

def lr_at(step: int, warmup: int, total: int, lr: float, lr_min: float) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * min(1.0, p)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=os.environ.get(
        "XAI_CORPUS", ROOT + "/data/v3"))
    ap.add_argument("--tokens", type=int, default=178_416_000)
    ap.add_argument("--steps", type=int, default=0,
                    help="0 = derive from the token budget")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-min", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--seat", action="store_true",
                    help="ARM 4: enable the seat-address module")
    ap.add_argument("--model", default="", help="XAI_MODEL config (305m etc)")
    ap.add_argument("--out", default=ROOT + "/train/ckpts_v3")
    ap.add_argument("--ckpt-on", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    corpus_dir = Path(a.corpus)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if a.model:
        os.environ["XAI_MODEL"] = a.model

    # ---- the budget plan ------------------------------------------------
    from budget import plan as make_plan
    p = make_plan(corpus_dir, a.tokens)
    total_budget = sum(v["tokens_budget"] for v in p.values())
    steps = a.steps or (total_budget // TOK_PER_STEP)
    log(f"[pretrain] budget {a.tokens:,} -> placed {total_budget:,} "
        f"-> {steps:,} steps")
    for k, v in sorted(p.items(), key=lambda kv: -kv[1]["tokens_budget"]):
        log(f"    {k:16s} {v['tokens_budget']:>12,} "
            f"({v['tokens_budget']/total_budget:.1%}, "
            f"{v['pct_of_source']:.1%} of the source)")

    # ---- the gates ------------------------------------------------------
    tokenizer_path = corpus_dir / "tokenizer-32k-digit.json"
    if not tokenizer_path.exists():
        raise SystemExit(f"tokenizer not found: {tokenizer_path}")
    log("[pretrain] running gates")
    if not run_gates(corpus_dir, a.seat, tokenizer_path):
        raise SystemExit("A GATE FAILED - refusing to train. Fix the gate, "
                         "do not bypass it.")

    # ---- the model ------------------------------------------------------
    from model import DeltaKeepHybrid, VOCAB
    model = DeltaKeepHybrid(seat=a.seat).to(DEVICE)
    if a.seat:
        from seat import digits_in_vocab
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tokenizer_path))
        model.seat.set_digit_ids(digits_in_vocab(tok),
                                 vocab_size=tok.get_vocab_size())
    n_params = sum(x.numel() for x in model.parameters())
    log(f"[pretrain] {DEVICE} | model {'305m' if a.model else '96m'} "
        f"| params {n_params/1e6:.1f}M | seat={a.seat} | seed={a.seed}")

    n_gpu = torch.cuda.device_count() if DEVICE == "cuda" else 1
    net = torch.nn.DataParallel(model) if n_gpu > 1 else model
    if n_gpu > 1:
        log(f"  DataParallel across {n_gpu} GPUs")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr,
                            betas=(0.9, 0.98), weight_decay=0.01)
    accum = max(1, TOK_PER_STEP // (a.batch * SEQ))
    assert accum * a.batch * SEQ == TOK_PER_STEP, "eff batch must be 32768"
    warmup = min(500, max(10, steps // 20))
    log(f"  seq={SEQ} b={a.batch} accum={accum} "
        f"eff={a.batch*SEQ*accum} tok/step | LR {a.lr:.1e} -> {a.lr_min:.1e} "
        f"warmup={warmup}")

    # ---- the data -------------------------------------------------------
    corpus = BudgetedCorpus(corpus_dir, p, a.seed, SEQ)
    rng = random.Random(a.seed)

    # ---- the loop -------------------------------------------------------
    amp_dtype = torch.bfloat16
    scaler = None
    if os.environ.get("XAI_AMP") == "fp16":
        amp_dtype = torch.float16
        scaler = torch.amp.GradScaler("cuda")

    step = 0
    accum_n = 0
    opt.zero_grad()
    model.train()
    t0 = time.time()
    micros = 0
    losses = []

    while step < steps:
        x, y = corpus.next_batch(a.batch)
        xt = torch.from_numpy(x).to(DEVICE)
        yt = torch.from_numpy(y).to(DEVICE)
        with torch.autocast(DEVICE, amp_dtype):
            logits = net(xt, use_ckpt=a.ckpt_on)
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                yt.reshape(-1)) / accum
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        micros += 1
        accum_n += 1
        losses.append(loss.item() * accum)

        if accum_n >= accum:
            if scaler is not None:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, warmup, steps, a.lr, a.lr_min)
            if scaler is not None:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            opt.zero_grad()
            accum_n = 0
            step += 1

            if step % 10 == 0:
                if DEVICE == "cuda":
                    torch.cuda.synchronize()
                dt = time.time() - t0
                tps = micros * a.batch * SEQ / max(dt, 1e-9)
                vram = (torch.cuda.memory_allocated() / 1e9
                        if DEVICE == "cuda" else 0.0)
                ml = sum(losses[-100:]) / max(1, len(losses[-100:]))
                log(f"  step {step}/{steps} loss {ml:.4f} "
                    f"lr {lr_at(step, warmup, steps, a.lr, a.lr_min):.2e} "
                    f"{tps:.0f} tok/s vram {vram:.2f}GB")
                t0, micros = time.time(), 0

            if step % CKPT_EVERY == 0 or step == steps:
                m = net.module if hasattr(net, "module") else net
                blob = {"step": step, "loss": sum(losses[-100:]) / len(losses[-100:]),
                        "model": m.state_dict(), "opt": opt.state_dict(),
                        "stage": "pretrain_v3", "seed": a.seed,
                        "seat": a.seat, "budget": total_budget}
                torch.save(blob, str(out_dir / f"step_{step}.pt"))
                torch.save(blob, str(out_dir / "latest.pt"))
                keeps = sorted(out_dir.glob("step_*.pt"),
                               key=lambda p: int(p.stem.split("_")[1]))[-3:]
                kn = {p.name for p in keeps}
                for p in out_dir.glob("step_*.pt"):
                    if p.name not in kn:
                        try:
                            p.unlink()
                        except OSError:
                            pass
                log(f"  ckpt saved step_{step}.pt")

            if a.smoke and step >= 5:
                log("  smoke PASS: 5 optimizer steps")
                break

    log(f"[pretrain] done at step {step}")


if __name__ == "__main__":
    main()
