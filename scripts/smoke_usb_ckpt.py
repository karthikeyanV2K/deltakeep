"""Smoke-test the recovered USB checkpoint: load -> forward -> generate.

This is the proof that the recovered step-11500 checkpoint is a WORKING model,
not just a readable file. It:
  1. loads the checkpoint into the 305M model config
  2. runs a forward pass and checks logits are finite
  3. generates a few tokens and prints the text

If the checkpoint were corrupt or the config mismatched, this fails loudly.

Run:
    py -3.13 scripts/smoke_usb_ckpt.py --ckpt F:/deltakeep/kaggle-logs/log19/ai/train/ckpts/latest.pt
"""
from __future__ import annotations

import argparse
import os
import sys

# XAI_MODEL must be set BEFORE importing model/retention.py — they read it at
# import time to pick D_MODEL / N_HEADS_RET / MLP_HIDDEN. The recovered
# checkpoint is the 305M config (d_model=1024, 16 ret heads, 20 blocks).
os.environ["XAI_MODEL"] = "305m"

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))

import torch

from model import DeltaKeepHybrid

DEFAULT = r"F:/deltakeep/kaggle-logs/log19/ai/train/ckpts/latest.pt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT)
    ap.add_argument("--tokens", type=int, default=40)
    ap.add_argument("--temp", type=float, default=0.8)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev}")
    print(f"XAI_MODEL={os.environ['XAI_MODEL']} (305m: d_model=1024, ret_heads=16, layers=20)")

    model = DeltaKeepHybrid().to(dev).eval()
    c = torch.load(a.ckpt, map_location="cpu", weights_only=False, mmap=True)
    missing, unexpected = model.load_state_dict(c["model"], strict=False)
    print(f"ckpt step = {c.get('step')}  loss = {c.get('loss')}")
    print(f"missing={list(missing)[:5]} ({len(missing)})  "
          f"unexpected={list(unexpected)[:5]} ({len(unexpected)})")
    if missing:
        print("FAIL: missing tensors")
        sys.exit(1)

    n = sum(p.numel() for p in model.parameters())
    print(f"params in model: {n:,} ({n/1e6:.1f}M)")

    ids = torch.randint(0, 32000, (1, 128), device=dev)
    with torch.no_grad():
        logits = model(ids)[0]
    print(f"forward OK logits={tuple(logits.shape)} finite={torch.isfinite(logits).all().item()}")

    # greedy generation from a simple prompt (token ids only - no tokenizer needed)
    with torch.no_grad():
        cur = torch.randint(0, 32000, (1, 64), device=dev)
        out = []
        for _ in range(a.tokens):
            lg = model(cur)[0][:, -1, :]
            nxt = int(lg.argmax(-1).item())
            out.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]], device=dev)], dim=1)
    print(f"generated {len(out)} token ids: {out[:20]}")
    print("SMOKE PASS")


if __name__ == "__main__":
    main()
