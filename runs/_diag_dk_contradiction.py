"""WHY does the probe disagree with the checkpoint's own training loss?

THE CONTRADICTION
=================
At step 1000 the checkpoint's embedded training loss is 6.1354 nats.
The probe measures, on the LOCAL corpus shards:
    fineweb 10.0279 | wikipedia 10.2928 | instructions 10.3048
    stories 10.1330 | drills 4.6531
With the kernel's logged mix weights, those per-source losses CANNOT average
to 6.14: solving for the missing `python` source gives a loss of -28 nats.
So at least one of these facts is wrong:
    (a) the local shards are not the corpus the model was trained on, or
    (b) the probe's loss is computed wrongly, or
    (c) the training mix was not sampled the way the log's budget split
        suggests.

This script separates them by LOOKING AT WHAT THE MODEL PREDICTS.
If the model produces coherent English on a fineweb prefix, its loss on
fineweb cannot be 10.03 nats and the probe is wrong. If it produces
garbage, the model really is bad on fineweb and the corpus is different.

Read-only.
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np
import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
_spec = importlib.util.spec_from_file_location(
    "dk_model", ROOT / "model" / "model.py")
_mod = importlib.util.module_from_spec(_spec)
sys.modules["dk_model"] = _mod
_spec.loader.exec_module(_mod)
DeltaKeepHybrid = _mod.DeltaKeepHybrid

CKPT = ROOT / "runs" / "s13_output" / "ckpts" / "step_1000.pt"
CORPUS = ROOT / "data" / "v3"
torch.set_num_threads(4)


def shard_tokens(shard, split, offset, n=1024):
    p = CORPUS / f"shard_{shard}_{split}_u16.bin"
    arr = np.memmap(str(p), dtype=np.uint16, mode="r")
    return torch.from_numpy(
        np.asarray(arr[offset:offset + n + 1], dtype=np.int64)).unsqueeze(0)


def main() -> int:
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(CORPUS / "tokenizer-32k-digit.json"))

    blob = torch.load(CKPT, map_location="cpu", weights_only=True)
    net = DeltaKeepHybrid(seat=False)
    net.load_state_dict(blob["model"])
    net.eval()
    print(f"checkpoint step {blob.get('step')}, embedded loss "
          f"{blob.get('loss'):.4f}")
    print()

    for src in ("fineweb", "drills", "stories", "wikipedia"):
        print("=" * 76)
        print(f"SOURCE {src}")
        print("=" * 76)
        # --- the loss at MANY offsets, to rule out a pathological slice ---
        losses = []
        for off in (1_000_000, 5_000_000, 20_000_000, 60_000_000, 120_000_000):
            ids = shard_tokens(src, "train", off)
            with torch.no_grad():
                logits = net(ids[:, :-1])
            l = nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                ids[:, 1:].reshape(-1)).item()
            losses.append(l)
            print(f"  loss at offset {off:>12,}: {l:8.4f}")
        print(f"  -> mean {sum(losses)/len(losses):.4f}  "
              f"min {min(losses):.4f}  max {max(losses):.4f}")

        # --- what does it PREDICT? ---
        ids = shard_tokens(src, "train", 1_000_000)
        with torch.no_grad():
            logits = net(ids[:, :1])
        top = logits[0, 0].topk(8)
        toks = [int(t) for t in top.indices]
        probs = [float(p) for p in top.values.softmax(-1)]
        print(f"  given the first token {int(ids[0,0])} "
              f"({tk.decode([int(ids[0,0])])!r}):")
        print(f"    top-8 next tokens: "
              + ", ".join(f"{tk.decode([t])!r} {p:.3f}"
                          for t, p in zip(toks, probs)))
        # --- greedy generation, 40 tokens ---
        gen = [int(ids[0, 0])]
        with torch.no_grad():
            for _ in range(40):
                l2 = net(torch.tensor([gen], dtype=torch.long))
                gen.append(int(l2[0, -1].argmax()))
        print(f"    greedy continuation: {tk.decode(gen[1:])!r}")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
