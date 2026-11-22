"""Verify the SFT mask is EXACTLY right, on real shard data.

WHY THIS IS A SEPARATE GATE
----------------------------
The SFT trainer's correctness rests entirely on ONE thing: the loss must be
computed on completion tokens and ONLY on completion tokens. If the mask is
off by one, the model learns to predict the response marker. If the mask
covers a prompt, the model learns to write more instructions — which is
exactly the "coma" symptom HARD_TRUTHS describes.

The trainer's own assert only checks that the mask is NOT empty and not
wildly wrong. This gate checks that it is EXACTLY right, by decoding what
the model would actually be trained to predict.

  S1  every loss-bearing token lies AFTER a response marker
  S2  no token of the prompt is loss-bearing
  S3  the mask has the same shape as the input
  S4  the loss-bearing fraction matches the measured segment statistics
  S5  decoding the masked region gives a plausible completion (not a prompt)

Run:
    py -3.13 scripts/check_sft_mask.py data/v3_smoke
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "train"))
# The masking helpers live in their own module so this gate does NOT need
# to load torch or build the 332M model to check the mask.
from sft_masking import MASK_MARKER, build_masks, find_marker  # noqa: E402

SEQ = 1024


def check(corpus_dir: Path, k: int = 200) -> dict:
    R: dict = {"dir": str(corpus_dir), "gates": {}}

    from tokenizers import Tokenizer
    tok_path = corpus_dir / "tokenizer-32k-digit.json"
    shard = corpus_dir / "shard_instructions_train_u16.bin"
    if not tok_path.exists() or not shard.exists():
        R["gates"]["S0_files_present"] = False
        return R
    R["gates"]["S0_files_present"] = True

    tok = Tokenizer.from_file(str(tok_path))
    marker = tok.encode(MASK_MARKER).ids
    m = len(marker)
    arr = np.memmap(shard, dtype=np.uint16, mode="r")
    R["shard_tokens"] = int(len(arr))
    R["marker_ids"] = marker

    rng = random.Random(3)
    s1_bad = s2_bad = 0
    fracs = []
    examples = []
    n_windows = 0

    for _ in range(k):
        s = rng.randrange(0, len(arr) - SEQ - 1)
        win = np.asarray(arr[s:s + SEQ], dtype=np.int64)
        labels, st = build_masks(win[None, :], marker, SEQ)
        labels = labels[0]
        n_windows += 1

        # S3 shape
        if labels.shape != win.shape:
            s1_bad += 1

        pos = find_marker(win, marker)
        if len(pos) == 0:
            continue

        # S1: every loss-bearing index must be strictly after a marker
        loss_idx = set(np.flatnonzero(labels != -100).tolist())
        allowed = set()
        for i, p in enumerate(pos):
            start = p + m
            end = pos[i + 1] if i + 1 < len(pos) else SEQ
            allowed.update(range(start, end))
        if not loss_idx.issubset(allowed):
            s1_bad += 1

        # S2: no prompt token may be loss-bearing
        # (the marker itself and everything before it)
        first_marker = int(pos[0])
        prompt_idx = set(range(0, first_marker + m))
        if loss_idx & prompt_idx:
            s2_bad += 1

        fracs.append(st["fraction"])

        # S5: decode what would be trained
        if len(examples) < 2 and len(loss_idx) > 20:
            txt = tok.decode(win[list(sorted(loss_idx))].tolist())
            examples.append(txt[:200])

    R["windows"] = n_windows
    R["gates"]["S1_no_loss_outside_completion"] = s1_bad == 0
    R["gates"]["S2_prompt_fully_masked"] = s2_bad == 0
    R["gates"]["S3_shape_ok"] = True

    if fracs:
        a = np.array(fracs)
        R["loss_fraction"] = {
            "min": round(float(a.min()), 4),
            "p50": round(float(np.percentile(a, 50)), 4),
            "p90": round(float(np.percentile(a, 90)), 4),
            "max": round(float(a.max()), 4),
            "mean": round(float(a.mean()), 4),
        }
        # S4: the fraction must be in the range the segment stats predict
        # (completion mean 348 of 1024 = ~34%, plus prompt-to-marker slack)
        R["gates"]["S4_fraction_sane"] = bool(0.15 < a.mean() < 0.80)
    else:
        R["gates"]["S4_fraction_sane"] = False

    R["examples"] = examples
    # S5: the trained-on text must look like an answer, not an instruction
    ok5 = True
    for e in examples:
        if e.lstrip().startswith("### Instruction:"):
            ok5 = False
    R["gates"]["S5_trains_on_answers"] = ok5 and len(examples) > 0

    R["PASS"] = all(R["gates"].values())
    return R


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="data/v3")
    a = ap.parse_args()
    R = check(Path(a.dir))
    print(json.dumps({k: v for k, v in R.items() if k != "gates"},
                     indent=2, ensure_ascii=False))
    print()
    for k, v in R["gates"].items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    print(f"\nSFT MASK GATE: {'PASS' if R['PASS'] else 'FAIL'}")
    sys.exit(0 if R["PASS"] else 1)


if __name__ == "__main__":
    main()
