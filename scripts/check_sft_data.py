"""Verify that the instructions shard is actually SFT-usable.

THE MEASUREMENT
---------------
SFT with completion-only masking needs THREE things to be true in the
written shard, not just in the source data:

  M1  the response marker is present in the shard as a token subsequence
  M2  every COMPLETION SEGMENT is a real completion (not a 2-token sliver
      left over because a random window happened to cut across a pair
      boundary)
  M3  the completion is a reasonable fraction of a 1024-token window

WHY SEGMENTS, NOT RANDOM WINDOWS
--------------------------------
The first version of this check probed random 1024-token windows and took
the LAST marker in each. That measured the wrong thing: a window that cuts
across a pair boundary leaves a sliver after the final marker, and the
check reported "12 of 499 windows have an incomplete completion" — which
is a property of RANDOM WINDOWS, not of the data.

The honest measurement segments the shard by marker (which is exactly what
the trainer will do) and measures the SEGMENTS. So this check and the
trainer agree on what a "completion" is.

  M1  marker present in the shard
  M2  every segment between two markers is a real completion
  M3  the mean segment length is a useful fraction of the window
  M4  the shard's marker spacing is sane (no two markers adjacent)

Run:
    py -3.13 scripts/check_sft_data.py data/v3_smoke
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

MIN_COMPLETION_TOKENS = 8      # below this, the example teaches nothing
MIN_COMPLETION_FRACTION = 0.05  # completion should be >=5% of the window
SEQ = 1024


def find_markers(arr: np.ndarray, marker: list[int]) -> np.ndarray:
    """All start positions of the marker subsequence in the shard."""
    m = len(marker)
    if len(arr) < m:
        return np.empty(0, dtype=np.int64)
    # vectorised-ish: compare on the first marker id, then verify the rest
    first = marker[0]
    idx = np.flatnonzero(arr == first)
    out = []
    for i in idx:
        if i + m > len(arr):
            continue
        if np.array_equal(arr[i:i + m], np.asarray(marker)):
            out.append(i)
    return np.asarray(out, dtype=np.int64)


def check(dirpath: Path, shard: str = "instructions", max_probe: int = 20000) -> dict:
    R: dict = {"dir": str(dirpath), "shard": shard, "gates": {}}

    train_bin = dirpath / f"shard_{shard}_train_u16.bin"
    tok_path = dirpath / "tokenizer-32k-digit.json"
    if not train_bin.exists() or not tok_path.exists():
        R["gates"]["M0_files_present"] = False
        return R
    R["gates"]["M0_files_present"] = True

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_path))
    arr = np.memmap(train_bin, dtype=np.uint16, mode="r")
    R["tokens"] = int(len(arr))
    if len(arr) < 2048:
        R["gates"]["M1_marker_present"] = False
        return R

    marker = tok.encode("\n### Response:\n").ids
    R["marker_ids"] = marker
    R["marker_len"] = len(marker)
    m = len(marker)

    # ---- segment the shard by marker ----------------------------------
    pos = find_markers(arr, marker)
    R["marker_count"] = int(len(pos))
    if len(pos) < 2:
        R["gates"]["M1_marker_present"] = False
        return R
    R["gates"]["M1_marker_present"] = True

    # the COMPLETION of pair i runs from pos[i]+m up to pos[i+1]
    # (pair i for i in 0..n-2; the last pair's completion runs to the end)
    starts = (pos[:-1] + m)
    ends = pos[1:]
    seg_lens = (ends - starts).astype(np.int64)
    # the final pair runs to the end of the shard
    tail_len = len(arr) - (pos[-1] + m)
    if tail_len > 0:
        seg_lens = np.concatenate([seg_lens, np.asarray([tail_len])])

    R["gates"]["M2_completion_present"] = bool((seg_lens > 0).all())
    R["segments"] = int(len(seg_lens))
    R["segments_empty"] = int((seg_lens == 0).sum())
    R["segments_too_short"] = int((seg_lens < MIN_COMPLETION_TOKENS).sum())
    R["gates"]["M2b_completion_substantive"] = (
        R["segments_too_short"] / max(1, len(seg_lens)) < 0.02)

    # M4: no two markers adjacent (that would be an empty completion)
    gaps = pos[1:] - pos[:-1]
    R["min_marker_gap"] = int(gaps.min())
    R["gates"]["M4_markers_not_adjacent"] = bool(gaps.min() > m)

    # M3: completion length distribution
    a = seg_lens
    R["completion_tokens"] = {
        "min": int(a.min()), "p25": int(np.percentile(a, 25)),
        "p50": int(np.percentile(a, 50)), "p75": int(np.percentile(a, 75)),
        "p90": int(np.percentile(a, 90)), "p99": int(np.percentile(a, 99)),
        "max": int(a.max()), "mean": int(a.mean()),
    }
    frac = float(a.mean()) / SEQ
    R["mean_completion_fraction"] = round(frac, 4)
    R["gates"]["M3_completion_substantive"] = frac >= MIN_COMPLETION_FRACTION

    # how many COMPLETE examples fit in one 1024 window?
    # (trainer will sample a window starting at a marker)
    R["examples_per_window"] = round(float(a.mean()) and SEQ / float(a.mean()), 2)

    # ---- show real examples -------------------------------------------
    rng = random.Random(11)
    for _ in range(40):
        i = rng.randrange(0, len(pos) - 1)
        if seg_lens[i] < 40:
            continue
        R["example_prompt"] = tok.decode(
            arr[max(0, pos[i] - 120):pos[i] + m].astype(np.int64).tolist())
        R["example_completion"] = tok.decode(
            arr[starts[i]:starts[i] + 200].astype(np.int64).tolist())
        break

    R["PASS"] = all(R["gates"].values())
    return R


def main() -> None:
    # the decoded examples contain typographic characters (U+FB01 etc.) that
    # the Windows console codec cannot encode -> force UTF-8 stdout
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default="data/v3")
    ap.add_argument("--shard", default="instructions")
    a = ap.parse_args()
    R = check(Path(a.dir), a.shard)
    print(json.dumps({k: v for k, v in R.items() if k != "gates"},
                     indent=2, ensure_ascii=False))
    print()
    for k, v in R["gates"].items():
        print(f"  {k}: {'PASS' if v else 'FAIL'}")
    print(f"\nSFT DATA GATE: {'PASS' if R['PASS'] else 'FAIL'}")
    sys.exit(0 if R["PASS"] else 1)


if __name__ == "__main__":
    main()
