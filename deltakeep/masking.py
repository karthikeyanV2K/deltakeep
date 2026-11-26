"""The completion-only SFT mask - the thing that makes SFT teach ANSWERS.

WHY
---
Without masking, SFT teaches the model to write MORE INSTRUCTIONS - the
exact "coma" symptom HARD_TRUTHS describes. With masking, it learns to
ANSWER.

The loss is computed over the COMPLETION tokens only; the prompt is
masked to -100 (which PyTorch's cross_entropy ignores).

HOW
---
A 1024-token window holds ~2.94 instruction pairs, so the loss-bearing
region of pair i runs to just before the NEXT marker.

    ### Instruction:
    <prompt>                     <- masked (label -100)
    ### Response:
    <completion>                 <- the loss
    ### Instruction:              <- masked (it is the next pair's prompt)

THE ASSERTION
-------------
If no window contains the marker, the loss is UNDEFINED (every label is
-100 and cross_entropy returns NaN). So the mask must be checked BEFORE
training, and the build must ABORT rather than train on all-masked data.
"""
from __future__ import annotations

import numpy as np

# the marker the instruction pairs use
RESPONSE_MARKER = "\n### Response:\n"


def find_marker(arr: np.ndarray, marker) -> np.ndarray:
    """The positions where the marker starts in `arr`."""
    m = len(marker)
    if len(arr) < m:
        return np.empty(0, dtype=np.int64)
    idx = np.flatnonzero(arr == marker[0])
    out = []
    for i in idx:
        if i + m > len(arr):
            continue
        if np.array_equal(arr[i:i + m], np.asarray(marker)):
            out.append(i)
    return np.asarray(out, dtype=np.int64)


def completion_mask(windows: np.ndarray, marker) -> tuple[np.ndarray, dict]:
    """The SFT labels: -100 everywhere except the completions.

    windows: (B, T) int64 token ids
    marker:  the response marker's token ids

    Returns: (labels, stats) where labels is (B, T) int64 with the
    completion tokens' ids and -100 elsewhere.
    """
    B = windows.shape[0]
    labels = np.full_like(windows, -100, dtype=np.int64)
    n_loss = n_total = n_with = 0
    m = len(marker)
    for b in range(B):
        pos = find_marker(windows[b], marker)
        n_total += windows.shape[1]
        if len(pos) == 0:
            continue
        n_with += 1
        for i, p in enumerate(pos):
            start = p + m
            end = pos[i + 1] if i + 1 < len(pos) else windows.shape[1]
            if end > start:
                labels[b, start:end] = windows[b, start:end]
                n_loss += end - start
    stats = {
        "loss_tokens": n_loss,
        "total_tokens": n_total,
        "fraction": n_loss / max(1, n_total),
        "windows_with_loss": n_with,
        "windows_total": B,
    }
    return labels, stats


def unmark_replay_windows(windows: np.ndarray, labels: np.ndarray,
                          marker) -> int:
    """Replay windows have no marker, so their labels are all -100.

    For the 10% generic replay stream we want the loss on EVERYTHING -
    so we unmark those windows. Returns how many were unmarked.
    """
    n = 0
    for b in range(windows.shape[0]):
        if len(find_marker(windows[b], marker)) == 0:
            labels[b] = windows[b]
            n += 1
    return n


def assert_mask_healthy(stats: dict, min_fraction: float = 0.05) -> None:
    """Abort if the mask is broken.

    A mask that loses < min_fraction of its tokens is a mask that will
    produce a NaN loss or a vacuous gradient. Better to stop.
    """
    if stats.get("windows_with_loss", 0) == 0:
        raise SystemExit(
            "FATAL: no window contained the response marker. "
            "Refusing to train on all-masked data.")
    if stats.get("fraction", 0.0) < min_fraction:
        raise SystemExit(
            f"FATAL: only {stats['fraction']:.1%} of tokens are "
            f"loss-bearing (need {min_fraction:.0%}). The mask is broken.")
