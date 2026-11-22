"""SFT masking — completion-only loss masks.

WHY A SEPARATE MODULE
----------------------
The masking logic is the ONE thing the SFT trainer's correctness rests on,
and it must be testable WITHOUT loading the model. `train/sft.py` imports
torch + the model at module load; a gate that wants to check the mask
should not have to build a 332M-parameter network to do it.

So the masking lives here, and both `train/sft.py` and
`scripts/check_sft_mask.py` import it. One implementation, one truth.

THE MASK
--------
    tokens:  ### Instruction:\n{prompt}\n### Response:\n{completion}
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^  ^^^^^^^^^^^^^^^^^^^^^^^^^^^
             MASKED (-100)                 LOSS-BEARING

A 1024-token window contains ~2.94 instruction pairs (measured), so a window
is NOT one example. The loss-bearing region of pair i runs from just after
its marker to just before the NEXT marker (or the end of the window).

WHY "UP TO THE NEXT MARKER": if we masked only the first marker, the other
pairs' PROMPTS would also be loss-bearing, and the model would be trained to
write more instructions — exactly the "coma" symptom HARD_TRUTHS describes.

The marker itself is masked. The model is GIVEN "### Response:"; it should
not have to predict the literal marker.
"""
from __future__ import annotations

import numpy as np

MASK_MARKER = "\n### Response:\n"
MIN_COMPLETION_FRACTION = 0.60   # the mask assert threshold


def find_marker(arr: np.ndarray, marker: list[int]) -> np.ndarray:
    """All start positions of the marker subsequence in arr."""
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


def build_masks(windows: np.ndarray, marker: list[int],
                seq: int | None = None) -> tuple[np.ndarray, dict]:
    """Build the loss mask for a batch of windows.

    Returns (labels, stats) where labels use -100 for masked positions.
    """
    B = windows.shape[0]
    labels = np.full_like(windows, -100, dtype=np.int64)
    n_loss = 0
    n_total = 0
    n_windows_with_loss = 0
    m = len(marker)
    for b in range(B):
        pos = find_marker(windows[b], marker)
        n_total += windows.shape[1]
        if len(pos) == 0:
            continue
        n_windows_with_loss += 1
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
        "windows_with_loss": n_windows_with_loss,
        "windows_total": B,
    }
    return labels, stats


def assert_mask_healthy(stats: dict) -> None:
    """The mask assert. If the marker detection breaks, this fires.

    Same discipline as dfvm's `load_gate` kill-switch: the feature must be
    able to FAIL LOUDLY rather than silently training on the wrong tokens.
    """
    if stats["windows_with_loss"] == 0:
        raise SystemExit(
            "FATAL: no window contained the response marker. The tokenizer "
            "or the shard layout changed. Refusing to train on all-masked "
            "data (the loss would be undefined).")
    frac = stats["fraction"]
    if frac < MIN_COMPLETION_FRACTION * 0.25:
        raise SystemExit(
            f"FATAL: only {frac:.1%} of tokens are loss-bearing "
            f"(expected >= {MIN_COMPLETION_FRACTION * 0.25:.0%}). The mask "
            f"is broken.")


def unmark_replay_windows(windows: np.ndarray, labels: np.ndarray,
                           marker: list[int]) -> int:
    """Give plain-LM windows their full loss back.

    A REPLAY window is one with no response marker at all (it came from the
    generic corpus, not the instructions shard). build_masks fully masks it,
    which would throw away the entire point of replay: keeping generic
    knowledge alive. So we un-mask it — the replay stream is plain LM
    training on the next token.

    Returns the number of windows un-masked.
    """
    n = 0
    for b in range(windows.shape[0]):
        if len(find_marker(windows[b], marker)) == 0:
            labels[b] = windows[b]
            n += 1
    return n
