"""Hash + probe every checkpoint on the USB drive (F:) — the recovered chain state.

WHY THIS EXISTS
---------------
The Kaggle chain dataset `family-acc1/deltakeep-chain-v18` returns HTTP 403
from all 4 accounts, so the 3-day run's checkpoint appeared unreachable.
It was NOT lost: it was on the USB drive (F:, DriveType 2 = Removable).

However, the USB volume has produced CORRUPT reads during large copies:
  - a copy to X: came out 465 bytes LONG with a broken zip tail
  - a copy to D: came out 11 MB LONG
So the source files themselves must be probed, not assumed good.

For each checkpoint this script:
  1. reads it end-to-end in 8 MB chunks, hashing as it goes
  2. compares bytes read against the file size on disk
  3. tries a torch.load (mmap) to see if the zip structure is intact
  4. prints a verdict: GOOD / TRUNCATED / CORRUPT / READ-ERROR

Run:
    py -3.13 scripts/verify_usb_ckpts.py
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import torch

CANDIDATES = [
    r"F:\deltakeep\kaggle-logs\log19\ai\train\ckpts",
    r"F:\deltakeep\kaggle-logs\log20\ai\train\ckpts",
    r"F:\chain-stage\src\ai\train\ckpts",
]


def hash_file(p: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    with p.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
            n += len(b)
    return h.hexdigest(), n


def probe(p: Path) -> dict:
    row: dict = {"path": str(p)}
    try:
        size = p.stat().st_size
        row["size"] = size
    except OSError as e:
        row["verdict"] = f"STAT-ERROR {e}"
        return row

    t0 = time.time()
    try:
        sha, n = hash_file(p)
    except Exception as e:
        row["verdict"] = f"READ-ERROR {type(e).__name__}"
        return row

    row["sha256"] = sha
    row["read"] = n
    row["hash_secs"] = round(time.time() - t0, 1)

    if n != size:
        row["verdict"] = f"TRUNCATED read={n:,} disk={size:,}"
        return row

    try:
        c = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        row["step"] = c.get("step")
        loss = c.get("loss")
        row["loss"] = round(float(loss), 6) if loss is not None else None
        sd = c.get("model", {})
        row["tensors"] = len(sd) if isinstance(sd, dict) else 0
        if isinstance(sd, dict):
            row["params_m"] = round(
                sum(v.numel() for v in sd.values() if hasattr(v, "numel")) / 1e6, 1)
        row["verdict"] = "GOOD"
    except Exception as e:
        row["verdict"] = f"CORRUPT {type(e).__name__}"
    return row


def main() -> None:
    rows = []
    for d in CANDIDATES:
        dd = Path(d)
        if not dd.is_dir():
            continue
        for p in sorted(dd.glob("*.pt")):
            print(f"probing {p} ...", flush=True)
            rows.append(probe(p))

    if not rows:
        print("no checkpoints found")
        return

    print()
    print(f"{'step':>7s} {'loss':>9s} {'paramsM':>8s} {'size':>14s}  verdict")
    print("-" * 76)
    for r in rows:
        print(f"{str(r.get('step','?')):>7s} {str(r.get('loss','?')):>9s} "
              f"{str(r.get('params_m','?')):>8s} {str(r.get('size','?')):>14s}  "
              f"{r.get('verdict')}")
        print(f"{'':42s}  sha256={r.get('sha256','?')[:32]}")

    good = [r for r in rows if r.get("verdict") == "GOOD"]
    if good:
        best = max(good, key=lambda r: r.get("step") or 0)
        print(f"\nUSABLE: {best['path']}")
        print(f"  step={best['step']} loss={best['loss']} params={best['params_m']}M")
        print(f"  sha256={best['sha256']}")
    else:
        print("\nNO USABLE CHECKPOINT ON USB")


if __name__ == "__main__":
    main()
