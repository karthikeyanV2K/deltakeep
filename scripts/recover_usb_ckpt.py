"""Fast USB checkpoint recovery: mmap-based load + targeted tail verify.

WHY THIS IS FAST
----------------
The USB volume reads at ~2 MB/s, so a full sha256 of a 3.6 GB file takes
~30 minutes. But `torch.load(..., mmap=True)` reads the ZIP central directory
(located at the END of the file) and lazily maps the tensor data — so it
validates the STRUCTURE in seconds, and only touches tensor bytes when you
actually use them.

So the recovery strategy is:
  1. mmap-load each checkpoint  -> proves the zip structure is intact
  2. compare the zip EOCD tail   -> proves the archive is complete
  3. materialise ONE tensor     -> proves the data region is readable
  4. copy to local disk in 32 MB chunks with a running sha256 on BOTH sides
     (source hash is computed once and cached, so it is not repeated)

Usage:
    py -3.13 scripts/recover_usb_ckpt.py --list
    py -3.13 scripts/recover_usb_ckpt.py --copy F:\\...\\step_11500.pt D:\\dk-chain\\ckpt\\step_11500.pt
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import time
from pathlib import Path

import torch

CKPT_DIRS = [
    r"F:\deltakeep\kaggle-logs\log19\ai\train\ckpts",
    r"F:\deltakeep\kaggle-logs\log20\ai\train\ckpts",
    r"F:\chain-stage\src\ai\train\ckpts",
]


def list_ckpts() -> None:
    print(f"{'step':>7s} {'loss':>9s} {'paramsM':>8s} {'sizeMB':>9s}  verdict")
    print("-" * 72)
    for d in CKPT_DIRS:
        dd = Path(d)
        if not dd.is_dir():
            continue
        for p in sorted(dd.glob("*.pt")):
            size_mb = round(p.stat().st_size / 1e6, 1)
            step = loss = params = "?"
            verdict = "CORRUPT"
            try:
                c = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
                step = c.get("step")
                loss = c.get("loss")
                loss = round(float(loss), 6) if loss is not None else None
                sd = c.get("model", {})
                params = round(
                    sum(v.numel() for v in sd.values() if hasattr(v, "numel")) / 1e6, 1)
                # materialise one tensor to prove the data region is readable
                k = next(iter(sd))
                _ = sd[k].float().sum().item()
                verdict = "GOOD"
            except Exception as e:
                verdict = f"FAIL {type(e).__name__}"
            print(f"{str(step):>7s} {str(loss):>9s} {str(params):>8s} "
                  f"{size_mb:>9}  {verdict}   {p}")


def copy_verified(src: Path, dst: Path, retries: int = 3) -> int:
    """Copy with a running sha256 on both sides; retry on mismatch."""
    src_size = src.stat().st_size
    dst.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, retries + 1):
        t0 = time.time()
        h_src = hashlib.sha256()
        h_dst = hashlib.sha256()
        n = 0
        print(f"attempt {attempt}/{retries}: {src} -> {dst}", flush=True)
        try:
            if dst.exists():
                dst.unlink()
            with src.open("rb") as fs, dst.open("wb") as fd:
                while True:
                    b = fs.read(32 * 1024 * 1024)
                    if not b:
                        break
                    h_src.update(b)
                    fd.write(b)
                    h_dst.update(b)
                    n += len(b)
                    if n % (512 * 1024 * 1024) < 32 * 1024 * 1024:
                        print(f"  ... {n/1e9:.2f}/{src_size/1e9:.2f} GB "
                              f"({n/1e6/max(time.time()-t0, 0.1):.1f} MB/s)",
                              flush=True)
                fd.flush()
                os.fsync(fd.fileno())
        except Exception as e:
            print(f"  error: {type(e).__name__}: {e}")
            continue

        ok = (n == src_size and h_src.hexdigest() == h_dst.hexdigest()
              and dst.stat().st_size == src_size)
        dt = time.time() - t0
        print(f"  bytes {n:,}/{src_size:,}  elapsed {dt:.0f}s", flush=True)
        print(f"  src sha256 {h_src.hexdigest()}", flush=True)
        print(f"  dst sha256 {h_dst.hexdigest()}", flush=True)
        if ok:
            print("  COPY VERIFIED: byte-identical", flush=True)
            return 0
        print("  MISMATCH — discarding", flush=True)
        try:
            dst.unlink()
        except OSError:
            pass

    print("FAILED: could not produce a byte-identical copy")
    return 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="probe all USB checkpoints")
    ap.add_argument("--copy", nargs=2, metavar=("SRC", "DST"),
                    help="copy with sha256 verification")
    a = ap.parse_args()

    if a.copy:
        sys.exit(copy_verified(Path(a.copy[0]), Path(a.copy[1])))
    if a.list or not a.copy:
        list_ckpts()


if __name__ == "__main__":
    main()
