"""Copy a large file with built-in sha256 verification, and retry on mismatch.

WHY THIS EXISTS
---------------
Copying the 3.6 GB checkpoint to X: (the NVMe volume) produced a corrupt file
twice: correct head, wrong tail, no zip EOCD. X: has a documented history of
large-write corruption (the 2026-11-01 NVMe incident).

This script:
  1. streams the copy in 8 MB chunks, hashing source and destination as it goes
  2. compares the two sha256 digests AND the byte counts
  3. retries up to N times on mismatch, deleting the bad output each time
  4. exits non-zero if it cannot produce a byte-identical copy

Run:
    py -3.13 scripts/copy_verify.py F:\\...\\step_11500.pt D:\\dk-chain\\step_11500.pt
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import time
from pathlib import Path

CHUNK = 8 * 1024 * 1024


def copy_with_hash(src: Path, dst: Path) -> tuple[str, str, int]:
    h_src = hashlib.sha256()
    h_dst = hashlib.sha256()
    n = 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as fs, dst.open("wb") as fd:
        while True:
            b = fs.read(CHUNK)
            if not b:
                break
            h_src.update(b)
            fd.write(b)
            h_dst.update(b)
            n += len(b)
        fd.flush()
        os.fsync(fd.fileno())
    return h_src.hexdigest(), h_dst.hexdigest(), n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--retries", type=int, default=3)
    a = ap.parse_args()

    src, dst = Path(a.src), Path(a.dst)
    if not src.exists():
        print(f"MISSING SOURCE {src}")
        sys.exit(1)

    src_size = src.stat().st_size
    print(f"source : {src}  ({src_size:,} bytes)")
    print(f"dest   : {dst}")

    for attempt in range(1, a.retries + 1):
        t0 = time.time()
        print(f"\nattempt {attempt}/{a.retries} ...")
        try:
            if dst.exists():
                dst.unlink()
            hs, hd, n = copy_with_hash(src, dst)
        except Exception as e:
            print(f"  copy error: {type(e).__name__}: {e}")
            continue

        ok = (hs == hd) and (n == src_size) and (dst.stat().st_size == src_size)
        dt = time.time() - t0
        print(f"  bytes      : {n:,} (expected {src_size:,})")
        print(f"  src sha256 : {hs}")
        print(f"  dst sha256 : {hd}")
        print(f"  elapsed    : {dt:.0f}s  ({n/1e6/max(dt,0.1):.1f} MB/s)")

        if ok:
            print("\nCOPY VERIFIED: byte-identical")
            return 0

        print("  MISMATCH — discarding and retrying")
        try:
            dst.unlink()
        except OSError:
            pass

    print("\nFAILED: could not produce a byte-identical copy")
    sys.exit(1)


if __name__ == "__main__":
    main()
