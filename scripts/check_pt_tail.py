"""Fast integrity check for a .pt (zip) file by comparing its TAIL bytes.

WHY TAIL ONLY
-------------
A PyTorch .pt is a ZIP archive. The central directory — the thing
`PytorchStreamReader` looks for — lives at the END of the file. If a copy is
interrupted or the USB read glitches, the tail is usually where the damage
shows. Comparing the last 64 KB + the first 4 KB of two files is a ~1 second
check that catches the common corruption modes, instead of a 3.6 GB full hash.

A full sha256 is also available with --full.

Run:
    py -3.13 scripts/check_pt_tail.py A.pt B.pt
    py -3.13 scripts/check_pt_tail.py --full A.pt B.pt
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

HEAD = 4096
TAIL = 65536


def head_tail(p: Path) -> tuple[bytes, bytes]:
    with p.open("rb") as f:
        h = f.read(HEAD)
        f.seek(max(0, p.stat().st_size - TAIL))
        t = f.read(TAIL)
    return h, t


def full_sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--full", action="store_true",
                    help="compute full sha256 (slow: minutes for 3.6GB)")
    a = ap.parse_args()

    paths = [Path(f) for f in a.files]
    for p in paths:
        if not p.exists():
            print(f"MISSING {p}")
            sys.exit(1)
        size = p.stat().st_size
        print(f"\n{p}")
        print(f"  size      : {size:,} bytes")
        h, t = head_tail(p)
        print(f"  head[{HEAD}]   sha256: {hashlib.sha256(h).hexdigest()[:32]}")
        print(f"  tail[{TAIL}]  sha256: {hashlib.sha256(t).hexdigest()[:32]}")
        if a.full:
            print(f"  FULL sha256: {full_sha(p)}")
        # is the tail a valid zip EOCD?
        has_eocd = b"PK\x05\x06" in t
        print(f"  zip EOCD in tail: {has_eocd}")

    if len(paths) >= 2:
        a_h, a_t = head_tail(paths[0])
        b_h, b_t = head_tail(paths[1])
        print("\nCOMPARISON")
        print(f"  head match: {a_h == b_h}")
        print(f"  tail match: {a_t == b_t}")
        print(f"  size match: {paths[0].stat().st_size == paths[1].stat().st_size}")
        print("  VERDICT: IDENTICAL" if (a_h == b_h and a_t == b_t
              and paths[0].stat().st_size == paths[1].stat().st_size)
              else "  VERDICT: DIFFERENT")


if __name__ == "__main__":
    main()
