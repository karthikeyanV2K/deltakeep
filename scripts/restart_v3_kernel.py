"""Restart ONE corpus v3 kernel with the current builder.

WHY A RESTART TOOL
------------------
The instructions kernel was launched with the OLD instruction loader, which
returned after the FIRST dataset that yielded. Measured consequence:
`no_robots` has 9,499 pairs = 3.6M tokens, but the spec allocated 180M
tokens (15% of a 1.2B build) — a 50x shortfall. The corpus would have
shipped 0.3% instructions instead of 15%, and the SFT stage would have had
almost nothing to learn from.

The other 5 kernels are unaffected (they do not use the instruction loader),
so only the instructions kernel is restarted.

Run:
    py -3.13 scripts/restart_v3_kernel.py instructions
    py -3.13 scripts/restart_v3_kernel.py --all
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

sys.path.insert(0, str(HERE))
from push_v3_kernels import ACCOUNT_OWNER, PLAN, kag  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from build_v3_kaggle import build_kernel_py  # noqa: E402

# CONSENT: writes to a family account need that owner's explicit agreement.
# Off unless --i-have-permission is passed to THIS script.
PERMISSION = "--i-have-permission" in sys.argv


def restart(source: str) -> None:
    plan = [p for p in PLAN if p[1] == source]
    if not plan:
        print(f"unknown source {source}")
        return
    alias, src, target = plan[0]
    owner = ACCOUNT_OWNER[alias]
    out_dir = ROOT / "kaggle" / f"v3-{src}"

    kernel = out_dir / "kernel.py"
    kernel.write_text(build_kernel_py(src, target), encoding="utf-8")

    # the builder + dependency are INLINED, so no extra files are needed
    for stale in ("build_v3.py", "instructions.py"):
        p = out_dir / stale
        if p.exists():
            p.unlink()

    print(f"regenerated {kernel} ({kernel.stat().st_size:,} bytes)")
    # CONSENT: a push is a WRITE. This script used to hardcode
    # permission=True, which made the gate in scripts/kag.py a no-op for
    # every caller. The write now happens only when the operator passed
    # --i-have-permission to THIS script.
    rc, out = kag(alias, ["kernels", "push", "-p", str(out_dir)],
                  permission=PERMISSION)
    ok = "successfully pushed" in out.lower() or "version" in out.lower()
    print(f"  {owner}/{out_dir.name}: {'PUSHED' if ok else 'FAILED'}")
    if not ok:
        print(f"  {out.strip()[:400]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="?", default="instructions")
    ap.add_argument("--all", action="store_true",
                    help="restart every source (use only if the builder changed)")
    a = ap.parse_args()
    if a.all:
        for _alias, src, _t in PLAN:
            restart(src)
    else:
        restart(a.source)


if __name__ == "__main__":
    main()
