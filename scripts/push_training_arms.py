"""Push the TRAINING arms (not the corpus build kernels).

WHY THIS IS SEPARATE
--------------------
scripts/push_v3_kernels.py pushes the CORPUS BUILD kernels. Pushing
those again restarts an 8-hour build we already have. We want to push
the TRAINING arms.

THE 4 ARMS
----------
    ARM 1  main   dk-pretrain-s13    seed 13    the base LM
    ARM 2  acc1   dk-pretrain-s7331  seed 7331  the seed control
    ARM 4  acc4   dk-pretrain-seat   seed 4242  the precision arm
    ARM 3  acc3   dk-sft                          the unlock (needs ARM 1)

Run:
    py -3.13 scripts/push_training_arms.py
    py -3.13 scripts/push_training_arms.py --sft-only
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from push_v3_kernels import ACCOUNT_OWNER, kag  # noqa: E402

ARMS = [
    ("main", "dk-pretrain-s13"),
    ("acc1", "dk-pretrain-s7331"),
    ("acc4", "dk-pretrain-seat"),
]
SFT = ("acc3", "dk-sft")

# CONSENT: writes to a family account need that owner's explicit agreement.
# Off unless --i-have-permission is passed to THIS script.
CONSENT = False


def push(alias: str, arm: str, force: bool = False) -> bool:
    owner = ACCOUNT_OWNER[alias]
    d = ROOT / "kaggle" / arm
    if not (d / "kernel.py").exists():
        print(f"  {arm:20s} NO KERNEL - skipped")
        return False
    if not force:
        rc, out = kag(alias, ["kernels", "status", f"{owner}/{arm}"])
        if rc == 0 and "KernelWorkerStatus" in out:
            state = out.split("KernelWorkerStatus.")[-1].split('"')[0]
            print(f"  {arm:20s} already exists ({state}) - skip")
            return False
    cmd = [sys.executable, str(HERE / "kag.py"), alias, "kernels", "push",
           "-p", str(d)]
    # CONSENT. Writing to a family account (acc1 / acc3 / acc4) needs that
    # owner's explicit agreement. This script used to hardcode
    # "--i-have-permission" on the command line, which made the gate in
    # scripts/kag.py a no-op for every caller of this script. The flag is
    # now appended ONLY when the operator passed it to THIS script.
    if CONSENT:
        cmd.append("--i-have-permission")
    r = subprocess.run(cmd, capture_output=True)
    out = ((r.stdout or b"") + (r.stderr or b"")).decode(
        "utf-8", errors="replace")
    out = "".join(c if c.isascii() or c in "\n\r\t" else "?" for c in out)
    ok = "successfully pushed" in out.lower()
    print(f"  {arm:20s} {'PUSHED' if ok else 'FAILED'}  ({owner}/{arm})")
    if not ok:
        for line in out.strip().splitlines()[-6:]:
            print(f"      {line[:140]}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--include-sft", action="store_true",
                    help="also push ARM 3 (it needs ARM 1's checkpoint)")
    ap.add_argument("--i-have-permission", action="store_true",
                    help="the owner of acc1/acc3/acc4 has agreed to this write")
    a = ap.parse_args()
    global CONSENT
    CONSENT = a.i_have_permission
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    print("PUSHING THE TRAINING ARMS (GPU - this starts the experiment)")
    print()
    if not a.sft_only:
        for alias, arm in ARMS:
            push(alias, arm, a.force)
    if a.include_sft:
        push(*SFT, force=a.force)
    print()
    print("Each arm trains on a 178M-token mix-preserving sample.")
    print("The watcher fires ARM 3 when ARM 1's checkpoint dataset lands.")


if __name__ == "__main__":
    main()
