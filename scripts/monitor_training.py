"""Monitor the TRAINING arms: quota burn rate, ETA, and the transition log.

WHY THIS IS SEPARATE
--------------------
The corpus phase had a status page. The training phase needs a different
one, because what matters now is:
  - is each arm RUNNING (and not ERRORed)
  - how fast is the quota burning (so we can predict the finish)
  - when does ARM 1 finish, so ARM 3 (the SFT) can fire

THE QUOTA IS THE CLOCK
----------------------
Each account has 30h. Each arm consumes its account's quota at the
measured rate (1,652 effective tok/s on 2xT4 = 29.96h for 178M tokens).
So the quota reading IS the progress reading:

    elapsed = 30h - remaining
    progress = elapsed / 29.96h

That works even though Kaggle will not serve a partial log.

Run:
    py -3.13 scripts/monitor_training.py
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from push_v3_kernels import ACCOUNT_OWNER, kag  # noqa: E402

ARMS = [
    ("main", "dk-pretrain-s13", "ARM 1 base LM", 29.96),
    ("acc1", "dk-pretrain-s7331", "ARM 2 seed control", 29.96),
    ("acc4", "dk-pretrain-seat", "ARM 4 precision", 29.96),
    ("acc3", "dk-sft", "ARM 3 SFT", 22.0),
]
EXPECTED_HOURS = 29.96
TOTAL_QUOTA = 120.0


def kernel_state(alias: str, owner: str, slug: str) -> str:
    rc, out = kag(alias, ["kernels", "status", f"{owner}/{slug}"])
    if rc != 0:
        return "-"
    m = re.search(r'has status "KernelWorkerStatus\.(\w+)"', out)
    return m.group(1) if m else "?"


def quota_used(alias: str) -> float:
    """The hours of GPU quota this account has burned."""
    rc, out = kag(alias, ["quota"])
    if rc != 0:
        return 0.0
    for line in out.splitlines():
        s = " ".join(line.split())
        if s.startswith("GPU "):
            parts = s.split()
            # GPU <used> <remaining> <total> <refresh>
            try:
                return float(parts[1].rstrip("h"))
            except (ValueError, IndexError):
                return 0.0
    return 0.0


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print()
    print("=" * 76)
    print(f" TRAINING MONITOR   {time.strftime('%Y-%m-%d %H:%M')}")
    print("=" * 76)
    print()
    print(f"  {'arm':22s} {'account':10s} {'state':10s} {'burned':>8s} "
          f"{'progress':>9s} {'ETA':>8s}")
    print("  " + "-" * 72)
    total_burned = 0.0
    for alias, slug, label, hours in ARMS:
        owner = ACCOUNT_OWNER[alias]
        state = kernel_state(alias, owner, slug)
        burned = quota_used(alias)
        total_burned += burned
        if burned > 0.05:
            prog = min(1.0, burned / hours)
            eta = max(0.0, hours - burned)
            bar = "#" * int(prog * 20)
            print(f"  {label:22s} {owner[:9]:10s} {state:10s} "
                  f"{burned:>7.2f}h {prog:>8.1%} {eta:>7.1f}h  {bar}")
        else:
            print(f"  {label:22s} {owner[:9]:10s} {state:10s} "
                  f"{burned:>7.2f}h {'-':>9s} {'-':>8s}")
    print("  " + "-" * 72)
    print(f"  {'TOTAL BURNED':33s} {total_burned:>7.2f}h of {TOTAL_QUOTA:.0f}h "
          f"({total_burned/TOTAL_QUOTA:.1%})")
    print()
    print("  ARM 3 (the SFT) fires when ARM 1's checkpoint dataset lands.")
    print("  The watcher polls for it every 5 minutes and pushes it.")
    print()


if __name__ == "__main__":
    main()
