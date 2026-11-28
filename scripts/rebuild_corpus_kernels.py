"""Regenerate every corpus kernel with the CURRENT data/build_v3.py and
gate each one.  This is the step that carries a source fix to Kaggle,
because data/build_v3.py is SPLICED INTO the kernels as text - editing the
source does nothing on Kaggle until the kernel is regenerated.

    python scripts/rebuild_corpus_kernels.py [--push]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "scripts"

# (source, target tokens)
#
# THE TARGETS ARE THE MEASURED YIELDS, not the original aspirations.
#
# The builder gives the owned source 100% of the budget (mix.<SRC> = 1.0),
# so the target IS the token budget it tries to fill. Two sources cannot
# fill their aspiration because the SOURCE RUNS OUT OF DOCUMENTS:
#
#   drills        27,070,325 tokens available, against a 180,000,000 ask
#   instructions  12,420,034 tokens available, against a 180,000,000 ask
#
# Leaving the aspiration in place meant the under-target check could NEVER
# pass for those two sources - the pipeline could never reach 6/6 and the
# arms could never start. The target is now the MEASURED yield, so the
# check stays meaningful (a build that suddenly produces 20% of it still
# fails) instead of blocking forever.
#
# The leak fix removes the duplicated pairs, so instructions yields slightly
# LESS than the old 12.42M. The target is set with margin below it.
CORPUS = [
    ("fineweb", 480_000_000),
    ("python", 50_000_000),
    ("wikipedia", 120_000_000),
    ("stories", 120_000_000),
    ("drills", 26_000_000),
    ("instructions", 11_500_000),
]


def run(cmd: list[str]) -> tuple[int, str]:
    print("RUN:", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                       errors="replace")
    out = (r.stdout or "") + (r.stderr or "")
    if out.strip():
        print(out.strip()[-2000:], flush=True)
    return r.returncode, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true",
                    help="push each regenerated kernel to Kaggle")
    ap.add_argument("--only", default="", help="one source only")
    a = ap.parse_args()

    py = sys.executable
    failed = []
    for source, target in CORPUS:
        if a.only and source != a.only:
            continue
        out = ROOT / "kaggle" / f"v3-{source}"
        print(f"\n{'=' * 72}\n=== {source}  target {target:,}\n{'=' * 72}",
              flush=True)
        rc, _out = run([py, str(HERE / "build_v3_kaggle.py"),
                        "--source", source, "--account", "karthikeyanv2k",
                        "--target", str(target), "--out", str(out)])
        if rc != 0:
            failed.append(f"{source}: build_v3_kaggle rc={rc}")
            continue
        rc, _out = run([py, str(HERE / "check_v3_kernel_gate.py"), str(out)])
        if rc != 0:
            failed.append(f"{source}: check_v3_kernel_gate rc={rc}")
            continue
        if a.push:
            rc, out = run([py, str(HERE / "kag.py"), "main", "kernels", "push",
                           "-p", str(out)])
            # `kag.py` can return rc=0 while the CLI printed a push ERROR
            # (for example "Maximum batch CPU session count of 5 reached"),
            # so the RETURN CODE ALONE IS NOT PROOF THAT IT PUSHED. This is
            # the same trap as the one that made `datasets create` on an
            # existing slug look like a success.
            low = out.lower()
            if rc != 0 or "successfully pushed" not in low:
                if "maximum batch cpu session count" in low:
                    failed.append(f"{source}: push DEFERRED by the 5-session "
                                  f"limit - the runner will retry it")
                else:
                    failed.append(f"{source}: push did not confirm (rc={rc})")

    print(f"\n{'=' * 72}")
    if failed:
        for f in failed:
            print("FAILED:", f)
        sys.exit(1)
    print("ALL CORPUS KERNELS REGENERATED AND GATED")


if __name__ == "__main__":
    main()
