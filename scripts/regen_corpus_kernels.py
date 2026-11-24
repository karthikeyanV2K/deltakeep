"""Regenerate all 6 corpus kernels from the current generator."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_v3_kaggle import build_kernel_py  # noqa: E402

OWNERS = {
    "fineweb": "karthikeyanv2k",
    "python": "family-acc1",
    "wikipedia": "family-acc3",
    "stories": "family-acc4",
    "drills": "karthikeyanv2k",
    "instructions": "karthikeyanv2k",
}
TARGETS = {
    "fineweb": 480_000_000,
    "python": 200_000_000,
    "wikipedia": 120_000_000,
    "stories": 120_000_000,
    "drills": 180_000_000,
    "instructions": 180_000_000,
}

root = Path(__file__).resolve().parent.parent
for s, t in TARGETS.items():
    code = build_kernel_py(s, t, OWNERS[s])
    d = root / "kaggle" / f"v3-{s}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "kernel.py").write_text(code, encoding="utf-8")
    print(f"  {s:16s} {len(code):,} bytes")
print("regenerated 6 kernels")
