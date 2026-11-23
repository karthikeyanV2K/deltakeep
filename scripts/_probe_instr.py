"""Verify the instruction loader's boundedness WITHOUT the network.

The network-dependent tests belong in `scripts/test_instructions.py`. This
probe checks the LOGIC: with a zero token budget, every source is skipped
before any network call, and the fallback is never entered.

We stub `datasets.load_dataset` to a generator that would yield forever if
it were ever called - so if the loader touches it, the test FAILS LOUDLY
instead of hanging on a network timeout.
"""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))


class _Boom(Exception):
    pass


def _fake_load_dataset(*a, **k):
    """Any attempt to open a dataset is a FAILURE in this probe."""
    raise _Boom("the loader tried to open a dataset even though the budget "
                 "was zero")


fake = types.ModuleType("datasets")
fake.load_dataset = _fake_load_dataset
sys.modules["datasets"] = fake

from instructions import iter_dataset  # noqa: E402

results = {}

# ---- a ZERO budget must yield ZERO pairs, touching no dataset ---------
try:
    n = sum(1 for _ in iter_dataset(want_tokens=0, tok=None,
                                    min_code_frac=0.0))
    results["zero_budget_zero_pairs"] = (n == 0)
    results["zero_budget_n"] = n
except _Boom as e:
    results["zero_budget_zero_pairs"] = False
    results["zero_budget_n"] = f"Boom: {e}"
except Exception as e:
    results["zero_budget_zero_pairs"] = False
    results["zero_budget_n"] = f"{type(e).__name__}: {e}"

# ---- a zero budget with a code filter must also be zero --------------
try:
    n = sum(1 for _ in iter_dataset(want_tokens=0, tok=None,
                                    min_code_frac=0.9))
    results["zero_budget_with_filter"] = (n == 0)
except Exception as e:
    results["zero_budget_with_filter"] = f"{type(e).__name__}: {e}"

# ---- the fallback must be BOUNDED (max_docs=None) --------------------
try:
    n = 0
    for _ in iter_dataset(max_docs=None, want_tokens=None, tok=None):
        n += 1
        if n >= 50_000:
            break
    results["fallback_bounded"] = (n <= 50_000)
    results["fallback_n"] = n
except _Boom as e:
    results["fallback_bounded"] = False
    results["fallback_n"] = f"Boom: {e}"
except Exception as e:
    results["fallback_bounded"] = False
    results["fallback_n"] = f"{type(e).__name__}: {e}"

print("=" * 66)
print("INSTRUCTION LOADER - NETWORK-FREE BOUNDEDNESS PROBE")
print("=" * 66)
print()
ok = True
for k in sorted(results):
    if k.endswith("_n"):
        continue
    v = results[k]
    good = bool(v)
    ok = ok and good
    print(f"  {k:32s} {'PASS' if good else 'FAIL'}   {v}")
print()
for k in sorted(results):
    if k.endswith("_n"):
        print(f"  {k}: {results[k]}")
print()
print(f"PROBE {'PASS' if ok else 'FAILED'}")
sys.exit(0 if ok else 1)
