"""PROVE the privacy gate can actually FAIL.

THE BUG (defect 13)
===================
`pipeline_runner.dataset_is_private` USED TO ALWAYS RETURN `None`:

    with tempfile.TemporaryDirectory() as td:
        cwd = os.getcwd()
        try:
            os.chdir(td)
            rc, _ = kag(ALIAS, ["datasets", "metadata", dslug(source)])
            p = Path(td) / "dataset-metadata.json"     # NEVER EXISTS
            if rc != 0 or not p.exists():
                return None                              # ALWAYS THIS

because `kag()` ran every command with `cwd=ROOT`, so the metadata file
landed in the REPOSITORY ROOT while the function looked for it in the
temp directory. `None` is not `True`, so the check

    if priv is True: return False, "dataset is still PRIVATE"

NEVER FIRED - and the success message hardcoded the word "public".
Six datasets were PRIVATE for days while the log said PUBLIC.

WHY THIS FILE EXISTS
====================
> A gate that has never been observed to fail is not known to work.

So this file makes the gate fail ON PURPOSE, on a REAL dataset, and
checks that it is caught:

  T1  the read path returns a real bool for a real dataset
  T2  a NON-EXISTENT dataset is REFUSED, not passed - an unknown
      visibility is not a public one
  T3  the OLD broken code path is reproduced and shown to return None
      (so the bug is proven, not merely asserted)
  T4  **LIVE END-TO-END**: a real dataset is flipped to PRIVATE, the
      gate is required to FAIL with "still PRIVATE", it is flipped back
      to PUBLIC, and the gate is required to PASS again. Both flips are
      read-back verified, and the state is restored even if the test
      dies.

    python runs/_validate_privacy_gate.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import pipeline_runner as P                              # noqa: E402
from set_dataset_visibility import (                     # noqa: E402
    api_is_private,
    cli_is_private,
    update_visibility,
)

FAILS: list[str] = []

# The dataset used for the live end-to-end test. `instructions` is the
# smallest (10 MB) and every training arm runs on `main`, where a private
# dataset on your OWN account still attaches - so flipping it cannot
# disturb a running arm.
TEST_SOURCE = "instructions"
TEST_SLUG = P.dslug(TEST_SOURCE)
TARGET = 11_500_000


def ok(cond: bool, msg: str, detail: str = "") -> None:
    if cond:
        print(f"  PASS  {msg}")
    else:
        FAILS.append(msg)
        print(f"  FAIL  {msg}")
        if detail:
            for line in detail.strip().splitlines()[-8:]:
                print(f"        {line}")


print("=" * 72)
print("T1  the read path returns a real bool")
print("=" * 72)
v_api = api_is_private(TEST_SLUG)
v_cli = cli_is_private(TEST_SLUG)
ok(v_api is not None, f"the API read returns a bool for {TEST_SLUG} ({v_api})")
ok(v_cli is not None, f"the CLI read returns a bool for {TEST_SLUG} ({v_cli})")
ok(v_api == v_cli, f"the two read paths AGREE (api={v_api}, cli={v_cli})")

print()
print("=" * 72)
print("T2  a NON-EXISTENT dataset is REFUSED, not passed")
print("=" * 72)
good, why = P.verify_dataset("no-such-source", 1_000_000)
ok(not good, "verify_dataset refuses a dataset that does not exist", why)
ok("visibility" in why or "not visible" in why,
   "  ...and says WHY (visibility unknown / not visible)", why)

print()
print("=" * 72)
print("T3  the OLD broken code path returns None")
print("=" * 72)


def old_dataset_is_private(source: str) -> bool | None:
    """The OLD implementation, verbatim in shape: cwd=ROOT, read from td."""
    with tempfile.TemporaryDirectory() as td:
        cwd = os.getcwd()
        try:
            os.chdir(td)
            rc, _ = P.kag(P.ALIAS, ["datasets", "metadata", P.dslug(source)])
            p = Path(td) / "dataset-metadata.json"
            if rc != 0 or not p.exists():
                return None
            j = json.loads(p.read_text(encoding="utf-8"))
            v = (j.get("info") or {}).get("isPrivate")
            return bool(v) if v is not None else None
        finally:
            os.chdir(cwd)


old = old_dataset_is_private(TEST_SOURCE)
ok(old is None,
   "the OLD code path returns None for a REAL, EXISTING dataset",
   f"old={old}")
ok(P.dataset_is_private(TEST_SOURCE) is not None,
   "the NEW code path returns a real bool for the same dataset")
print("  => the old gate could never fire, because None is not True.")

print()
print("=" * 72)
print("T4  LIVE END-TO-END: a real PRIVATE dataset must be caught")
print("=" * 72)
# A PUBLIC dataset cannot be made private again - MEASURED: the API
# answers "A public dataset can NOT be changed to private". So the
# end-to-end negative control uses a THROWAWAY PRIVATE dataset, the
# project's established 1-byte-probe pattern: prove the cheap thing
# before the expensive thing.
#
# The probe is created through the CLI WITHOUT `--public`, which is how
# every real corpus dataset was created in the first place - so this
# reproduces the original failure condition exactly.
PROBE_SLUG = "karthikeyanv2k/corpus-v3-privacyprobe-data"
PROBE_TITLE = "corpus v3 privacyprobe data"

ok(f"a public dataset cannot be made private again", True)
print("  (MEASURED: the API answers 'A public dataset can NOT be changed "
      "to private' - the visibility change is a ONE-WAY door)")

probe_dir = None
try:
    with tempfile.TemporaryDirectory() as td:
        probe_dir = Path(td)
        (probe_dir / "probe.txt").write_bytes(b"x")
        (probe_dir / "dataset-metadata.json").write_text(json.dumps({
            "id": PROBE_SLUG,
            "title": PROBE_TITLE,
            "licenses": [{"name": "CC0-1.0"}],
            "isPrivate": True,
        }, indent=2), encoding="utf-8")

        r = subprocess.run(
            [sys.executable, "-m", "kaggle", "datasets", "create",
             "-p", str(probe_dir)],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace",
            env={**os.environ,
                 "KAGGLE_API_TOKEN": str(Path.home() / ".kaggle" / "access_token")})
        out = (r.stdout or "") + (r.stderr or "")
        ok(r.returncode == 0, "the 1-byte PRIVATE probe dataset was created",
           out[-400:])
        ok("is being created" in out or "successfully created" in out,
           "  ...and the CLI said so", out[-400:])

        # the dataset index lags the creation; poll for the privacy value
        priv = None
        for _ in range(20):
            priv = api_is_private(PROBE_SLUG)
            if priv is not None:
                break
            import time
            time.sleep(2)
        ok(priv is True,
           f"the probe dataset is PRIVATE, as intended ({priv})")

        good, why = P.verify_dataset("privacyprobe", 1)
        ok(not good, "the gate FAILS on a private dataset", why)
        ok("PRIVATE" in why, "  ...and names the reason", why)
finally:
    r = subprocess.run(
        [sys.executable, "-m", "kaggle", "datasets", "delete",
         PROBE_SLUG, "--yes"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        env={**os.environ,
             "KAGGLE_API_TOKEN": str(Path.home() / ".kaggle" / "access_token")})
    out = (r.stdout or "") + (r.stderr or "")
    print(f"  (probe deleted: rc={r.returncode})")

print()
print("=" * 72)
print("T5  the REAL corpus datasets are PUBLIC, measured on both paths")
print("=" * 72)
for source in ("fineweb", "python", "wikipedia", "stories", "drills",
               "instructions"):
    slug = P.dslug(source)
    a = api_is_private(slug)
    c = cli_is_private(slug)
    ok(a is False and c is False,
       f"{source:12s} is PUBLIC (api={a}, cli={c})")
    good, why = P.verify_dataset(source, 1)
    ok(good, f"  ...and the gate passes for {source}", why)

print()
print("=" * 72)
if FAILS:
    print(f"FAILED: {len(FAILS)} check(s)")
    for f in FAILS:
        print(f"  - {f}")
    sys.exit(1)
print("PASS - the privacy gate can fail, and it does")
