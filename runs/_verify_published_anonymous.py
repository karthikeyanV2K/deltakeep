"""Verify the PUBLISHED repository by cloning it with NO CREDENTIALS.

This is the check that closes the loop. Everything else in this session
verified the LOCAL repository; only this one verifies what the WORLD can
actually fetch.

Why a clone and not the REST API
--------------------------------
The REST API tells you what GitHub's index says. The clone tells you what
GitHub will SERVE. A repository can have a clean API surface and still
serve an old blob by SHA, because a force-push replaces the ref but leaves
the objects in the store. Only a clone exercises the object store.

Why the credentials are removed
-------------------------------
`gh` is configured as git's credential helper, so a plain `git clone` sends
`Authorization: Basic` and can succeed even against a PRIVATE repository.
That check would have reported "clean" regardless of what was published -
the same trap as the earlier "anonymous" verification. So:

  * the credential helper is explicitly emptied,
  * GIT_TERMINAL_PROMPT is disabled,
  * GIT_ASKPASS points at a script that always fails.

If the clone succeeds under those conditions, it was anonymous.

What is then checked
--------------------
  1. every blob in the CLONE's history, for credential PATTERNS and for the
     known third-party literals;
  2. that `parked/` and `_private/` are absent from every commit;
  3. that the pre-redaction commit cannot be fetched by SHA.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO = "https://github.com/karthikeyanV2K/deltakeep.git"
OLD_COMMIT = "f80fe7068d6ba2f50f0df1d1d5981bf059cb457d"

TOKEN_PATTERNS = {
    "kaggle token": re.compile(r"KGAT_[A-Za-z0-9]{30,}"),
    "github token": re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    "github pat": re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    "aws access key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "slack token": re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
    "openai key": re.compile(r"sk-[A-Za-z0-9]{32,}"),
    "google api key": re.compile(r"AIza[0-9A-Za-z_-]{35}"),
}
FAMILY_LITERALS = []
MAP = ROOT / "_private" / "redaction_map.json"
if MAP.exists():
    FAMILY_LITERALS = sorted(json.loads(MAP.read_text(encoding="utf-8"))
                              .get("map", {}).keys())

# An askpass that ALWAYS fails: if git needs a credential, the clone dies.
askpass = pathlib.Path(tempfile.gettempdir()) / "opencode_no_credential_askpass.py"
askpass.write_text(
    "import sys\n"
    "sys.stderr.write('ASKPASS DISABLED: this clone must be anonymous\\n')\n"
    "sys.exit(1)\n",
    encoding="utf-8")

env = dict(os.environ)
env["GIT_TERMINAL_PROMPT"] = "0"
env["GIT_ASKPASS"] = str(askpass)
env["GCM_INTERACTIVE"] = "never"

GIT = ["git", "-c", "credential.helper=", "-c", "credential.useHttpPath=true",
       "-c", "core.askPass=" + str(askpass)]

failures = []


def run(cmd, cwd=None, timeout=600):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, env=env,
                          timeout=timeout)


print("=" * 70)
print("ANONYMOUS CLONE VERIFICATION")
print("=" * 70)
print(f"repo: {REPO}\n")

with tempfile.TemporaryDirectory(prefix="dk_anonymous_") as td:
    dest = pathlib.Path(td) / "clone"

    print("1) cloning with the credential helper EMPTIED and askpass disabled")
    r = run(GIT + ["clone", "--quiet", REPO, str(dest)])
    if r.returncode != 0:
        print(f"   FAIL  clone failed (rc={r.returncode})")
        print("   " + (r.stderr.decode("utf-8", "replace").strip()[:400]))
        failures.append("the anonymous clone failed")
        dest = None
    else:
        n = subprocess.run(["git", "rev-list", "--count", "HEAD"], cwd=dest,
                           capture_output=True).stdout.decode().strip()
        print(f"   OK    the clone SUCCEEDED with no credential -> it is public")
        print(f"         {n} commits reachable")

    if dest is not None:
        print("\n2) scanning every blob in the CLONE's history")
        revs = run(["git", "rev-list", "--all", "--objects"], cwd=dest)
        names = {}
        for line in revs.stdout.decode("utf-8", "replace").splitlines():
            parts = line.split(" ", 1)
            if len(parts) == 2:
                names[parts[0]] = parts[1]
        print(f"   {len(names)} objects to scan")

        hits = []
        for sha, name in names.items():
            blob = run(["git", "cat-file", "-p", sha], cwd=dest)
            if blob.returncode != 0:
                continue
            data = blob.stdout
            if b"\0" in data[:4096]:
                continue
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                continue
            found = []
            for lit in FAMILY_LITERALS:
                if lit in text:
                    found.append(f"identity:{lit[:10]}...")
            for pname, pat in TOKEN_PATTERNS.items():
                if pat.search(text):
                    found.append(f"pattern:{pname}")
            if found:
                hits.append((name or sha[:10], found))

        if hits:
            print(f"   FAIL  {len(hits)} blob(s) contain a finding:")
            for name, f in hits[:20]:
                print(f"         {name} -> {', '.join(f[:3])}")
            failures.append(f"{len(hits)} blob(s) in the published history "
                            f"contain a finding")
        else:
            print("   OK    no credential and no third-party identity in ANY "
                  "blob")

        print("\n3) are parked/ and _private/ absent from every commit?")
        for bad in ("parked", "_private"):
            r2 = run(["git", "log", "--all", "--oneline", "--", bad], cwd=dest)
            lines = [l for l in r2.stdout.decode("utf-8", "replace").splitlines()
                     if l.strip()]
            if lines:
                print(f"   FAIL  {bad}/ appears in {len(lines)} commit(s)")
                failures.append(f"{bad}/ is in the published history")
            else:
                print(f"   OK    {bad}/ appears in NO commit")

        print("\n4) can the pre-redaction commit be fetched by SHA?")
        r3 = run(["git", "fetch", "--quiet", "origin", OLD_COMMIT], cwd=dest)
        if r3.returncode == 0:
            have = run(["git", "cat-file", "-t", OLD_COMMIT], cwd=dest)
            if have.stdout.decode().strip() == "commit":
                print("   FAIL  the old commit WAS fetched -> its blobs are "
                      "reachable")
                failures.append("the pre-redaction commit is fetchable")
            else:
                print("   OK    the old commit could not be fetched")
        else:
            print("   OK    the old commit could not be fetched "
                  "(the server does not serve it)")

print()
print("=" * 70)
if failures:
    print("ANONYMOUS VERIFICATION FAILED")
    for f in failures:
        print(f"  - {f}")
    sys.exit(1)
print("ANONYMOUS VERIFICATION PASSED")
print("The published repository is clean for anonymous readers.")
print("=" * 70)
