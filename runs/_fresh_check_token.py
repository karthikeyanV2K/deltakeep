"""FRESH-PROCESS read-back of whether a revoked token still works.

MEASURED: POST /api/v1/tokens/revoke with a REAL token value returned
200 {} - but the SAME python process could still authenticate with it.

Two explanations, and they must be separated:
  (a) the revocation is real but EVENTUALLY CONSISTENT (the server has not
      invalidated the credential yet);
  (b) the endpoint returned 200 but did NOT actually revoke anything.

A reused requests.Session is not a trustworthy oracle here - it may hold a
cached connection/credential state. So this script starts a BRAND NEW
process, uses a BRAND NEW session, and lets the CLI itself do the call.
It prints only PASS/FAIL, never a token.
"""
import os
import pathlib
import subprocess
import sys

tokfile = pathlib.Path(sys.argv[1])
token = tokfile.read_text(encoding="utf-8", errors="replace").strip()

env = dict(os.environ)
env["KAGGLE_API_TOKEN"] = token
env["KAGGLE_CONFIG_DIR"] = r"C:\Users\karth\AppData\Local\Temp\opencode\freshcheck"
pathlib.Path(env["KAGGLE_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

# A call that requires authentication AND is cheap and read-only.
cmd = [sys.executable, "-m", "kaggle", "datasets", "list", "-m",
       "--page-size", "1"]
r = subprocess.run(cmd, capture_output=True, env=env)
out = ((r.stdout or b"") + (r.stderr or b"")).decode("utf-8", "replace")

print(f"token file : {tokfile.name}")
print(f"CLI rc     : {r.returncode}")
if r.returncode == 0:
    print("VERDICT    : the token STILL AUTHENTICATES (a fresh process, a")
    print("              fresh session, the CLI's own code path).")
    print("              -> the revoke did NOT take effect.")
else:
    print("VERDICT    : the token NO LONGER AUTHENTICATES -> revoked.")
print()
print("last output lines:")
for line in out.strip().splitlines()[-4:]:
    print("   ", line.strip()[:150])
