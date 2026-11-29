"""TEST: is the minted short-lived token usable as a file-based API token?

The generate endpoint returned a 147-char ASP.NET-style token, not a KGAT.
If it authenticates the CLI, then a long-expiry version might be a usable
replacement - which would let the leaked KGATs be revoked WITHOUT leaving the
accounts unusable.

Authenticated with acc1's token, which is CLEAN (never committed), so this
test cannot weaken anything.
"""
import os
import pathlib
import subprocess
import sys

tokfile = pathlib.Path(sys.argv[1])
token = tokfile.read_text(encoding="utf-8", errors="replace").strip()
os.environ["KAGGLE_API_TOKEN"] = token

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.users.types.account_service import ApiVersion, GenerateAccessTokenRequest
from datetime import timedelta

api = KaggleApi()
api.authenticate()
client = api.build_kaggle_client()

req = GenerateAccessTokenRequest()
req.api_version = ApiVersion.API_VERSION_V1
req.expiration_duration = timedelta(days=365)
resp = client.users.account_client.generate_access_token(req)

print(f"minted token: {resp.token[:16]}...  expires_in={resp.expires_in}")
print()

# Does it authenticate a REAL CLI call?
env = dict(os.environ)
env["KAGGLE_API_TOKEN"] = resp.token
env["KAGGLE_CONFIG_DIR"] = r"C:\Users\karth\AppData\Local\Temp\opencode\minttest"
pathlib.Path(env["KAGGLE_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

for name, cmd in [
    ("config view", [sys.executable, "-m", "kaggle", "config", "view"]),
    ("datasets list -m", [sys.executable, "-m", "kaggle", "datasets", "list", "-m"]),
]:
    r = subprocess.run(cmd, capture_output=True, env=env)
    out = ((r.stdout or b"") + (r.stderr or b"")).decode("utf-8", "replace")
    verdict = "AUTHENTICATED" if r.returncode == 0 else "REJECTED"
    tail = " | ".join(l.strip() for l in out.strip().splitlines()[-2:] if l.strip())
    print(f"  {name:22s} rc={r.returncode}  {verdict}  {tail[:110]}")
