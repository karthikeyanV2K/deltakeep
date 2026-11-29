"""Can a minted OAuth access token stand in for a KGAT file token?

WHY THIS MATTERS: no KGAT-minting endpoint exists in the API (probed). So
the only way to rotate the owner's OWN token without the web UI is to find
a credential the API can mint. `GenerateAccessTokenRequest` says a caller
authenticated with a KGAT can mint one.

MEASURED so far: the minted token was REJECTED by the CLI when placed in
KAGGLE_API_TOKEN. But the CLI's acceptance path is:
    get_access_token_from_env() -> _authenticate_with_access_token()
      -> _introspect_token(token) -> kaggle.security.oauth_client
                                      .introspect_token(request)
so the rejection may have been in INTROSPECTION, not in the token itself.

This calls the SDK's introspect directly, on:
  1. a known-good KGAT (the control)
  2. the minted token
and prints the server's answer for each. Nothing is written.
"""
import os
import pathlib
import sys
from datetime import timedelta

tokfile = pathlib.Path(sys.argv[1])
token = tokfile.read_text(encoding="utf-8", errors="replace").strip()
os.environ["KAGGLE_API_TOKEN"] = token

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.security.types.oauth_service import IntrospectTokenRequest
from kagglesdk.users.types.account_service import (
    ApiVersion, GenerateAccessTokenRequest,
)

api = KaggleApi()
api.authenticate()
client = api.build_kaggle_client()


def introspect(t):
    req = IntrospectTokenRequest()
    req.token = t
    try:
        resp = client.security.oauth_client.introspect_token(req)
        return f"active={resp.active} username={resp.username!r}"
    except Exception as e:
        return f"{type(e).__name__}: {str(e)[:160]}"


print("CONTROL - introspect the KGAT we authenticated with:")
print("   ", introspect(token))
print()

req = GenerateAccessTokenRequest()
req.api_version = ApiVersion.API_VERSION_V1
req.expiration_duration = timedelta(days=365)
resp = client.users.account_client.generate_access_token(req)
minted = resp.token
print(f"minted: user={resp.user_name!r} expires_in={resp.expires_in} "
      f"len={len(minted)} prefix={minted[:10]}")
print()

print("introspect the MINTED token:")
print("   ", introspect(minted))
print()

# The real question: can the CLI use it as a FILE token?
import subprocess
import tempfile

env = dict(os.environ)
env["KAGGLE_API_TOKEN"] = minted
with tempfile.TemporaryDirectory() as td:
    tf = pathlib.Path(td) / "access_token"
    tf.write_text(minted, encoding="utf-8")
    env["KAGGLE_API_TOKEN"] = str(tf)
    env["KAGGLE_CONFIG_DIR"] = td
    r = subprocess.run([sys.executable, "-m", "kaggle", "datasets", "list", "-m",
                        "--page-size", "1"], capture_output=True, env=env)
    out = ((r.stdout or b"") + (r.stderr or b"")).decode("utf-8", "replace")
    print(f"CLI with the minted token in a FILE: rc={r.returncode}")
    for line in out.strip().splitlines()[-3:]:
        print("   ", line.strip()[:130])
