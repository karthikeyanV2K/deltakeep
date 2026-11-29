"""TEST (read-mostly): can a new usable token be minted while authenticated
with a leaked KGAT token?

The docstring on GenerateAccessTokenRequest says:

    "If not specified [refresh_token], the caller must be authenticated with
     a KGAT or legacy API key; the token is tied to that key and can't
     outlive it or exceed its scopes."

So a KGAT-authenticated caller can mint a token. The question is whether the
minted token is a usable permanent KGAT or a short-lived bearer. This script
mints one and reports its shape. It revokes NOTHING.
"""
import json
import os
import pathlib
import sys
from datetime import timedelta

ROOT = pathlib.Path(__file__).resolve().parents[1]
m = json.loads((ROOT / "_private" / "redaction_map.json").read_text(encoding="utf-8"))
LEAKED = set(m["tokens"].keys())

tokfile = pathlib.Path(sys.argv[1])
token = tokfile.read_text(encoding="utf-8", errors="replace").strip()
print(f"authenticating with the token in {tokfile.name} "
      f"({'A LEAKED TOKEN' if token in LEAKED else 'a clean token'})")

os.environ["KAGGLE_API_TOKEN"] = token

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.users.types.account_service import (
    ApiVersion, GenerateAccessTokenRequest,
)

api = KaggleApi()
api.authenticate()
client = api.build_kaggle_client()

req = GenerateAccessTokenRequest()
req.api_version = ApiVersion.API_VERSION_V1
req.expiration_duration = timedelta(days=365)

resp = client.users.account_client.generate_access_token(req)
print()
print("RESPONSE")
print(f"  user_name : {resp.user_name}")
print(f"  user_id   : {resp.user_id}")
print(f"  expires_in: {resp.expires_in} seconds "
      f"({resp.expires_in/86400:.1f} days)")
print(f"  token len : {len(resp.token)}")
print(f"  token prefix: {resp.token[:10]}")
print(f"  looks like a KGAT: {resp.token.startswith('KGAT_')}")
print()
print("FULL TOKEN (printed so it can be written to disk):")
print(resp.token)
