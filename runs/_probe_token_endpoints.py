"""PROBE (read-only GETs): which token-management endpoints does the Kaggle
API expose?

The SDK only documents `/api/v1/tokens/revoke` (revoke BY VALUE) and
`/api/v1/access-tokens/generate` (a short-lived bearer that is NOT usable as
a file-based API token - measured). But the web UI's Settings page must have
a way to LIST and CREATE long-lived API tokens, so the endpoint exists
somewhere in the API surface even if the SDK does not wrap it.

Only GETs are attempted. Nothing is created and nothing is revoked.
"""
import json
import os
import pathlib
import sys

tokfile = pathlib.Path(sys.argv[1])
token = tokfile.read_text(encoding="utf-8", errors="replace").strip()
os.environ["KAGGLE_API_TOKEN"] = token

from kaggle.api.kaggle_api_extended import KaggleApi
import requests

api = KaggleApi()
api.authenticate()
client = api.build_kaggle_client()
http = client._http_client
http._init_session()

base = "https://www.kaggle.com"
paths = [
    "/api/v1/tokens/list",
    "/api/v1/tokens",
    "/api/v1/account/tokens",
    "/api/v1/api-tokens",
    "/api/v1/users/me/tokens",
    "/api/i/tokens",
    "/api/i/account/tokens",
    "/api/v1/access-tokens",
    "/api/v1/settings/tokens",
]

print(f"probing {len(paths)} candidate endpoint(s) with GET\n")
for p in paths:
    try:
        r = http._session.get(base + p, timeout=25)
        body = (r.text or "")[:200].replace("\n", " ")
        note = ""
        if r.status_code == 200:
            try:
                j = r.json()
                keys = list(j.keys()) if isinstance(j, dict) else f"list[{len(j)}]"
                note = f"  keys={keys}"
            except Exception:
                note = f"  body={body[:120]}"
        print(f"  {r.status_code}  {p}{note}")
    except Exception as e:
        print(f"  ERR   {p}  {type(e).__name__}: {str(e)[:80]}")
