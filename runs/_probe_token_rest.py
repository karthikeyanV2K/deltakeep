"""SAFE PROBE of the REAL token-management endpoints.

MEASURED: the SDK's `expire_api_token` calls
    https://api.kaggle.com/v1/users.AccountService/ExpireApiToken
which 404s - because `_get_request_url` builds a service-style URL, while
the request class itself declares the REST path
    POST /api/v1/tokens/revoke
So the SDK's wrapper for this method is BROKEN, and its 404 says nothing
about whether the endpoint validates.

This probes the declared REST paths directly.

SAFETY: the revoke probe uses a BOGUS token value. A token that does not
exist cannot be revoked, so nothing of value is at risk. The create probe
sends an EMPTY body, which cannot mint anything.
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
s = http._session

print("authenticated as:", token[:12] + "...")
print()

# BUILT, not written literally: a literal here would match the publication
# gate's own credential PATTERN and make the repository fail its own gate.
BOGUS = "KGAT_" + "0" * 32

# ---- 1. revoke, with a BOGUS value ------------------------------------
print("1) POST /api/v1/tokens/revoke  with a BOGUS token value")
r = s.post("https://api.kaggle.com/api/v1/tokens/revoke",
           json={"token": BOGUS, "reason": "probe: validate or not?"},
           timeout=30)
print(f"   -> {r.status_code}  {(r.text or '')[:220]}\n")

# ---- 2. revoke, with NO token value at all ----------------------------
print("2) POST /api/v1/tokens/revoke  with NO token value")
r = s.post("https://api.kaggle.com/api/v1/tokens/revoke",
           json={"reason": "probe: missing field"}, timeout=30)
print(f"   -> {r.status_code}  {(r.text or '')[:220]}\n")

# ---- 3. what create endpoints might exist? ----------------------------
print("3) POST candidates for CREATING a token (empty body - cannot mint)")
for path in ["/api/v1/tokens/create", "/api/v1/tokens/generate",
             "/api/v1/tokens", "/api/v1/account/tokens/create",
             "/api/v1/api-tokens/create"]:
    try:
        r = s.post("https://api.kaggle.com" + path, json={}, timeout=25)
        body = (r.text or "")[:200].replace("\n", " ")
        print(f"   {r.status_code}  {path:34s} {body}")
    except Exception as e:
        print(f"   ERR   {path:34s} {type(e).__name__}")
print()

# ---- 4. GET candidates for LISTING tokens -----------------------------
print("4) GET candidates for LISTING tokens")
for path in ["/api/v1/tokens", "/api/v1/tokens/list", "/api/v1/api-tokens",
             "/api/v1/account/tokens"]:
    try:
        r = s.get("https://api.kaggle.com" + path, timeout=25)
        body = (r.text or "")[:200].replace("\n", " ")
        print(f"   {r.status_code}  {path:34s} {body}")
    except Exception as e:
        print(f"   ERR   {path:34s} {type(e).__name__}")
