"""NEGATIVE CONTROL for the previous probe.

MEASURED: every POST candidate returned 400, including `/api/v1/tokens/create`
(which should not exist) and a path that is obviously nonsense. If a
nonsense path ALSO returns 400, then 400 does NOT mean "the endpoint
exists" - it means "POST to this host with this body was rejected". The
previous probe's 400s were therefore uninformative.

This establishes the control FIRST, then re-tests the candidates against it.
"""
import os
import pathlib
import sys

tokfile = pathlib.Path(sys.argv[1])
token = tokfile.read_text(encoding="utf-8", errors="replace").strip()
os.environ["KAGGLE_API_TOKEN"] = token

from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()
client = api.build_kaggle_client()
http = client._http_client
http._init_session()
s = http._session

def post(path, body):
    try:
        r = s.post("https://api.kaggle.com" + path, json=body, timeout=25)
        return r.status_code, (r.text or "")[:160].replace("\n", " ")
    except Exception as e:
        return "ERR", f"{type(e).__name__}: {str(e)[:100]}"

print("CONTROL: POST to paths that DO NOT EXIST")
for p in ["/api/v1/thisEndpointCannotPossiblyExist12345",
          "/api/v1/tokens/create",
          "/api/v1/tokens/revoke"]:
    code, body = post(p, {})
    print(f"   {code}  {p}")
    if body:
        print(f"        body: {body}")

print()
print("The control tells us what a 400 means. Only then are the real")
print("candidates meaningful.")
print()
print("RE-TEST with a BODY (the revoke endpoint needs a token field):")
for p in ["/api/v1/tokens/revoke",
          "/api/v1/tokens/create",
          "/api/v1/tokens/generate"]:
    code, body = post(p, {"token": "KGAT_" + "0" * 32,
                          "reason": "probe"})
    print(f"   {code}  {p}")
    if body:
        print(f"        body: {body}")

print()
print("Also test the /api/v1/ prefix vs no prefix (the SDK used the latter):")
for base in ["https://api.kaggle.com/api/v1/tokens/revoke",
             "https://api.kaggle.com/v1/tokens/revoke"]:
    try:
        r = s.post(base, json={"token": "KGAT_" + "0"*32}, timeout=25)
        print(f"   {r.status_code}  {base}")
        if r.text:
            print(f"        body: {r.text[:200]}")
    except Exception as e:
        print(f"   ERR   {base}  {type(e).__name__}")
