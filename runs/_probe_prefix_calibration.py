"""CALIBRATE the api.kaggle.com/api/v1/ prefix.

The missing control: a 400 was observed for BOTH `/api/v1/tokens/revoke` AND
a nonsense path. So either (a) the prefix is a catch-all that 400s
everything, or (b) the endpoint exists and the REQUEST was malformed.

These two are distinguished by a KNOWN-GOOD endpoint on the SAME prefix.
If a known-good GET returns 200 and nonsense returns 400, then the prefix
routes properly and a 400 is a statement about the REQUEST, not the route.

Read-only GETs plus one POST to a nonsense path.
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
B = "https://api.kaggle.com"

print("KNOWN-GOOD endpoints on the SAME host/prefix (these must work):")
good = [
    ("GET", "/api/v1/datasets/list?owner=karthikeyanv2k"),
    ("GET", "/api/v1/datasets/view/karthikeyanv2k/p3-common"),
    ("GET", "/api/v1/kernels/list?owner=karthikeyanv2k"),
]
for meth, p in good:
    try:
        r = s.get(B + p, timeout=25)
        print(f"   {r.status_code}  {meth} {p[:60]}")
    except Exception as e:
        print(f"   ERR  {meth} {p[:60]}  {type(e).__name__}")

print()
print("The nonsense control on the SAME prefix:")
for meth, p in [("GET", "/api/v1/nonsensePathThatCannotExist98765"),
                ("POST", "/api/v1/nonsensePathThatCannotExist98765")]:
    try:
        if meth == "GET":
            r = s.get(B + p, timeout=25)
        else:
            r = s.post(B + p, json={}, timeout=25)
        print(f"   {r.status_code}  {meth} {p[:60]}   body={(r.text or '')[:120]}")
    except Exception as e:
        print(f"   ERR  {meth} {p[:60]}  {type(e).__name__}")

print()
print("NOW the revoke endpoint, with a BOGUS token:")
for body in [{}, {"token": "KGAT_" + "0"*32},
             {"tokenId": 0}, {"token": "KGAT_" + "0"*32, "reason": "probe"}]:
    try:
        r = s.post(B + "/api/v1/tokens/revoke", json=body, timeout=25)
        print(f"   {r.status_code}  body_keys={list(body.keys())}  "
              f"resp={(r.text or '')[:160]}")
    except Exception as e:
        print(f"   ERR  body_keys={list(body.keys())}  {type(e).__name__}")
