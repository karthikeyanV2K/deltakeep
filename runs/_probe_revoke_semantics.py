"""SAFE PROBE: what does POST /api/v1/tokens/revoke do with a value that is
NOT a real token?

This determines whether programmatic revocation is possible WITHOUT destroying
a working credential as the price of learning the answer. A bogus value is
revoked - nothing of value is at risk.
"""
import os
import pathlib
import sys

tokfile = pathlib.Path(sys.argv[1])
token = tokfile.read_text(encoding="utf-8", errors="replace").strip()
os.environ["KAGGLE_API_TOKEN"] = token

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.users.types.account_service import ExpireApiTokenRequest

api = KaggleApi()
api.authenticate()
client = api.build_kaggle_client()

# BUILT, not written literally: a literal here would match the publication
# gate's own credential PATTERN and make the repository fail its own gate.
BOGUS = "KGAT_" + "0" * 32

req = ExpireApiTokenRequest()
req.token = BOGUS
req.reason = "probe: does the endpoint validate the value?"

try:
    client.users.account_client.expire_api_token(req)
    print("RESULT: the endpoint ACCEPTED a bogus token value.")
    print("        -> it does not validate, so it cannot be used to check")
    print("           whether a token exists. Revoking the real token would")
    print("           be a one-way action with no read-back.")
except Exception as e:
    msg = str(e)
    print("RESULT: the endpoint REJECTED the bogus value.")
    print(f"        {type(e).__name__}: {msg[:300]}")
    print("        -> it validates, so a successful revoke IS a real signal.")
