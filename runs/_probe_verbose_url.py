"""Capture the REAL URL and auth of a known-good SDK call (VERBOSE).

MEASURED so far: POST to api.kaggle.com/api/v1/* returns a bare 400 for
EVERYTHING, including a nonsense path, and even a known-good GET under that
prefix 404s. So my probes have been hitting the wrong host/prefix.

The SDK's request classes DECLARE REST paths like `/api/v1/datasets/view/...`
but `_get_request_url` builds a service-style URL. One of the two is what
actually works. Verbose mode prints the real request, so this settles it.
"""
import os
import pathlib
import sys

tokfile = pathlib.Path(sys.argv[1])
token = tokfile.read_text(encoding="utf-8", errors="replace").strip()
os.environ["KAGGLE_API_TOKEN"] = token

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.datasets.types.dataset_api_service import (
    ApiGetDatasetMetadataRequest,
)

api = KaggleApi()
api.authenticate()
client = api.build_kaggle_client()

http = client._http_client
print("http endpoint attr :", getattr(http, "_endpoint", "?"))
print("env                :", getattr(http, "_env", "?"))
print()

# Turn on the SDK's own request printer, then make a call that is known
# to work (reading a public dataset's metadata).
http._verbose = True
req = ApiGetDatasetMetadataRequest()
req.owner_slug = "karthikeyanv2k"
req.dataset_slug = "p3-common"
client.datasets.dataset_api_client.get_dataset_metadata(req)
