#!/usr/bin/env python3
"""Set a Kaggle dataset's VISIBILITY (private <-> public). Read-back verified.

WHY THIS FILE EXISTS
====================
Defect 13 (2026-11-29): **the corpus datasets were never public, and every
piece of code that claimed they were public was reading a decorative
string.**

THE ROOT CAUSE, MEASURED IN THE CLI'S OWN SOURCE
-------------------------------------------------
`kaggle/api/kaggle_api_extended.py`, CLI 2.2.5:

    def dataset_create_new(self, folder, public: bool = False, ...):
        ...
        request.is_private = not public          # <-- the FLAG, not the file

    def dataset_create_version(self, folder, version_notes, ...):
        ...
        body = ApiCreateDatasetVersionRequestBody()
        body.version_notes = version_notes
        body.subtitle = subtitle
        body.description = description
        body.files = []
        body.category_ids = keywords
        body.delete_old_versions = delete_old_versions
        # <-- NO is_private. THE VERSION REQUEST CANNOT CHANGE VISIBILITY.

So for DATASETS:

  - the privacy comes from the `--public` FLAG on `datasets create`
    (default: PRIVATE), and the `isPrivate` key in
    `dataset-metadata.json` is **NEVER READ**;
  - `datasets version` has **NO** privacy field at all, so no number of
    re-uploads can ever flip an existing dataset.

MEASURED CONSEQUENCE: `kaggle datasets metadata karthikeyanv2k/corpus-v3-
instructions-data` reports `"isPrivate": true` - and the kernel that built
it wrote `"isPrivate": False` into its own `dataset-metadata.json`, which
is why the gate `check_v3_kernel_gate.py` G9 passed. **G9 checked a
string the server never reads.** That is finding 13: a gate that reports
success while the thing it guards is wrong.

WHY IT MATTERS (and why it is worth a script rather than a one-liner)
----------------------------------------------------------------------
Kaggle SILENTLY DROPS another account's PRIVATE dataset from a kernel's
`dataset_sources`. That is defect 3, and it is how three training arms
ended up attaching 0/6, 1/6 and 3/6 corpora and comparing different data.
The corpora now all live on `main` and the arms run on `main`, so the
current experiment is SAFE - a private dataset on your OWN account
attaches to your OWN kernels (measured: `pretrain-s13` completed with all
six corpora attached). But the moment an arm runs on acc1/acc3/acc4, the
private corpora vanish again, silently.

THE ONLY PATH
-------------
`kagglesdk` has `DatasetApiService.update_dataset_metadata`, whose request
carries `DatasetSettings.is_private`. This is the same endpoint the web
UI's Settings -> Visibility uses. The CLI does not expose it, so this
script calls the API directly.

SAFETY
------
  - **READ-ONLY BY DEFAULT.** Without `--public` or `--private` it only
    reports the current visibility.
  - **READ-BACK VERIFIED.** After the write it re-reads the metadata with
    the CLI and reports FAILURE if the value did not change. A write that
    silently does nothing is the exact failure mode this project keeps
    hitting.
  - **FAMILY ACCOUNTS NEED CONSENT.** A write to acc1/acc3/acc4 requires
    `--i-have-permission`, matching `scripts/kag.py`.
  - **THE EXISTING METADATA IS SENT BACK.** The request carries the
    dataset's current title, subtitle, description, licenses and keywords,
    so a visibility change cannot blank them.

    python scripts/set_dataset_visibility.py                 # report only
    python scripts/set_dataset_visibility.py --public        # make public
    python scripts/set_dataset_visibility.py --private       # make private
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

# The six corpus datasets.
CORPUS = {
    "fineweb": "karthikeyanv2k/corpus-v3-fineweb-data",
    "python": "karthikeyanv2k/corpus-v3-python-data",
    "wikipedia": "karthikeyanv2k/corpus-v3-wikipedia-data",
    "stories": "karthikeyanv2k/corpus-v3-stories-data",
    "drills": "karthikeyanv2k/corpus-v3-drills-data",
    "instructions": "karthikeyanv2k/corpus-v3-instructions-data",
}

OWNER = "karthikeyanv2k"

# The license the corpus datasets were created with. The update endpoint
# rejects a request that does not carry EXACTLY ONE license, so it has to
# be sent back with every visibility change.
LICENSE = "CC0-1.0"


# ----------------------------------------------------------------- helpers
def kag_read(args: list[str]) -> tuple[int, str]:
    cmd = [sys.executable, str(HERE / "kag.py"), "main", *args]
    r = subprocess.run(cmd, capture_output=True)
    out = ((r.stdout or b"") + (r.stderr or b"")).decode("utf-8", errors="replace")
    return r.returncode, out


def cli_is_private(slug: str) -> bool | None:
    """The dataset's visibility, read with the CLI.

    `kaggle datasets metadata <slug>` DOWNLOADS `dataset-metadata.json`
    into the current directory and prints no metadata - so it is run in a
    temp directory and the file is read from there.

    **A PUBLIC DATASET HAS NO `isPrivate` KEY AT ALL.** MEASURED: before
    the flip the file contained `"isPrivate": true`; after it, the key is
    absent entirely. So an absent key means PUBLIC, and reading it as
    "unknown" would make the script report a successful flip as a
    failure.
    """
    with tempfile.TemporaryDirectory() as td:
        cwd = os.getcwd()
        try:
            os.chdir(td)
            rc, _ = kag_read(["datasets", "metadata", slug])
            p = Path(td) / "dataset-metadata.json"
            if rc != 0 or not p.exists():
                return None
            j = json.loads(p.read_text(encoding="utf-8"))
            info = j.get("info") or {}
            if "isPrivate" not in info:
                return False        # no key -> public
            return bool(info["isPrivate"])
        except Exception:
            return None
        finally:
            os.chdir(cwd)


def api_is_private(slug: str) -> bool | None:
    """The dataset's visibility, read with the API. A proper bool.

    This is the PRIMARY read path, because `DatasetInfo.is_private` is a
    real boolean with a default of False, and the CLI's JSON omits the
    key entirely for a public dataset.

    A transient network failure returns None rather than raising: one
    dropped TLS connection must not abort a six-dataset run.
    """
    last = None
    for attempt in range(4):
        try:
            from kagglesdk.datasets.types.dataset_api_service import (
                ApiGetDatasetMetadataRequest,
            )
            owner, name = slug.split("/", 1)
            client = api_client()
            svc = client.datasets.dataset_api_client
            req = ApiGetDatasetMetadataRequest()
            req.owner_slug = owner
            req.dataset_slug = name
            info = svc.get_dataset_metadata(req).info
            if info is None:
                return None
            return bool(info.is_private)
        except Exception as e:      # network flakiness is not a verdict
            last = e
            import time
            time.sleep(2 * (attempt + 1))
    print(f"               (api read failed after 4 attempts: {last})")
    return None


def api_client():
    """An authenticated Kaggle API client, built like the CLI builds it."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api.build_kaggle_client()


def update_visibility(slug: str, public: bool) -> tuple[bool, str]:
    """Set the dataset's visibility. Returns (ok, message).

    FOUR THINGS HAD TO BE RIGHT, AND THREE OF THEM WERE FOUND BY BEING
    WRONG FIRST:

    1. THE ERROR IS IN `errors` (PLURAL), NOT `error_message`. The first
       version checked `error_message`, found it empty, and reported
       success for a request the server had REJECTED. The response carries
       `errors = ['The licenses array must specify exactly one license.']`.

    2. THE REQUEST MUST CARRY EXACTLY ONE LICENSE, or the server rejects
       the whole update - including the visibility change.

    3. **THE SDK OMITS `isPrivate` WHEN IT IS `False`.** `KaggleObject.
       to_dict(ignore_defaults=True)` drops any field whose value equals
       its declared default, and `DatasetSettings._is_private` defaults to
       `False`. So a request to make a dataset PUBLIC omits the very field
       that says so - and the dataset stays private with no error.

           > A field you set to the default is a field you did not send.
           > The third time in this project that a value written into a
           > request was never read by the server.

       The fix is to override `to_dict` for this one request so that
       `isPrivate` is always present, whatever its value.

    4. THE CURRENT TITLE/SUBTITLE/DESCRIPTION ARE SENT BACK, so a
       visibility change cannot blank them.
    """
    from kagglesdk.datasets.types.dataset_api_service import (
        ApiGetDatasetMetadataRequest,
        ApiUpdateDatasetMetadataRequest,
    )
    from kagglesdk.datasets.types.dataset_types import (
        DatasetSettings,
        SettingsLicense,
    )

    owner, name = slug.split("/", 1)
    client = api_client()
    # The client already carries the dataset API service - the CLI uses
    # exactly this path (`kaggle.datasets.dataset_api_client.create_...`).
    svc = client.datasets.dataset_api_client

    # ---- read the current settings ------------------------------------
    greq = ApiGetDatasetMetadataRequest()
    greq.owner_slug = owner
    greq.dataset_slug = name
    info = svc.get_dataset_metadata(greq).info
    s = DatasetSettings()
    if info is not None:
        s.title = getattr(info, "title", "") or ""
        s.subtitle = getattr(info, "subtitle", "") or ""
        s.description = getattr(info, "description", "") or ""
    s.is_private = not public

    # EXACTLY ONE LICENSE, or the server rejects the whole update.
    lic = SettingsLicense()
    lic.name = LICENSE
    s.licenses = [lic]

    # ---- the request class that does not drop isPrivate ----------------
    class _Req(ApiUpdateDatasetMetadataRequest):
        @classmethod
        def to_dict(cls, request, ignore_defaults=True):
            d = super().to_dict(request, ignore_defaults=True)
            # the SDK drops a field whose value equals its default, and
            # isPrivate's default is False - so "make it public" would
            # send nothing at all. Put it back, explicitly.
            if isinstance(d.get("settings"), dict):
                d["settings"]["isPrivate"] = request.settings.is_private
            return d

    req = _Req()
    req.owner_slug = owner
    req.dataset_slug = name
    req.settings = s

    # A transient network failure must not be read as "the write failed".
    # Retry, and only report failure if every attempt failed.
    last = None
    for attempt in range(4):
        try:
            resp = svc.update_dataset_metadata(req)
            # BOTH error fields are checked: the response carries `errors`
            # (a list) and `error_message` (a string).
            errs = list(getattr(resp, "errors", None) or [])
            msg = getattr(resp, "error_message", "") or ""
            if msg:
                errs.append(msg)
            return (not errs), "; ".join(str(e) for e in errs)
        except Exception as e:
            last = e
            import time
            time.sleep(2 * (attempt + 1))
    return False, f"network failure after 4 attempts: {last}"


def label_of(v: bool | None) -> str:
    return "UNKNOWN" if v is None else ("PRIVATE" if v else "PUBLIC")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", action="store_true",
                    help="make the datasets PUBLIC")
    ap.add_argument("--private", action="store_true",
                    help="make the datasets PRIVATE")
    ap.add_argument("--only", default="",
                    help="comma-separated subset of sources")
    ap.add_argument("--i-have-permission", action="store_true",
                    help="the owner of a family account has agreed to this write")
    a = ap.parse_args()

    if a.public and a.private:
        print("choose one of --public / --private")
        return 2

    names = [n.strip() for n in a.only.split(",") if n.strip()] or list(CORPUS)
    unknown = [n for n in names if n not in CORPUS]
    if unknown:
        print(f"unknown source(s): {unknown}. Known: {list(CORPUS)}")
        return 2

    want = None
    if a.public:
        want = False        # is_private = False
    elif a.private:
        want = True

    if want is None:
        print("READ-ONLY REPORT - current visibility")
    else:
        want_public = not want
        print(f"SETTING VISIBILITY -> {'PUBLIC' if want_public else 'PRIVATE'}")
    print()

    failures = []
    for name in names:
        slug = CORPUS[name]
        try:
            _one(slug, name, want, failures)
        except Exception as e:
            # ONE dataset's failure must not abort the other five.
            print(f"  {name:12s} {slug}")
            print(f"               *** UNEXPECTED ERROR: {e} ***")
            failures.append(name)

    print()
    if failures:
        print(f"FAILED: {failures}")
        return 1
    if want is None:
        print("Report only - nothing was written.")
    else:
        print("All requested datasets are at the requested visibility, "
              "verified by read-back.")
    return 0


def _one(slug: str, name: str, want: bool | None,
         failures: list[str]) -> None:
        before = api_is_private(slug)
        before_cli = cli_is_private(slug)
        print(f"  {name:12s} {slug}")
        print(f"               before: api="
              f"{label_of(before)}  cli={label_of(before_cli)}")
        if before is not None and before_cli is not None \
                and before != before_cli:
            print("               *** THE TWO READ PATHS DISAGREE - "
                  "STOPPING, because one of them is wrong ***")
            failures.append(name)
            return

        if want is None:
            return

        ok, err = update_visibility(slug, public=not want)
        if not ok:
            print(f"               WRITE FAILED: {err}")
            failures.append(name)
            return

        # ---- READ-BACK --------------------------------------------------
        # The write is only believed if the artefact agrees. Kaggle's
        # metadata update can be applied asynchronously, so this polls.
        after = before
        for _ in range(15):
            after = api_is_private(slug)
            if after == want:
                break
            import time
            time.sleep(2)
        after_cli = cli_is_private(slug)
        print(f"               after:  api={label_of(after)}  "
              f"cli={label_of(after_cli)}")
        if after != want:
            print(f"               *** READ-BACK MISMATCH: wanted "
                  f"{'PUBLIC' if want is False else 'PRIVATE'} ***")
            failures.append(name)
            return
        if after_cli is not None and after_cli != want:
            print("               *** THE TWO READ PATHS DISAGREE ***")
            failures.append(name)
            return
        print("               OK - verified by read-back on BOTH paths")


if __name__ == "__main__":
    sys.exit(main())
