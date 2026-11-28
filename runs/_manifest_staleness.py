"""Do the EXISTING (old) manifests carry the staleness marker?  If not, the
runner will reject them and force a rebuild - which is what we want for the
instructions dataset, and honest for the rest."""
import glob
import json
import os

for f in sorted(glob.glob("data/v3/meta-*.json")):
    d = json.load(open(f, encoding="utf-8"))
    name = os.path.basename(f)
    probes = d.get("leak_probe_windows", "ABSENT")
    det = d.get("leak_detector", "ABSENT")
    verdict = "ACCEPTED" if isinstance(probes, int) and probes >= 20 else \
              "REJECTED -> rebuild"
    print(f"  {name:26s} probes={str(probes):8s} detector={str(det):36s} "
          f"{verdict}")
