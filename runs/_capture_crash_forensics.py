"""Capture the Windows event-log forensics for the 2026-11-30 probe crashes.

    python runs/_capture_crash_forensics.py [--hours 24] [--out FILE]

WHY THIS FILE EXISTS
====================
`docs/MACHINE_LIMITS.md` records WHY two probes died on 2026-11-30. That
document's crash facts are, without this file, **transcribed prose** - and
transcribed prose is exactly the kind of number that drifts from the thing
it describes. (This project has been bitten by that repeatedly: a
"directory name is not a content hash", a "local rebuild is not the
published artefact", a "the log is stale relative to the code".)

So the facts are captured FROM the event log into an artefact, and
`runs/_verify_machine_limits.py` checks the document against the artefact.

WHAT IT READS
-------------
Two Windows event logs, which together tell the whole story:

  * **System / event 2004** (`Microsoft-Windows-Resource-Exhaustion-
    Detector`) - "Windows successfully diagnosed a low virtual memory
    condition", followed by the programs that consumed the most virtual
    memory and HOW MUCH. This is the *cause*.

  * **Application / event 1000** (`Application Error`) - the faulting
    module, the exception code and the fault offset. This is the
    *symptom*.

The two probes that died produced **identical fault offsets** in
`VCRUNTIME140.dll`. That identity is the evidence that the fault was in
the machine and not in either probe.

READ-ONLY. Writes one small JSON file.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "runs" / "dk_crash_forensics.json"

PS = r"""
$ErrorActionPreference = 'SilentlyContinue'
$since = (Get-Date).AddHours(-__HOURS__)
$out = @()
foreach ($log in @('System','Application')) {
  Get-WinEvent -FilterHashtable @{LogName=$log; StartTime=$since} |
    Where-Object { $_.Id -in 1000,1001,2004 } |
    ForEach-Object {
      $out += [pscustomobject]@{
        log        = $log
        id         = $_.Id
        provider   = $_.ProviderName
        time       = $_.TimeCreated.ToString('yyyy-MM-dd HH:mm:ss')
        message    = $_.Message
      }
    }
}
$out | ConvertTo-Json -Depth 4 -Compress
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=24,
                    help="how many hours BACK to look (the window is "
                         "[now - hours, now])")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    script = PS.replace("__HOURS__", str(args.hours))
    p = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    raw = (p.stdout or "").strip()
    events = []
    if raw:
        try:
            events = json.loads(raw)
        except json.JSONDecodeError:
            # a single event serialises as an OBJECT, not an array
            events = [json.loads(raw)]
    if isinstance(events, dict):
        events = [events]

    # ---- keep only the events that are actually about this failure ----
    # NOTE the filter is deliberately SPECIFIC. A loose filter (any event
    # mentioning 0xc0000005) also collects an unrelated application's
    # crash loop - 50+ EpicWebHelper.exe faults on the same morning -
    # which would bury the two events that matter.
    res = []
    for e in events:
        msg = (e.get("message") or "")
        low = msg.lower()
        if e.get("id") == 2004 or ("python.exe" in msg
                                  and ("0xc0000005" in low
                                       or "vcruntime140" in low)):
            res.append(e)
    res.sort(key=lambda e: (e.get("time") or "", e.get("id") or 0))

    out = {
        "captured_hours": args.hours,
        "machine": "karth",
        "events": res,
        "note": ("the event ids are 2004 (the Resource-Exhaustion-Detector's "
                 "'low virtual memory condition', with the per-process "
                 "commit usage) and 1000/1001 (Application Error / Windows "
                 "Error Reporting, with the faulting module, the exception "
                 "code and the fault offset). The filter is deliberately "
                 "specific to python.exe: a loose filter also collects an "
                 "unrelated application's crash loop from the same morning."),
    }
    p_out = pathlib.Path(args.out)
    p_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"captured {len(res)} relevant event(s) -> {p_out.relative_to(ROOT)}")
    for e in res:
        first = (e.get("message") or "").splitlines()
        head = " | ".join(first[:3])[:200]
        print(f"  {e.get('time')}  {e.get('log')}/{e.get('id')}  {head}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
