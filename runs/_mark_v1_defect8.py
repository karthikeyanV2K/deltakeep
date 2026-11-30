"""Mark the FAILED next-step artefact as evidence, with the diagnosis.

    python runs/_mark_v1_defect8.py

WHY THIS FILE EXISTS
====================
`runs/dk_nextstep.json` was produced by a run whose V6 cross-artefact gate
FAILED at all three checkpoints. The project's rule is that a falsified
result is **withdrawn in place**, not quietly deleted - and that the
artefact of a failed run is *evidence*, because the failure is what taught
the next defect.

So the artefact is preserved as `runs/dk_nextstep_v1_defect8.json` with a
STATUS and a DEFECT block, and the live `runs/dk_nextstep.json` is left for
the corrected run.

READ-ONLY with respect to the checkpoints.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "runs" / "dk_nextstep.json"
DST = ROOT / "runs" / "dk_nextstep_v1_defect8.json"

DEFECT = {
    "number": 8,
    "name": "the saved optimiser state is ALIASED, not copied",
    "mechanism": (
        "PyTorch's Optimizer.load_state_dict keeps the saved state TENSORS as "
        "they are when no dtype/device conversion is needed. opt.step() then "
        "updates exp_avg and exp_avg_sq IN PLACE. Every arm that loads the "
        "same checkpoint's optimiser state therefore advances a SHARED "
        "momentum, and the arms stop being independent."),
    "evidence": (
        "runs/_diag_dk_optstate_alias.py - `o1.exp_avg IS the saved tensor: "
        "True`; `o2.exp_avg IS o1.exp_avg: True`; after one opt.step() the "
        "saved exp_avg changed by 1.58e-03; with copy.deepcopy it changed by "
        "0.00e+00"),
    "consequence": (
        "V2 was clean. V3 was a no-op, but its input state had already been "
        "advanced. V4 ZEROED THE SHARED exp_avg - destroying the checkpoint's "
        "momentum for V5 - and inherited an advanced exp_avg_sq. V5, the arm "
        "V6 compares, therefore ran on a doubly-mutated momentum, which is "
        "why its delta was about twice the census arm it must reproduce."),
    "fix": (
        "copy.deepcopy the saved optimiser state before every load_state_dict, "
        "in BOTH probes"),
    "also_affects": (
        "the other probe: its E8c arm inherits E8a's advanced exp_avg_sq "
        "(E8a itself is clean - it is the first step in that process, and it "
        "reproduces the census to four decimals, which is the independent "
        "confirmation)"),
    "second_defect_found_in_the_same_probe": {
        "number": 9,
        "name": "a gradient computed on the model the previous arm left behind",
        "detail": (
            "the census's gradient was computed after V4 had stepped the "
            "model, so it was the gradient at the V4-stepped weights rather "
            "than at the checkpoint's. The fix: reload the base state before "
            "computing any gradient."),
    },
    "lesson": (
        "A gate that compares two INDEPENDENT probes is the only thing that "
        "can catch a defect shared by neither one's own arithmetic. Every "
        "check inside one probe agreed with itself; only the cross-artefact "
        "gate could see that the two disagreed."),
}


def main() -> int:
    if not SRC.exists():
        print("runs/dk_nextstep.json is missing")
        return 1
    j = json.loads(SRC.read_text(encoding="utf-8"))
    j["STATUS"] = ("FAILED - the V6 cross-artefact gate FAILED at all three "
                   "checkpoints")
    j["DEFECT"] = DEFECT
    DST.write_text(json.dumps(j, indent=2), encoding="utf-8")
    print(f"wrote {DST.relative_to(ROOT)}")
    print(f"  status : {j['STATUS']}")
    print(f"  defect : {DEFECT['number']} - {DEFECT['name']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
