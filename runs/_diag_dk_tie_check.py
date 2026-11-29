"""Is the head/embedding tie what broke the D2 group decomposition?

A zero-second diagnostic. It answers ONE question: does `load_state_dict`
write BOTH "embed.weight" and "head.weight" into the SAME parameter?

    python runs/_diag_dk_tie_check.py

Reads only the checkpoint. Writes nothing.
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))

_spec = importlib.util.spec_from_file_location(
    "dk_model", ROOT / "model" / "model.py")
_mod = importlib.util.module_from_spec(_spec)
sys.modules["dk_model"] = _mod
_spec.loader.exec_module(_mod)

CKPT = ROOT / "runs" / "s13_output" / "ckpts" / "step_1250.pt"

print("=" * 74)
print("THE TIE CHECK")
print("=" * 74)

blob = torch.load(CKPT, map_location="cpu", weights_only=True)
sd = blob["model"]

# 1. are the two state-dict entries the same storage?
e = sd.get("embed.weight")
h = sd.get("head.weight")
print(f"embed.weight in state dict : {e is not None}")
print(f"head.weight  in state dict : {h is not None}")
if e is not None and h is not None:
    print(f"same data_ptr              : {e.data_ptr() == h.data_ptr()}")
    print(f"same storage_offset        : {e.storage_offset() == h.storage_offset()}")
    print(f"identical values           : {torch.equal(e, h)}")

# 2. does the LIVE model share one parameter between them?
net = _mod.DeltaKeepHybrid(seat=False)
print()
print(f"live: net.head.weight is net.embed.weight : "
      f"{net.head.weight is net.embed.weight}")
print(f"live: same data_ptr                       : "
      f"{net.head.weight.data_ptr() == net.embed.weight.data_ptr()}")

# 3. does named_parameters() de-duplicate them?
np_names = [n for n, _ in net.named_parameters()]
print(f"named_parameters() contains 'head.weight' : "
      f"{'head.weight' in np_names}")
print(f"named_parameters() contains 'embed.weight': "
      f"{'embed.weight' in np_names}")
print(f"named_parameters() count                  : {len(np_names)}")
print(f"state_dict() has 'head.weight'            : "
      f"{'head.weight' in net.state_dict()}")

# 4. THE DECISIVE EXPERIMENT: load a state dict in which ONLY
#    "embed.weight" has been perturbed, and see whether the model's
#    embedding tensor actually moved.
print()
print("-" * 74)
print("THE DECISIVE EXPERIMENT")
print("-" * 74)
base = {k: v.detach().clone() for k, v in net.state_dict().items()}
with torch.no_grad():
    base["embed.weight"][0, 0] += 1.0        # perturb ONE element
    net.load_state_dict(base)
got = net.embed.weight[0, 0].item()
print(f"embed.weight[0,0] was set to 1.0 in the state dict")
print(f"after load_state_dict, net.embed.weight[0,0] = {got:.6f}")
print(f"head.weight[0,0] = {net.head.weight[0,0].item():.6f}")
if abs(got - 1.0) < 1e-6:
    print()
    print("VERDICT: the perturbation SURVIVED.")
    print("  The tie did NOT void this group's measurement.")
else:
    print()
    print("VERDICT: THE PERTURBATION WAS VOIDED.")
    print("  load_state_dict wrote the UNCHANGED 'head.weight' into the")
    print("  SAME parameter afterwards, so the 'embed' group's row in D2")
    print("  measured the BASE model. Its +0.0000 rise was an ARTEFACT,")
    print("  not a finding.")
print()
print("THE FIX: 'embed.*' and 'head.*' must be ONE group, and the group")
print("must move BOTH keys together.")
