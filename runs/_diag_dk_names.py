"""Print the model's canonical parameter names and their grouping.

The point: `named_parameters()` gives 121 tensors (head.weight is DE-DUPED
because it IS embed.weight), but the state dict carries 122 keys + buffers.
Any direction built from the state dict therefore counts the tied tensor
TWICE unless it is built from the canonical set.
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

net = _mod.DeltaKeepHybrid(seat=False)
np_names = [n for n, _ in net.named_parameters()]
sd_names = list(net.state_dict().keys())
buffers = [n for n, _ in net.named_buffers()]

print(f"named_parameters() : {len(np_names)}")
print(f"state_dict() keys  : {len(sd_names)}")
print(f"named_buffers()    : {len(buffers)}")
print(f"buffers            : {buffers}")
print()
print("state_dict keys NOT in named_parameters():")
for n in sd_names:
    if n not in np_names:
        print(f"   {n}")
print()
print("the first 12 canonical parameter names:")
for n in np_names[:12]:
    print(f"   {n}")
print("...")
print("a retention block's names:")
for n in np_names:
    if n.startswith("blocks.0."):
        print(f"   {n}")
print()
print("an attn block's names:")
for n in np_names:
    if n.startswith("blocks.2."):
        print(f"   {n}")
print()
print("the block-level norms (n1/n2) and the final norm:")
for n in np_names:
    if ".n1." in n or ".n2." in n or n.startswith("norm"):
        print(f"   {n}")
