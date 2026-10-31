"""Localize where chunked-prefill diverges from full forward (debug probe)."""
import os, sys
sys.path.insert(0, "X:/Ai/model")
os.environ.setdefault("XAI_MODEL", "305m")
import torch
from model import DeltaKeepHybrid

torch.manual_seed(0)
model = DeltaKeepHybrid().cuda().eval()
c = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
model.load_state_dict(c["model"])
L = 1024
ids = torch.randint(0, 32000, (L,), device="cuda")

# FULL trajectory: x after each block for every position (i, pos)
with torch.no_grad():
    x = model.embed(ids.view(1, -1))
    full_traj = [x.clone()]
    for b in model.blocks:
        h = b.n1(x)
        if b.is_attn:
            x = x + b.mix(h)
        else:
            o, _ = b.mix(h, None)
            x = x + o
        x = x + b.mlp(b.n2(x))
        full_traj.append(x.clone())
full_traj.append(model.norm(x))

# CHUNKED trajectory replicating prefill: capture abs positions of interest
WATCH = (0, 511, 512, 1023)
with torch.no_grad():
    states = [None] * len(model.blocks)
    acache = [None] * len(model.blocks)
    chunk_traj = {(s + p): {} for s in range(0, L, 512) for p in (0, 511)}
    for s in range(0, L, 512):
        x = model.embed(ids[s:s + 512].view(1, -1))
        for i, b in enumerate(model.blocks):
            h = b.n1(x)
            if b.is_attn:
                o, acache[i] = b.mix.forward_chunk(h, acache[i], s)
            else:
                o, states[i] = b.mix(h, states[i])
            x = x + o
            x = x + b.mlp(b.n2(x))
            for p in (0, 511):
                chunk_traj[s + p][i] = x[:, p].clone()
    for p in (0, 511):
        chunk_traj[s + p]["final"] = model.norm(x[:, p].clone())

# compare
for pos in WATCH:
    if pos not in chunk_traj:
        continue
    print(f"--- position {pos} ---")
    for i, b in enumerate(model.blocks):
        if i == 0:
            continue
        ref = full_traj[i][0, pos]
        got = chunk_traj[pos][i - 1]
        d = (got - ref).abs().max().item()
        kind = "ATTN" if b.is_attn else "RET "
        print(f"  after block {i - 1:2d} [{kind}] d = {d:.4g}")
    if "final" in chunk_traj[pos]:
        dfin = (chunk_traj[pos]["final"] - full_traj[-1][0, pos]).abs().max().item()
        print(f"  final head-input d = {dfin:.4g}")
