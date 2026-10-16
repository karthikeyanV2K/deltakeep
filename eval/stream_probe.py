"""Isolated stream-memory probe (run as subprocess - WDDM OOM poisons CUDA context,
so the main fight process must not touch the baseline 1M stream itself).
Prints PROBE_JSON:{...} always. Run: py -3.13 stream_probe.py --model hybrid --tokens 1000000"""
import sys, json, argparse
sys.path.insert(0, "X:/Ai/model")
sys.path.insert(0, "X:/Ai/train")
sys.path.insert(0, "X:/Ai/eval")
import numpy as np
import torch
from model import DeltaKeepHybrid
from baseline import KarthBaseline
from dataset import SEQ

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tokens", type=int, required=True)
a = ap.parse_args()
out = {"model": a.model, "done": 0, "kb_tok": None, "peak_gb": None, "oom_at": None}
done = 0
try:
    dev = "cuda"
    m = (DeltaKeepHybrid() if a.model == "hybrid" else KarthBaseline()).to(dev)
    ckpt = ("X:/Ai/train/ckpts/latest.pt" if a.model == "hybrid"
            else "X:/Ai/eval/ckpts_baseline/latest.pt")
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    m.load_state_dict(c["model"])
    m.eval()
    arr = np.memmap("X:/Ai/data/mmap/train_u16.bin", dtype=np.uint16, mode="r")
    chunks = a.tokens // SEQ
    v0 = torch.cuda.memory_allocated() / 1e9
    st, cache = None, None
    with torch.no_grad():
        for i in range(chunks):
            ids = torch.tensor(np.array(arr[i * SEQ:(i + 1) * SEQ], dtype=np.int64),
                               device=dev)[None]
            with torch.autocast(dev, torch.bfloat16):
                if a.model == "hybrid":
                    _, st = m(ids, states=st, return_states=True)
                else:
                    _, cache = m(ids, cache=cache)
            done = (i + 1) * SEQ
    v1 = torch.cuda.memory_allocated() / 1e9
    out.update(done=done, kb_tok=(v1 - v0) * 1e6 / max(done, 1),
               peak_gb=torch.cuda.max_memory_allocated() / 1e9)
except (torch.OutOfMemoryError, RuntimeError) as e:
    if "out of memory" in str(e).lower():
        out["oom_at"] = done
        out["done"] = done
    else:
        raise
finally:
    print("PROBE_JSON:" + json.dumps(out), flush=True)
