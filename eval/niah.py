"""Needle-in-a-haystack eval for the bounded O(1) state (red-team demand #1).

Paired probe: identical filler span, two needle sentences (right vs wrong
password) -> teacher-forced NLL of the answer under both conditions.
    itp = NLL(answer | wrong-needle) - NLL(answer | right-needle)
itp >> 0 => the bounded runtime state (retention matrix + 512-token attn
window) carries a single fact across that many filler tokens to the prompt.
itp ~ 0 => the fact is gone. This bounds honest claims about ingest+recall.

Run:  py -3.13 X:/Ai/eval/niah.py --ckpt X:/Ai/kaggle/v2big-runner/log19/ai/train/ckpts/latest.pt
"""
import argparse, csv, os, random, sys, time
sys.path.insert(0, "X:/Ai/model")
os.environ.setdefault("XAI_MODEL", "305m")
import numpy as np
import torch
from model import DeltaKeepHybrid
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="X:/Ai/kaggle/v2big-runner/log19/ai/train/ckpts/latest.pt")
ap.add_argument("--tok", default="X:/Ai/data/kaggle-line/tokenizer-32k.json")
ap.add_argument("--corpus", default="X:/Ai/data/mmap/train_u16.bin")
ap.add_argument("--sizes", default="1024,4096,16384,65536")
ap.add_argument("--depths", default="0.1,0.5,0.9")
ap.add_argument("--trials", type=int, default=3)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", default="X:/Ai/eval/logs/niah.csv")
a = ap.parse_args()
rng = random.Random(a.seed)
torch.manual_seed(a.seed)

tok = Tokenizer.from_file(a.tok)
model = DeltaKeepHybrid().cuda().eval()
c = torch.load(a.ckpt, map_location="cpu", weights_only=False)
model.load_state_dict(c["model"])
print(f"loaded {os.path.basename(a.ckpt)} (step {c['step']}), vocab={tok.get_vocab_size()}")
CORP = np.memmap(a.corpus, dtype=np.uint16, mode="r")

WORDS = ["walnut", "sapphire", "cobalt", "quartz", "antler", "ripple", "ember",
         "thistle", "harbor", "lantern", "cobble", "meadow", "flint", "juniper",
         "pegasus", "cinder", "orchard", "glacier", "violet", "harvest"]
TAIL = " The story ended. Many days later, someone asked them what the secret password was. The password was"


def filler_span(n, used_positions):
    for _ in range(200):
        p = rng.randrange(0, len(CORP) - n)
        span = CORP[p:p + n].astype(np.int64)
        txt = tok.decode(span.tolist())
        if "password" not in txt and "secret" not in txt:
            return span
    raise RuntimeError("could not find clean filler span")


def probe(n, depth, trial):
    needle_w, needle_n = rng.choice(WORDS), rng.randrange(1, 100)
    wrong_w, wrong_n = rng.choice(WORDS), rng.randrange(1, 100)
    while (wrong_w, wrong_n) == (needle_w, needle_n):
        wrong_w, wrong_n = rng.choice(WORDS), rng.randrange(1, 100)
    needle_ids = torch.tensor(tok.encode(
        f"\n\nThe secret password is {needle_w}-{needle_n}.\n\n").ids, device="cuda")
    wrong_ids = torch.tensor(tok.encode(
        f"\n\nThe secret password is {wrong_w}-{wrong_n}.\n\n").ids, device="cuda")
    answer = f" {needle_w}-{needle_n}"
    answer_ids = torch.tensor(tok.encode(answer).ids, device="cuda")
    tail_ids = torch.tensor(tok.encode(TAIL).ids, device="cuda")

    keep = n - len(needle_ids) - len(tail_ids)
    fb = round((1 - depth) * keep)
    raise_span = torch.tensor(filler_span(keep, None), device="cuda")
    for (nid, truth_w) in ((needle_ids, needle_w), (wrong_ids, wrong_w)):
        ids = torch.cat([raise_span[:fb], nid, raise_span[fb:], tail_ids]).unsqueeze(0).cuda()
        with torch.no_grad():
            cur, st, ac, pos = model.prefill(ids)
            nll, hit = 0.0, False
            gen = []
            for i, aid in enumerate(answer_ids.tolist()):
                nll += -torch.log_softmax(cur[0].double(), -1)[aid].item()
                gen.append(int(cur[0].argmax()))
                cur, st, ac = model.step_token(aid, st, ac, pos)
                pos += 1
            gen_txt = tok.decode(gen)
            if needle_w in gen_txt and str(needle_n) in gen_txt:
                hit = True
        if truth_w == needle_w:
            nll_right, hit_right = nll, hit
        else:
            nll_wrong = nll
    return nll_wrong, nll_right, hit_right, needle_w, needle_n


os.makedirs(os.path.dirname(a.out), exist_ok=True)
rows = []
for n in [int(s) for s in a.sizes.split(",")]:
    for depth in [float(d) for d in a.depths.split(",")]:
        itps, hits = [], 0
        t0 = time.time()
        for t in range(a.trials):
            nw, nr, hit, w_v, n_v = probe(n, depth, t)
            itps.append(nw - nr)
            hits += hit
            rows.append([n, depth, t, f"{nr:.4f}", f"{nw:.4f}", f"{nw - nr:.4f}",
                         hit, w_v, n_v])
        mi = sum(itps) / len(itps)
        print(f"n={n:6d} depth={depth:.1f}  itp={mi:8.3f} nats  "
              f"hits={hits}/{a.trials}  ({time.time() - t0:.0f}s)")
        with open(a.out, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        rows = []
print(f"done -> {a.out}")
