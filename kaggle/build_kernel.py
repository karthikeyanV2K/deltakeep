"""Build the self-contained Kaggle kernel: embeds real source files as strings,
writes them at runtime, bootstraps tokenizer (if missing), builds 1.2B corpus,
then trains. No dataset upload needed (datasets API blocked on this account).
"""
FILES = [
    ("retention.py", "X:/Ai/model/retention.py"),
    ("model.py", "X:/Ai/model/model.py"),
    ("dataset.py", "X:/Ai/train/dataset.py"),
    ("thermal.py", "X:/Ai/train/thermal.py"),
    ("loop.py", "X:/Ai/train/loop.py"),
    ("build_real.py", "X:/Ai/data/build_real.py"),
    ("build_big.py", "X:/Ai/data/build_big.py"),
]

import os, sys
print("eval bin: carved at runtime from corpus tail (disjoint held-out)")

out = ['"""DELTAKEEP V2-BIG: SELF-CONTAINED Kaggle kernel.\n',
       "Writes embedded sources to /kaggle/working/ai, builds tokenizer+corpus,\n",
       'then trains. Cross-session: outputs keep ckpts.\n', '"""\n',
       "import os, sys\n", "W = '/kaggle/working/ai'\n",
       "os.environ['XAI_ROOT'] = W\n",'SOURCES = {\n']

for name, path in FILES:
    with open(path, encoding="utf-8") as f:
        src = f.read()
    # triple-quote-safe embedding
    if '"""' in src:
        delim = "'''" if "'''" not in src else "'\"\"ulate'"
        if "'''" in src:
            raise SystemExit(f"unsupported quoting in {name}")
    else:
        delim = '"""'
    out.append(f'{delim}{name}{delim}: r{delim}{src}{delim},\n')
out.append('}\n')

body = '''

import glob, hashlib, shutil, subprocess, sys, time
from pathlib import Path

for name, src in SOURCES.items():
    sub = "model" if name in ("retention.py", "model.py") else \\
        ("data" if name in ("build_real.py", "build_big.py") else "train")
    d = os.path.join(W, sub)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name), "w", encoding="utf-8") as f:
        f.write(src)

W_DATA = W + "/data"
W_MMAP = W_DATA + "/mmap"
os.makedirs(W_MMAP, exist_ok=True)
os.makedirs(W + "/logs", exist_ok=True)
os.makedirs(W + "/train/ckpts", exist_ok=True)
os.makedirs(W + "/train/logs", exist_ok=True)

sys.path.insert(0, W_DATA)
sys.path.insert(0, W + "/model")
sys.path.insert(0, W + "/train")

os.environ["XAI_MODEL"] = "305m"
os.environ["XAI_LR"] = "1.8e-4"
os.environ["XAI_LR_MIN"] = "1.8e-5"

import shutil as _sh

# --- 1) CHAIN STATE: pinned by dataset path, never by basename luck.
# Root cause of the session-4 re-tread: the owner account (acc1) mounts the
# chain dataset at /kaggle/input/deltakeep-chain-v18, while collaborators
# (acc2) get /kaggle/input/datasets/<owner>/<slug>; the old index seeded the
# walk with the collaborator path only, so on acc1 every chain file resolved
# through a free-for-all basename walk where deltakeep-canonical's OLD
# 96M-era eval_u16.bin shadowed the chain's (VAL read the wrong exam all
# session) and the resume point regressed to a stale self-output.
def _chain_root():
    cands = [
        "/kaggle/input/datasets/family-acc1/deltakeep-chain-v18",
        "/kaggle/input/deltakeep-chain-v18",
    ]
    for c in cands:
        if os.path.isdir(c):
            return c
    hits = glob.glob("/kaggle/input/datasets/*/deltakeep-chain-v18")
    return sorted(hits)[0] if hits else None
CHAIN = _chain_root()
if CHAIN is None:
    print("FATAL: chain dataset not mounted - refusing to guess chain state",
          flush=True)
    sys.exit(1)
print(f"[kaggle] chain dataset pinned: {CHAIN}", flush=True)

def _chain(name):
    p = os.path.join(CHAIN, name)
    if os.path.exists(p):
        return p
    hits = glob.glob(os.path.join(CHAIN, "**", name), recursive=True)
    return sorted(hits)[0] if hits else None

def _build_index():
    idx = {}
    def walk(root):
        n = 0
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for fn in sorted(filenames):
                if fn.endswith(".pyc"):
                    continue
                idx.setdefault(fn, os.path.join(dirpath, fn))
                n += 1
                if n > 50000:
                    return
    walk("/kaggle/input")     # non-chain assets only (TinyStories txt etc.)
    return idx
IDX = _build_index()
print("input index files:", len(IDX), flush=True)
def _src(name):
    return IDX.get(name)

INTOK_CANDS = [
    _chain("tokenizer-32k.json"),                              # chain state first
    "/kaggle/input/deltakeep-canonical/tokenizer-32k.json",   # canonical fallback (same a88e line)
    None,                                                      # fallback: walk index
]
_intok = next((p for p in INTOK_CANDS if p and os.path.exists(p)), _src("tokenizer-32k.json"))
if _intok is None:
    print("FATAL: no tokenizer source in mounts", flush=True)
    sys.exit(1)
_sh.copy(_intok, W_MMAP + "/tokenizer-32k.json")
print(f"[kaggle] tokenizer from {_intok}", flush=True)
TOK_HASH = hashlib.md5(open(W_MMAP + "/tokenizer-32k.json", "rb").read()).hexdigest()
print(f"[kaggle] tokenizer md5: {TOK_HASH}", flush=True)
with open(W_MMAP + "/canonical.flag", "w") as cf2:
    cf2.write("1" if os.path.exists(
        "/kaggle/input/deltakeep-canonical/tokenizer-32k.json") else "0")

# --- 2) marker-guarded pulls (chain dataset only - never self-output, never canonical)
_marker_prev = _chain("tok.marker")
MATCH = bool(_marker_prev) and open(_marker_prev).read().strip() == TOK_HASH
if not MATCH:
    print("[kaggle] chain tok.marker missing/tokenizer MISMATCH -> fresh corpus+ckpt",
          flush=True)
else:
    print("[kaggle] chain state MATCH -> resuming", flush=True)
if MATCH:
    _ckpt = _chain("latest.pt")
    if _ckpt is None:
        print("FATAL: chain matched but latest.pt missing from chain dataset", flush=True)
        sys.exit(1)
    if not os.path.exists(W + "/train/ckpts/latest.pt"):
        _sh.copy(_ckpt, W + "/train/ckpts/latest.pt")
        print(f"[kaggle] pulled ckpt (latest) from chain: {_ckpt}", flush=True)
    _corpus = _chain("train_u16.bin")
    if _corpus is None:
        print("FATAL: chain matched but train_u16.bin missing from chain dataset", flush=True)
        sys.exit(1)
    if not os.path.exists(W_MMAP + "/train_u16.bin"):
        _sh.copy(_corpus, W_MMAP + "/train_u16.bin")
        print("[kaggle] pulled corpus (2.3GB) from chain", flush=True)
    for _name in ["eval_u16.bin", "carved.marker", "tok.marker"]:
        _fin = _chain(_name)
        _fout = W_MMAP + "/" + _name
        if _fin is None:
            print(f"FATAL: chain matched but {_name} missing from chain dataset", flush=True)
            sys.exit(1)
        if not os.path.exists(_fout):
            _sh.copy(_fin, _fout)
            print(f"[kaggle] pulled {_name} from chain", flush=True)
    if not os.path.exists(W_MMAP + "/eval_u16.bin"):
        print("FATAL: chain matched but eval missing", flush=True)
        sys.exit(1)
elif os.path.exists(W_MMAP + "/eval_u16.bin"):
    os.remove(W_MMAP + "/eval_u16.bin")

import build_real
TOK = Path(W_MMAP + "/tokenizer-32k.json")
build_real.TOK_PATH = TOK          # patch BEFORE any save; global resolved at save time

STORY_TXT = _src("TinyStoriesV3-GPT4-train.txt") or "/kaggle/input/tiny-stories-ds/TinyStoriesV3-GPT4-train.txt"
if os.path.exists(STORY_TXT):
    def kaggle_stories_iter(max_stories=None):
        n = 0
        with open(STORY_TXT, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield line
                n += 1
                if max_stories and n >= max_stories:
                    return
    build_real.stories_iter = kaggle_stories_iter
    print("[kaggle] stories source: attached TinyStories txt (no internet)",
          flush=True)
else:
    print("FATAL: TinyStories txt not found in attached datasets "
          f"(ls input: {os.listdir('/kaggle/input')})", flush=True)
    sys.exit(1)
if not TOK.exists():
    t0 = time.time()
    print("[kaggle] training ByteLevel BPE 32k from scratch...", flush=True)
    sample = list(build_real.python_windows(build_real.collect_python()[:1200]))[:4000]
    sample += [t for t in build_real.stories_iter(max_stories=8000)]
    tok = build_real.train_tokenizer(sample)
    print(f"tokenizer done vocab={tok.get_vocab_size()} ({time.time()-t0:.0f}s)",
          flush=True)
else:
    print("[kaggle] tokenizer present", flush=True)

BIN = Path(W_MMAP + "/train_u16.bin")
if not BIN.exists():
    t0 = time.time()
    os.environ["BIGBIN"] = str(BIN)
    os.environ["BIGPROG"] = W_MMAP + "/big.progress"
    os.environ["V2BIGLOG"] = W + "/logs/v2big.log"
    import build_big
    r = build_big.run(target=1200000000)
    print(f"corpus rc: {r} ({time.time()-t0:.0f}s)", flush=True)
    if not r:
        print("FATAL: corpus build failed - aborting session", flush=True)
        sys.exit(1)
else:
    print("[kaggle] corpus present", flush=True)

Path(W_MMAP + "/tok.marker").write_text(TOK_HASH)
if not os.path.exists(W_MMAP + "/carved.marker"):
    n_bytes = BIN.stat().st_size
    with open(BIN, "rb") as cf:
        cf.seek(n_bytes - 20000)
        evb = cf.read()
    with open(W_MMAP + "/eval_u16.bin", "wb") as ef:
        ef.write(evb)
    with open(BIN, "r+b") as tf:
        tf.truncate(n_bytes - 20000)
    Path(W_MMAP + "/carved.marker").write_text("carved")
    print("[kaggle] eval carved from corpus tail (10k tok) + train truncated "
          "- strictly held-out", flush=True)
elif not os.path.exists(W_MMAP + "/eval_u16.bin"):
    print("FATAL: carved.marker present but eval missing", flush=True)
    sys.exit(1)

import torch
from model import DeltaKeepHybrid
_m = DeltaKeepHybrid()
print(f"[kaggle] V3 model: {sum(p.numel() for p in _m.parameters()) / 1e6:.1f}M params"
      f" | layers={len(_m.blocks)}", flush=True)
del _m

print("=== GPU check ===", flush=True)
subprocess.run(["nvidia-smi"], env=dict(os.environ))
print("=== launching training loop (36,610 steps target) ===", flush=True)
env = dict(os.environ)
env["XAI_PACER"] = "off"
env["XAI_AMP"] = "fp16"
env["XAI_MIN_RESUME"] = "11500"
subprocess.run([sys.executable, "-u", W + "/train/loop.py", "--steps", "36610",
                "--ckpt-on", "--batch", "8"], cwd=W, env=env)
print("=== session ended ===", flush=True)
'''
out.append(body)
with open("X:/Ai/kaggle/v2big-runner/runner.py", "w", encoding="utf-8") as f:
    f.write("".join(out))
import json
acc = "acc2" if "--acc2" in sys.argv else "acc1"
variant = {
    "acc1": {
        "id": "family-acc1/v2big-runner",
        "dataset_sources": ["tomasbebra/tiny-stories-ds",
                            "family-acc1/deltakeep-canonical",
                            "family-acc1/deltakeep-chain-v18"],
        "kernel_sources": ["family-acc1/v2big-runner"],
    },
    "acc2": {
        "id": "karthikeyanv2k/v2big-runner",
        "dataset_sources": ["tomasbebra/tiny-stories-ds",
                            "family-acc1/deltakeep-chain-v18"],
        "kernel_sources": ["karthikeyanv2k/v2big-runner"],
    },
}[acc]
meta = {"code_file": "runner.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "accelerator": "nvidiaTeslaT4",
        "enable_tpu": False, "enable_internet": True,
        "competition_sources": [], "model_sources": [], "title": "v2big runner"}
meta.update(variant)
with open("X:/Ai/kaggle/v2big-runner/kernel-metadata.json", "w") as f:
    json.dump(meta, f, indent=1)
import os
print("kernel written:", os.path.getsize("X:/Ai/kaggle/v2big-runner/runner.py"), "bytes")
print("metadata:", acc, "->", meta["id"], "| datasets:", meta["dataset_sources"])
