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

import os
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

# --- 1) CANONICAL TOKENIZER from dataset mount (always wins over prior output)
INTOK = "/kaggle/input/deltakeep-canonical/tokenizer-32k.json"
if not os.path.exists(INTOK):
    print(f"input listing: {os.listdir('/kaggle/input')}", flush=True)
if os.path.exists(INTOK):
    _sh.copy(INTOK, W_MMAP + "/tokenizer-32k.json")
    print("[kaggle] CANONICAL tokenizer from dataset mount", flush=True)
TOK_HASH = hashlib.md5(open(W_MMAP + "/tokenizer-32k.json", "rb").read()).hexdigest()
print(f"[kaggle] tokenizer md5: {TOK_HASH}", flush=True)
with open(W_MMAP + "/canonical.flag", "w") as cf2:
    cf2.write("1" if _sh and os.path.exists(
        "/kaggle/input/deltakeep-canonical/tokenizer-32k.json") else "0")

# --- 2) marker-guarded pulls from prior session output
_marker_prev = "/kaggle/input/v2big-runner/ai/data/mmap/tok.marker"
MATCH = (os.path.exists(_marker_prev)
         and open(_marker_prev).read().strip() == TOK_HASH)
if not MATCH:
    print("[kaggle] prior output tokenizer MISMATCH/different -> fresh corpus+ckpt",
          flush=True)
for path_in, path_out, label in [
    ("/kaggle/input/v2big-runner/latest.pt", W + "/train/ckpts/latest.pt", "ckpt"),
    ("/kaggle/input/v2big-runner/ai/data/mmap/train_u16.bin",
     W_MMAP + "/train_u16.bin", "corpus (2.4GB)"),
]:
    if MATCH and os.path.exists(path_in) and not os.path.exists(path_out):
        _sh.copy(path_in, path_out)
        print(f"[kaggle] pulled {label} from prior session", flush=True)
if MATCH:
    for fin, fout, lab in [
        ("/kaggle/input/v2big-runner/ai/data/mmap/eval_u16.bin",
         W_MMAP + "/eval_u16.bin", "eval"),
        ("/kaggle/input/v2big-runner/ai/data/mmap/carved.marker",
         W_MMAP + "/carved.marker", "carved.marker"),
        ("/kaggle/input/v2big-runner/ai/data/mmap/tok.marker",
         W_MMAP + "/tok.marker", "tok.marker"),
    ]:
        if os.path.exists(fin) and not os.path.exists(fout):
            _sh.copy(fin, fout)
            print(f"[kaggle] pulled {lab} from prior session", flush=True)
elif os.path.exists(W_MMAP + "/eval_u16.bin"):
    os.remove(W_MMAP + "/eval_u16.bin")

import build_real
TOK = Path(W_MMAP + "/tokenizer-32k.json")
build_real.TOK_PATH = TOK          # patch BEFORE any save; global resolved at save time

STORY_TXT = "/kaggle/input/tiny-stories-ds/TinyStoriesV3-GPT4-train.txt"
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
subprocess.run([sys.executable, "-u", W + "/train/loop.py", "--steps", "36610",
                "--ckpt-on", "--batch", "8"], cwd=W, env=env)
print("=== session ended ===", flush=True)
'''
out.append(body)
with open("X:/Ai/kaggle/v2big-runner/runner.py", "w", encoding="utf-8") as f:
    f.write("".join(out))
import os
print("kernel written:", os.path.getsize("X:/Ai/kaggle/v2big-runner/runner.py"), "bytes")
