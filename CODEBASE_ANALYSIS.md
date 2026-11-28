# FULL CODEBASE ANALYSIS — deltakeep

**Date:** 2026-11-28 · **Scope:** every `.py` in `model/ train/ eval/ domain/ deltakeep/ scripts/ data/`
(`parked/` excluded — 290 archived files from prior projects)
**Method:** static import census, gate execution, byte-level leak probing, AST closure checks.
**Status:** ✅ verified by execution/tooling · ◐ static reading, not executed · ⚠️ inferred.

---

## 0. THE HEADLINE

Three findings are **real and live**, and one of them had been silently poisoning the
corpus for the whole project.

| # | Finding | Blast radius | Status |
|---|---|---|---|
| **1** | The `instructions` corpus has a **real train/eval leak** — the same **task** appears in two source datasets (OpenHermes appends `\nPLAINFORMAT`, CodeAlpaca does not), so one copy lands in eval and the rest in train | Every validation metric on that shard is **optimistic**; the SFT arm would have trained and scored on contaminated data | **FIXED in the builder** ✅ — needs a rebuild |
| **2** | The builder's **own leak detector could not see it** — it searched only the last 128 KB of the eval shard as one contiguous run | `leak_found: false` was written into every manifest | **FIXED** ✅ — now probes 40 scattered windows |
| **3** | The **corpus gate (C1–C9) had never run against the real corpus** — it read `meta.json`, and the corpus has `meta-<source>.json` | The one independent check that could have contradicted the builder was structurally incapable of opening the shipped corpus | **FIXED** ✅ |
| **4** | The **pipeline runner was stuck at 3/6** — a kernel in ERROR with a stale dataset was neither verified nor re-pushed | Three corpora could never complete; the pipeline could not proceed to the arms | **FIXED** ✅ |
| **5** | The **checkpoint dataset upload was unverified** — `datasets create` on an existing slug returns rc=0 and does nothing | ARM 3 (SFT) would have trained on a **stale checkpoint** while the log said `rc 0` | **FIXED** ✅ |

**Two more found on 2026-11-29**, both of them about *inherited* false confidence:

| # | Finding | Blast radius | Status |
|---|---|---|---|
| **6** | The **64-gram leak guard was phase-blind by construction** — it samples gram starts on a fixed-offset grid, so two copies of the same content at different offsets share almost no grams | The shared content was **invisible to the guard** even though it is exactly a 256-token contiguous block — the very thing the detector finds | **FIXED** ✅ — replaced by content-key grouping |
| **7** | The **manifest had no staleness marker** — a dataset built by the weak detector carried `leak_found: false`, and the runner believed it | The leak fix would have sat in the source file while the pipeline accepted the **old, contaminated** dataset | **FIXED** ✅ — `leak_probe_windows` + runner rejects `< 20` |

**One more, found on 2026-11-29 late** — the instructions corpus was **under
target**, and the cause turned out to be a *budget* bug rather than a data bug:

| # | Finding | Blast radius | Status |
|---|---|---|---|
| **8** | The **per-source token budgets were independent**, so a source that ran out of data left its budget **unspent and lost**. The yield was therefore **not monotonic in the target**: a **180M** target produced **12.42M** tokens, and a **11.5M** target produced only **7.26M** — *less*. OpenHermes was cut off at its 45% share (5.2M tok) although its dataset has a million rows | The `instructions` corpus could never reach its target, so the runner sat at **4/6** forever. The target was ALSO measured in the wrong unit: the collection counted **raw** tokens while the shards held **written** ones, a **12%** over-estimate (`fit_pair` trims an over-long pair's prompt and drops a pair whose completion cannot fit) | **FIXED** ✅ — the unspent budget is **redistributed** to the sources that still have data, and the budget is counted in **written** tokens via the real `fit_pair` |

**And one more, found on 2026-11-29 late evening** — the corpus datasets were
**never public**, and every gate that said they were public was reading a string the
server never reads:

| # | Finding | Blast radius | Status |
|---|---|---|---|
| **13** | **The privacy of a dataset is decided by a CLI FLAG, not by the metadata file.** Measured in the CLI's own source (`kaggle_api_extended.py` 2.2.5): `dataset_create_new()` sets `request.is_private = not public` — the `--public` **flag** — and **never reads** the `isPrivate` key in `dataset-metadata.json`; and `dataset_create_version()` builds a request body with `version_notes, subtitle, description, files, category_ids, delete_old_versions` and **no privacy field at all**. So `"isPrivate": False` in the metadata file is **decorative**, and *no number of `datasets version` uploads can ever flip an existing dataset* | Every corpus dataset was **PRIVATE** while the runner's log printed "public" for all six — and `check_v3_kernel_gate.py` **G9 passed**, because G9 checked that decorative string. The check that should have caught it could not fire at all: `dataset_is_private()` read `dataset-metadata.json` from a temp directory while `kag()` ran every command with `cwd=ROOT`, so the file was never there and the function **always** returned `None` | **FIXED** ✅ — all six datasets flipped to PUBLIC through `update_dataset_metadata` (read-back verified on two independent paths); `kag()` takes a `cwd`; the gate **refuses to pass on an unknown**; G9 checks the `--public` flag; a 1-byte private probe proves the gate can fail |

Again the same lesson: **a gate that reports success while the thing it guards is wrong
is worse than no gate.** The digit-atom gate flagged non-digits (too strict); the upload
gate reported success without uploading (too lax); the corpus gate could not open its
own corpus (never ran); the leak gate searched the wrong 128 KB (ran, saw nothing).
All four now have negative controls or artefact-level checks.

And a second lesson, learned the hard way on finding 1: **a fix that is not proved
against the real artefact is not a fix.** Three successive "fixes" were written, each
plausible, each measured to still leak. Only the fourth was validated on the real
49,178-pair file with an **exhaustive** check before it was committed — see §3.

And a third, from finding 8: **a target is a contract, and the two sides of it must
be measured in the same unit.** "11,500,000 tokens" meant 11.5M *raw* tokens on one
side of the build and 11.5M *written* tokens on the other, and the two differ by 12%.
The result was a target that could never be reached — and the symptom was filed as
"the source is too small", which was **false**. The source was large enough; the
accounting was wrong.

And a fourth, from finding 13: **a field you write is not a field the server reads.**
Three times now, in three different places — the kernel's `id` (Kaggle derives the slug
from the *title*), the `isPrivate` key (Kaggle reads the *flag*), and the SDK's own
`to_dict()` (it **drops** a field whose value equals its default, so a request to
make a dataset public omitted the field that says so). The general rule:

> **Before you write a value into a request and trust it, find the line of code that
> reads it. If you cannot name that line, you have written a wish, not a setting.**

And a fifth, also from finding 13: **a check that can only ever return "unknown" is
not a check.** `dataset_is_private()` returned `None` on every single call, for
months, and the code that consumed it tested `if priv is True` — so the branch was
unreachable. The fix is not only to correct the read; it is to **make the unknown
case a failure**, so that a broken reader cannot masquerade as a passing one.

---

## 1. DIRECTORY MAP

| Dir | Files | Bytes | Role |
|---|---:|---:|---|
| `data/` | 60 | 1.97 GB | corpus builder + **~1.9 GB of real shard data** |
| `kaggle/` | 93 | 12.5 MB | **generated** kernels + old runner snapshots |
| `parked/` | 290 | 17.9 MB | out of scope — archived prior projects |
| `scripts/` | 79 | 454 KB | gates, kernel generators, Kaggle write surfaces, 12 `_dbg_*` scratch files |
| `train/` | 10 | 74 KB | trainers, budget planner, dataset reader |
| `deltakeep/` | 15 | 52 KB | the "fresh core" package (§2) |
| `eval/` | 8 | 47 KB | eval harness (several paths stale) |
| `model/` | 5 | 39 KB | **the live model code** |
| `domain/` | 6 | 33 KB | DAPT / self-loop (legacy) |
| `docs/` | 4 | 31 KB | build report, ledger, phase budget/reasoning |
| `runs/` | 8 | 82 KB | `pipeline.log`, `ledger.jsonl` |
| `quant/` | 1 | 811 B | `ship.py` — a config stub, no logic |
| `rust-engine/` | 1 | 38 KB | `DESIGN.md` only — **no implementation** |

`data/v3/` holds the real corpus, and it is **structurally not gate-able as it stood**:
only per-source `meta-<source>.json` files, no `meta.json`.

---

## 2. TWO PARALLEL MODEL CODES

| | **Live path** | **Parallel "fresh core"** |
|---|---|---|
| Location | `model/`, `train/`, `data/`, `scripts/` | `deltakeep/core/`, `deltakeep/eval/` |
| What it is | the code **inlined into Kaggle kernels** and trained | a from-scratch reimplementation |
| Memory primitive | gated **delta rule** on recurrent state (`model/retention.py:1-7`) | **gradient step ON the state**, Titans-flavoured (`deltakeep/core/memory.py:1-15`) |
| Model class | `DeltaKeepHybrid` (`model/model.py:130`) | `DeltaKeep` (`deltakeep/core/model.py:114`) |
| Sizes | 96M default / 305M via `XAI_MODEL` | tiny ~5M / s ~30M / m ~120M |
| Consumers | Kaggle kernels, trainers, gates | **only** `deltakeep/eval/parity.py:16-17` |

**The fresh core is a closed island** ✅ — a repo-wide import grep finds `deltakeep.core`,
`DeltaKeep`, `DeltaMemory` referenced only at `deltakeep/eval/parity.py:16-17` and
`deltakeep/core/model.py:18`. No trainer, no eval script, no kernel generator, and no
Kaggle kernel touches it.

**The critical mechanical fact:** everything in `model/` is *copied text* at deploy time,
not an imported package. `scripts/build_train_kernels.py:561-569` and
`scripts/build_v3_kaggle.py:549-587` read the files and splice them into one
self-contained `kernel.py`.

> **A fix in `model/model.py` does not reach Kaggle until the kernel is regenerated.**
> `scripts/check_v3_kernel_gate.py:10-12` states this explicitly.

---

## 3. FINDING 1 — THE INSTRUCTIONS CORPUS LEAKS  🔴

### The measurement ✅

The corpus gate's C3 (no-leak) check, run for the first time against the real corpus:

```
instructions     leaks 3/40  [(eval tok 24675 -> train tok 359217),
                               (eval tok 22530 -> train tok 2677537),
                               (eval tok 32453 -> train tok 1555669)]
drills           leaks 0/40
fineweb          leaks 0/40
fineweb_topup    leaks 0/40
wikipedia        leaks 0/40
stories          leaks 0/40
```

Decoding the leaked windows gives Go, C++ and Java code. Searching the pairs file for
those slices:

| leaked window | occurrences in the pairs file |
|---|---|
| eval token 24675 | **8** |
| eval token 22530 | **4** |
| eval token 32453 | **4** |

**The same TASK appears 4–8 times — but not as the same PAIR.** (This distinction is
what the next section is about, and getting it wrong is what sent two broken fixes
downstream.)

### The real cause (three rounds of debugging) ✅

The first reading of this defect — *"the same pair appears 4–8 times"* — was **wrong**,
and two fixes built on it were also wrong. The complete account:

**1. The pairs are NOT exact duplicates.** All **49,178 of 49,178** pairs are unique
(text md5). So exact-pair dedup does nothing.

**2. The duplication is CROSS-SOURCE.** The same **task** appears in two of the three
source datasets. OpenHermes appends a `\nPLAINFORMAT` suffix to its prompts;
CodeAlpaca does not. The two copies of one task therefore differ by that suffix and
by how much trailing material each answer carries — and the shared answer body is a
long **contiguous** block:

```
eval pair 2900 <-> train pair 1038   259 matching 256-token windows
    prompt similarity 0.976, common prefix 241 chars
    eval  prompt tail: '\nPLAINFORMAT'
    train prompt tail: ''
eval pair 3950 <-> train pair 1106   503 matching windows
eval pair 6300 <-> train pair 1177     5 matching windows

whole-pair similarity: min 0.555 max 0.934 mean 0.831
```

**3. The 64-gram leak guard was PHASE-BLIND.** It samples gram starts at offsets
0, 8, 16, … in *each* candidate. Two copies of the same content that start at
different offsets put their sampled grams on different **phase grids**, so they share
almost no grams: the shared content was **invisible** to the guard even though it is
exactly what the byte-level detector finds.

MEASURED, on the real 49,178-pair file:

| fix | result |
|---|---|
| order-independent gram guard (compare against every train pair, not just those seen so far) | caught **2 of the 3** known leaks; **one still leaked** |
| exact-pair dedup | **does nothing** — all pairs are already unique |
| group by the **exact** prompt text | **still 3 of 40** eval windows leaked |
| group by a **NORMALISED** prompt key + a normalised completion-prefix key | **0 leaks**, exhaustively |

> **A hash-based near-duplicate detector built on fixed-offset shingles is phase-blind
> by construction.** Any detector for this job has to be phase-INDEPENDENT.

### The original mechanism ✅ (traced to the source lines)

`data/build_v3.py:808` — *"instructions: write directly (**no dedup needed, pairs are
distinct**)"*. **That assumption was never checked, and it is false.**

`data/build_v3.py:845-858` — the split:

```python
pos = i % stride
if pos == 0:   is_eval = True
elif pos == 1: continue      # SKIP the neighbour - prevents proximity leak
else:          is_eval = False
if is_eval:
    ov = overlap_frac(ids)
    if ov > 0.20:            # <-- compares against train_grams SO FAR
        n_instr_rejected += 1
        is_eval = False
if not is_eval:
    train_grams.update(grams(ids))
```

`overlap_frac` compares the candidate against `train_grams`, which at that moment holds
**only the train pairs seen so far**. A pair whose duplicate appears **later** in the
file was accepted into eval unguarded, and the later duplicate went to train. **Order
hides the duplicate.**

### Why the builder's own detector missed it ✅

`data/build_v3.py:978-995` (before the fix):

```python
fe.seek(max(0, ep.stat().st_size - 131_072))
tail = fe.read()
if tail and tail in blob:      # ONE contiguous run, the LAST 128 KB
    leak_found = True
```

A leak that is **scattered** through the shard is invisible to a test of one contiguous
tail. It wrote `leak_found: false` into every manifest.

### The impact

The `instructions` **eval** shard contains content that is also in the `instructions`
**train** shard (~7.5% of random 256-token windows). Any validation metric computed on
it is optimistic. The SFT arm (ARM 3) trains on the instructions shard and would have
been scored on a contaminated set.

### The fix ✅

`data/build_v3.py`, instructions phase:

1. **Pass 1** (text-only, no tokenization) collects the **normalised prompt key**
   (the `\nPLAINFORMAT`-style artifact stripped, whitespace collapsed, case folded)
   and a **normalised completion-prefix key**, and records which split each member of
   each group belongs to.
2. **Pass 2** (tokenize + write) puts the **whole group on the train side** if any
   member of it is a train member. Eval is the scarce resource, and a duplicated task
   must never appear on both sides of the split.

Validated on the real 49,178-pair file **before it was committed**:

```
PROBE 1  random 256-token sweep          : 0/40 leaks
PROBE 2  scattered-window sweep           : 0 leaks
PROBE 3  exhaustive window index          : 0 eval candidates share a
         (every eval window vs every train       256-token block with train
          window, exact, no sampling)
```

Cost: ~1% of the eval shard (85 eval candidates moved to train, 899 kept).

3. The corpus-level leak detector now probes **40 scattered windows** across the whole
   eval shard instead of one 128 KB tail, and **records how many windows it probed**
   (`leak_probe_windows`) so a stale manifest can be recognised.

`scripts/check_corpus.py` C3 is now a permanent independent check of the same property.

### DEFECT 11 — the manifest had no staleness marker ✅

Even with the fix, a dataset built by the **old** builder carries `leak_found: false` —
and the runner read that field and believed it. So:

* the new manifest records `leak_probe_windows` and `leak_detector`;
* `scripts/pipeline_runner.py` **REJECTS** any manifest with fewer than 20 probes:

  ```
  STALE MANIFEST: the build's leak detector probed 0 scattered windows
  (need >= 20) - this dataset was built by the weak detector, whose
  'leak_found: false' cannot be trusted. REBUILD.
  ```

This makes the rebuild **automatic**: the runner cannot be fooled by a stale manifest,
so the fix reaches Kaggle without anybody having to remember to rebuild.

### The lesson this defect is worth ✅

> **A fix that is not proved against the real artefact is not a fix.**

Three successive "fixes" were written, each plausible, each measured to still leak.
Only the fourth was validated on the real 49,178-pair file with an **exhaustive**
check before it was committed. Two of the three earlier versions would have shipped a
contaminated eval set — and the corpus gate would have said **PASS**, because the gate
reads the manifest and the manifest says `leak_found: false`.

That is the same shape as the project's first lesson, one level deeper:

> **A gate that reports success while the thing it guards is wrong is worse than no
> gate.** ... and a FIX that is not proved against the artefact is a gate that has
> never been tested.

---

## 4. FINDINGS 2–5 — THE GATES THAT COULD NOT SEE  🔴

### #3 — The corpus gate had never opened the real corpus ✅

`scripts/check_corpus.py:47-51` (before the fix):

```python
meta_path = dirpath / "meta.json"
if not meta_path.exists() or not tok_path.exists():
    R["gates"]["C1_files_present"] = False
    return R          # <-- returns HERE
```

`data/v3/` has `meta-drills.json`, `meta-fineweb.json`, `meta-instructions.json`,
`meta-stories.json`, `meta-wikipedia.json` — and **no `meta.json`**. So on the real
corpus the gate returned at line 51 and **C2 (digit-atom), C3 (no leak), C4 (duplicates),
C5/C6 (content markers), C7 (size), C8 (decode) and C9 (mix) never ran.** The only
directory it could open was `data/v3_smoke/` — 2.0 M tokens against a 1.2 B target.

**Fixed** ✅: `find_meta()` accepts `meta.json` **or** `meta-<source>.json`;
`check_all()` checks **every** manifest in the directory; the gate now evaluates
**10 gates** and reports them individually.

Two further defects in the same file:

- **C9 was blind to `fineweb_topup`** — the builder registers it as a 7th source, and
  on the real fineweb build it carries **287,999,498 of 480,000,136 tokens (60.0%)**.
  The gate computed fineweb's share against a denominator that included the top-up and
  never checked the top-up itself. `scripts/report_built_mix.py:93-94` and
  `scripts/report_meta.py:66-71` already merged it. **The builder, the gate and the two
  report tools used three different definitions of "source".** Fixed: the gate now
  merges `_topup` into its family, like the report tools.
- **C4 contradicted the builder** — the gate compared the *global* worst ratio against
  the *global* constant, ignoring the builder's per-source exemptions
  (`stories` is allowed 5% exact, not 1%). Fixed: the gate now uses the allowances the
  build was actually held to (`max_exact_ratio_allowed`, `max_near_ratio_allowed`) and
  fails on a non-empty `sources_over_exact_gate` / `sources_over_near_gate`.

### New gate C10 — the one the builder's PASS formula omits ✅

`data/build_v3.py:1038-1041` — the builder's PASS formula is `not leak_found and
total_train > 0 and total_eval > 0 and not over_exact and not over_near and
_code_share_ok`. **It compares nothing against the target.** The real manifests prove
it:

| manifest | tokens | target | ratio | builder's PASS |
|---|---:|---:|---:|---|
| fineweb | 480,000,136 | 480,000,000 | 100.0% | true |
| wikipedia | 12,000,536 | 120,000,000 | **10.0%** | true |
| stories | 12,000,204 | 120,000,000 | **10.0%** | true |
| drills | 27,070,325 | 180,000,000 | **15.0%** | true |
| instructions | 12,420,034 | 180,000,000 | **6.9%** | true |

`check_corpus.py` now has **C10_reached_target** (`tokens_total ≥ 0.9 × target`), and it
correctly **FAILS** for drills, instructions and stories. Those are *capacity* limits,
not bugs — but they must be visible, and the targets in `scripts/pipeline_runner.py`
must reflect the **measured** yield or the under-target gate blocks forever.

### #4 — The pipeline runner was stuck at 3/6 ✅

`scripts/pipeline_runner.py:280-299` (before the fix) re-pushed a failed corpus kernel
**only when no dataset existed at all**. On 2026-11-28 three corpora were in state
`ERROR` *with* stale datasets: the runner neither verified them nor re-pushed them.
The log sat at `state: corpus 3/6` indefinitely.

**Fixed** ✅: the ERROR branch now **verifies the dataset** and re-pushes when the
dataset is not usable, regardless of whether a dataset object exists. The re-push
budget (`MAX_REPUSH = 4`) is only consumed by a push that actually happened — a
`DEFERRED` push (Kaggle's 5-concurrent-session limit) is retried next cycle for free.

### #5 — The checkpoint dataset upload was unverified ✅

`scripts/build_train_kernels.py:546-551` (before the fix):

```python
r = subprocess.run([..., "datasets", "create", "-p", str(stage), ...])
log(f"DATASET_CREATE (checkpoint) rc {r.returncode}")
```

`kaggle datasets create` on an **existing** slug returns **rc=0 and does nothing** —
no error, no update, no warning. The slug is a fixed constant, so a re-run of ARM 1
would leave the **old** checkpoint on Kaggle while the log said everything was fine.
ARM 3 attaches that dataset **by slug**, so it would have trained on the **previous
model** with no error message anywhere.

**Fixed** ✅: the upload now asks whether the slug exists, uses `datasets version` when
it does, and then **polls `kaggle datasets files` every 20 s for up to 15 minutes**
until the on-Kaggle size of `latest.pt` matches the staged size. A mismatch raises
`SystemExit` with the two byte counts.

---

## 5. THE CONSENT GATE — FIVE BYPASSES, NOW CLOSED ✅

The project wrote a consent rule for itself: **writes to a family account (`acc1` /
`acc3` / `acc4`) require that owner's explicit agreement.** `scripts/kag.py:179-190`
enforces it. Five scripts defeated it by hardcoding the permission:

| Script | Before | After ✅ |
|---|---|---|
| `scripts/build_sft_kernel.py:461` | `permission=True` | `permission=a.i_have_permission` (new flag) |
| `scripts/restart_v3_kernel.py:56` | `permission=True` | `permission=PERMISSION` (from argv) |
| `scripts/push_training_arms.py:56` | hardcoded `"--i-have-permission"` | appended **only** if the operator passed it |
| `scripts/watch_training.py:164` | hardcoded `"--i-have-permission"` | appended **only** if the operator passed it — **an auto-relaunch is exactly the write nobody watches** |
| `scripts/_upload_one.py:54` | hardcoded `"--i-have-permission"` | appended **only** if the operator passed it |

`scripts/watch_and_fire.py` and `scripts/build_train_kernels.py` were already correct.

**Note on residual risk:** `push_training_arms.py`, `watch_training.py` and
`_upload_one.py` still *name* family accounts in their arm tables (the old plan).
The current plan puts **everything on `main`**, so the active pipeline never touches a
family account — but those three legacy scripts can, with the flag. Remapping them to
`main` is a one-line change each if you want it closed completely.

`scripts/upload_corpus_datasets.py` bypasses `kag.py` entirely (calls the `kaggle` CLI
directly, targets `acc1`/`acc3`/`acc4`, and points at `data/v3/<alias>_data` paths that
**do not exist**). It is superseded by `scripts/pipeline_runner.py` and should be
deleted or left alone.

---

## 6. THE DIGIT-COUNTER BUG — THE STATE NOW ✅

`str.isdigit()` is True for Unicode `No`-category characters (`¹`, `²`, `³`). In
ByteLevel their glyphs are the **Latin-1 rendering of UTF-8 continuation bytes**, so a
token containing no digits at all in the source text looks like a 2-digit token. That
false positive is what killed every corpus build with
`"DIGIT-ATOM VERIFY FAILED: 4 tokens ..."`.

**Every live site is now ASCII-only** (`c in "0123456789"`):

`data/build_v3.py:474` ✅ · `scripts/check_corpus.py:77` ✅ ·
`scripts/build_train_kernels.py:396` ✅ · `scripts/check_v3_kernel_gate.py:71` ✅ ·
`deltakeep/tokenizer.py:49/59/97/103/135` ✅ · `kaggle/v3-*/kernel.py:779` ✅ ·
`train/pretrain_v3.py:95` ✅ · all three generated arm kernels ✅.

**Correct-by-design** (single-character check, where ASCII and Unicode agree):
`model/seat.py:197` · `deltakeep/seat.py:167` · `deltakeep/tokenizer.py:59/103` ·
`scripts/build_train_kernels.py:352` · `kaggle/dk-pretrain-*/kernel.py:262`.

**Intentional (reproduces the bug to prove it exists):** `scripts/test_digit_atom_gate.py:53`.

**Stale copies that still carry the bug** ✅: `kaggle/v3-{drills,fineweb,python,stories,wikipedia}/build_v3.py:417`
— 5 generated-tree duplicates of `data/build_v3.py` from before the fix. The gate
(`scripts/check_v3_kernel_gate.py:72`) scans **only** `kernel.py` in each directory, and
`scripts/test_digit_atom_gate.py:74` scans only `data/`, so **neither covers them**.
`scripts/restart_v3_kernel.py:49-52` deletes them (which is why `kaggle/v3-instructions/`
is already clean) — the other five were never cleaned.

> **Consequence:** the gate says *"safe to push"* while a sibling file in the very same
> directory still carries the bug. Running `python kaggle/v3-fineweb/build_v3.py`
> executes the broken counter and can reject a correct tokenizer.

---

## 7. THE IMPORT-CLOSURE PROBLEM (the same class as df_lite) ◐

The live model module **cannot be imported from this repo**:

```python
# model/model.py:11-12
sys.path.insert(0, "X:/Ai/model")
from retention import Retention, RMSNorm, D_MODEL, MLP_HIDDEN
```

**`X:\Ai\model` does not exist** ✅ (the repo is at `X:\ai\Temp\deltakeep`).
It works only because the kernel generator strips both lines
(`scripts/build_train_kernels.py:568-569`) — and because `train/pretrain_v3.py:65-66`
inserts `ROOT/model` *first*, so `from retention import ...` resolves from there.
Anything that imports `model.model` without pre-inserting `ROOT/model` fails.

**~200 `X:/Ai` matches and 128 `sys.path.insert` sites across the tree.** Broken
non-generated files: `model/model.py` · `infer.py` · `eval/stream_probe.py` ·
`eval/fight.py` · `eval/niah.py` · `eval/probe_b3.py` · `model/check_real.py` ·
`domain/dapt.py` · `domain/selfloop.py` · `domain/probe_gen.py` · `domain/seed_records.py`.

**The irony worth stating plainly:** `scripts/check_train_kernel.py:79` gates the
*generated kernel* for Windows paths (`K4_no_windows_paths`), and the builder strips the
offending line out of `model/model.py` — but **the source keeps it**. The gate proves
the artefact is clean; the source is not.

`model/check_real.py` is the **G1/G2/G3 parity gate for the live model** (drift fp32,
drift bf16, cross-window carry, no-global-TxT, state-norm bound, grad-flow, throughput)
— **and it cannot run from this repo**, because it does `sys.path.insert(0, "X:/Ai/model")`
at line 12.

---

## 8. DEAD / DUPLICATE / SUPERSEDED CODE

### Never referenced from anywhere ✅
`rust-engine/DESIGN.md` (no `.rs`, no Cargo.toml) · `quant/ship.py` ·
`model/check.py` · `eval/o1_probe.py` · `eval/probe_b3.py` · `domain/probe_gen.py` ·
`domain/seed_records.py` · `train/train.py` (superseded by `pretrain_v3.py`) ·
`train/monitor.py` · `train/thermal.py` · `data/build.py` · `data/build_big.py` ·
`data/build_real.py` · `data/probe_mem.py` · `data/run_build_guard.py` ·
`kaggle/build_kernel.py` · `kaggle/v2big-runner/` (incl. a 55 KB `runner.py`) ·
`kaggle/dataset/` (a third copy of the model code) · `kaggle/canonical/`, `chain-ds/`,
`chain-refresh/`, `kaggle-test/` · `data/v3/instruction_pairs.jsonl` (73.6 MB, superseded
by the `.v3new.jsonl`) · `data/v3/fineweb.train.part000..014` (~750 MB of download chunks).

### Duplicated implementations ✅
Digit-atom tokenizer (`data/tokenizer_digit.py` ↔ `deltakeep/tokenizer.py`) · seat
module (`model/seat.py` ↔ `deltakeep/seat.py`) · budget planner (`train/budget.py` ↔
`deltakeep/budget.py`) · completion-only masking (`train/sft_masking.py` ↔
`deltakeep/masking.py`) · model code (`model/` ↔ `kaggle/dataset/` ↔
`kaggle/v2big-runner/log*/ai/model/`) · corpus builder (`data/build_v3.py` ↔ 5 stale
`kaggle/v3-*/build_v3.py`) · retention core (`model/retention.py` delta-rule ↔
`deltakeep/core/memory.py` **different maths**).

### Scratch files that should not be in a live tree ✅
`scripts/_dbg_bisect.py`, `_dbg_dataclass.py`, `_dbg_exec.py`, `_dbg_fields.py`,
`_dbg_guards.py`, `_dbg_instr_phase.py`, `_dbg_ns.py`, `_dbg_patch.py`, `_dbg_whole.py`,
`_dbg_wrap.py`, `_probe_instr.py`, `_convert_*.py` (4), `_upload_one.py`.

---

## 9. INVARIANTS

| Invariant | Enforced at | Rule |
|---|---|---|
| No token contains 2+ digits | `data/build_v3.py:474` · `check_corpus.py` C2 · `build_train_kernels.py:389-400` (G0d) · `check_v3_kernel_gate.py:70-77` | ASCII-only counter |
| The digit-atom gate can still fail | `check_v3_kernel_gate.py:74-77` · `test_digit_atom_gate.py:68-71` | `"DIGIT-ATOM VERIFY FAILED"` + `raise SystemExit` must be present |
| The tokenizer splitter was not weakened | `check_v3_kernel_gate.py:79-82` | `Split(Regex(r"\d"), behavior="isolated")` |
| Train / eval disjoint | `data/build_v3.py` leak check · `check_corpus.py` C3 | **now 40 scattered windows** (was: one 128 KB tail) |
| Exact-dup ≤ 1%, near-dup ≤ 8% | `check_corpus.py` C4 | the build's **own recorded allowances**, incl. the stories exemption |
| Corpus reached its target | **`check_corpus.py` C10 (new)** | `tokens_total ≥ 0.9 × target` |
| Drills and tool-drills present | `check_corpus.py` C5/C5b | marker hit count > 0 |
| Instruction code-share ≥ 35% | `data/build_v3.py:115`, enforced at `:1007-1009` | only when `mix.instructions > 0` |
| Effective batch = 32,768 tokens/step | `build_train_kernels.py:441` `assert` · `pretrain_v3.py:70` | exact |
| Seat kill-switch is a true zero | `build_train_kernels.py:414-427` (G0e) · `check_train_kernel.py:132` (K6) | `d == 0.0` exactly |
| Chunked prefill == full prefill | `deltakeep/eval/parity.py` T1–T3 · `eval/o1_parity.py` P1–P5 · `model/check_real.py` G1–G3 | ≤1e-5 |
| Analytic one-step == `DeltaMemory.step` | `deltakeep/eval/parity.py` T4 | ≤1e-6 |
| State math in fp32 | `model/retention.py:91`, `:145` | `autocast(enabled=False)` |
| Window = 512, vocab = 32,000 | `model/model.py:22-23` | — |
| Writes to a family account need consent | `scripts/kag.py:179-190` | `--i-have-permission` (5 bypasses now closed) |
| **An uploaded dataset is the data we staged** | `build_v3_kaggle.py` `UPLOAD_VERIFY` · **`build_train_kernels.py` `CKPT_UPLOAD_VERIFY` (new)** | on-Kaggle bytes == staged bytes |

---

## 10. TEST / GATE COVERAGE

| Script | Covers |
|---|---|
| `scripts/test_digit_atom_gate.py` | 4 sections; reproduced the Unicode bug as a negative control |
| `scripts/test_budget.py` · `test_instructions.py` | the other two `test_*` files |
| `scripts/check_v3_kernel_gate.py` | G2–G10 on a generated corpus kernel — **including `UPLOAD_VERIFY`** |
| `scripts/check_train_kernel.py` | K1–K12 on a generated arm kernel — **no upload-verification gate** (now closed in the builder itself) |
| `scripts/check_corpus.py` | C1–C10 — **had never run on the real corpus** (now it does) |
| `scripts/check_arm_linkage.py` · `check_dataset_slug.py` · `check_build_progress.py` · `check_dataset_upload.py` · `check_sft_mask.py` · `check_sft_data.py` · `check_budget_fits.py` · `check_isolated_targets.py` | the pipeline's per-stage checks |
| `scripts/pipeline_runner.py` | the end-to-end orchestrator, with `verify_dataset` (target, public, bytes, digit_atom, no leak, PASS) |

**There is no `pytest`/`unittest` suite and no CI config** ◐. The three `test_*.py`
files are standalone scripts.

### Behaviours with **no** gate ◐
- The **import closure** of the generated kernels (the df_lite failure mode has no
  analogue here — the kernels are single-file, but the *stale sibling* copies do).
- The **stale `kaggle/v3-*/build_v3.py` copies** — §6.
- `model/check_real.py` — the live model's parity gate — **cannot run** (§7).
- The per-source **exact-dup exemption** in `check_corpus.py` — now fixed, but it was
  silently disagreeing with the builder for the whole project.
- Any collective test runner.

---

## 11. WHAT TO DO NEXT (in order)

1. **Regenerate the corpus kernels** so the leak fix reaches Kaggle:
   ```
   cd X:\ai\Temp\deltakeep
   python scripts\build_v3_kaggle.py --source instructions --account karthikeyanv2k --target 180000000 --out kaggle\v3-instructions
   python scripts\check_v3_kernel_gate.py kaggle\v3-instructions
   ```
   …and the same for the other five sources, then restart `scripts/pipeline_runner.py`.
2. **Delete the five stale `kaggle/v3-*/build_v3.py` copies** (or teach
   `check_v3_kernel_gate.py` to scan them).
3. **Set the runner's corpus targets to the measured yields** — drills ≈ 27 M,
   instructions ≈ 12.4 M — or the under-target gate blocks forever. Keep the C10 gate:
   it is the thing that makes the shortfall visible.
4. Let the runner finish: corpus 6/6 → three pretrain arms → SFT.
5. **Paper + handover.** The corpus is small but the *method* is the asset.

---

*Generated 2026-11-28. Companion: `df_lite/CODEBASE_ANALYSIS.md`.*
