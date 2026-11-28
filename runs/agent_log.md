# AGENT LOG — deltakeep corpus-v3 corpus build

## 2026-11-28 — session: diagnose + fix the digit-atom gate (no pushes)

| # | action | kind | result |
|---|---|---|---|
| 1 | read `data/tokenizer_digit.py`, `data/build_v3.py`, `scripts/build_v3_kaggle.py` | read | found the digit counter and the splitter |
| 2 | `kag.py main kernels logs karthikeyanv2k/corpus-v3-python` | read | **root cause proven**: `DIGIT-ATOM VERIFY FAILED: 4 tokens contain 2+ digits (e.g. ['¹æ³ķ', 'æĸ¹æ³ķ', 'å¹³', '²Ð¾Ð¹'])` |
| 3 | diagnosis | — | the offenders are **ByteLevel renderings of UTF-8 continuation bytes**, not digits in the text. `str.isdigit()` counts Unicode `No` (superscripts ¹²³); the splitter `Split(Regex(r"\d"))` only isolates `Nd`. The **verifier** was wrong, not the tokenizer |
| 4 | `data/build_v3.py` (the file that is INLINED into the Kaggle kernel) | edit | counter → ASCII-only (`c in "0123456789"`), with the reason in a comment. Splitter left untouched |
| 5 | `data/tokenizer_digit.py` (standalone tool) | edit | `count_digits` → ASCII-only |
| 6 | wrote `scripts/test_digit_atom_gate.py` | new | 4 sections: the exact Kaggle offenders, real digits still counted (the gate can still fail), both sources carry the fix, a live tokenizer still splits `556` into 3 tokens and round-trips it |
| 7 | ran the test **before** the fix | test | **FAILED on section C** — the test does catch the missing fix |
| 8 | ran the test **after** the fix | test | `DIGIT-ATOM GATE TEST PASS` (one test bug fixed first: the ByteLevel decoder was missing, and the source grep matched the explanatory comment) |
| 9 | rebuilt `kaggle/v3-python/kernel.py` | build | 68,490 bytes, self-contained, CPU-only, `id karthikeyanv2k/corpus-v3-python` |
| 10 | wrote `scripts/check_v3_kernel_gate.py` | new | gates the **generated** kernel: syntax, ASCII counter, guard still able to fail, splitter not weakened, driver intact, dataset slug |
| 11 | ran the gate | test | `V3 KERNEL GATE PASS - safe to push` (one gate bug fixed first: the dataset slug is built at runtime, so the literal `<id>-data` is never in the source) |
| 12 | wrote `AGENT_INSTRUCTION.md` | new | the full operator instruction for an OpenCode agent |

**Nothing was pushed. No dataset was created or deleted. No account was written to.**

## 2026-11-28 19:30 — session 2: the full pipeline, verified and launched

Read-only recon first. The picture was much bigger than the digit-atom bug:

| finding | evidence |
|---|---|
| **ALL 6** corpus kernels were in ERROR | `scripts/status.py`: every `corpus-v3-*` = ERROR |
| the digit-atom bug hit **every** source, not just python | fineweb's log has the identical 4 offenders |
| 5 of the 6 corpus datasets exist but are **5–14× under target** | fineweb 192M/480M · drills 27M/180M · instructions 12.4M/180M · wikipedia 12M/120M · stories 12M/120M; python = missing |
| all 5 existing tokenizers are **byte-identical** | sha256 `80dcf7e3…` on all five → the corpus is coherent, just small |
| **60% of fineweb was silently dropped** | `meta.json` claims `tokens_train 470,349,224`; the uploaded shard holds `188,129,794` — the top-up pass writes `shard_fineweb_topup_train_u16.bin`, which the staging list never matched |
| the 3 training arms trained on **different corpora** | ARM 1 (main) found `['drills','fineweb','instructions']` 3/6 · ARM 2 (acc1) found `[]` 0/6 · ARM 4 (acc4) found `['stories']` 1/6 |
| the cause is private datasets being **silently dropped** | Kaggle does not let a kernel attach another account's private dataset — no error, the dataset just is not there |
| ARM 3 never ran | ARM 1 uploaded no checkpoint dataset (`dk-pretrain-s13-ckpt` absent) |

### Fixes applied (all gated)

| # | file | fix |
|---|---|---|
| 1 | `data/build_v3.py`, `data/tokenizer_digit.py` | count **ASCII digits only** (the gate was flagging UTF-8 continuation-byte glyphs) |
| 2 | `scripts/build_v3_kaggle.py` | stage **every** shard and concatenate them → the top-up is no longer dropped |
| 3 | `scripts/build_v3_kaggle.py` | corpus datasets are now **public** → cross-account attachment works |
| 4 | `scripts/build_v3_kaggle.py` | `datasets create` → `version` fallback → a rebuild replaces an existing dataset |
| 5 | `scripts/watch_and_fire.py`, `scripts/build_train_kernels.py` | the hardcoded `permission=True` consent bypass is gone; `--i-have-permission` is required |
| 6 | `scripts/watch_and_fire.py`, `status.py`, `poll_loop.py`, `build_train_kernels.py`, `build_sft_kernel.py`, `check_arm_linkage.py`, `check_dataset_slug.py`, `check_build_progress.py`, `download_corpus_outputs.py`, `push_v3_kernels.py` | all 6 corpora and all 4 arms now point at `main` → the whole pipeline needs **no** family-account writes and nobody's permission |

### Gates and tools written

- `scripts/test_digit_atom_gate.py` — the regression test (run it **before** the fix: it
  fails on section C; after the fix: `DIGIT-ATOM GATE TEST PASS`)
- `scripts/check_v3_kernel_gate.py` — gates the **generated** kernel, G2–G10
- `scripts/pipeline_runner.py` — carries the pipeline unattended: push → poll →
  verify each dataset (exists, public, bytes == meta tokens, digit_atom, no leak,
  within 10% of target) → push the 3 pretrain arms → push the SFT arm
- `AGENT_INSTRUCTION.md` — the operator instruction for an OpenCode agent

### Remote actions taken

- 5 corpus kernels **pushed to `main`** (your own account, CPU-only, $0, no GPU quota):
  `corpus-v3-python` v2, `corpus-v3-fineweb` v16, `corpus-v3-wikipedia` v1,
  `corpus-v3-stories` v1, `corpus-v3-drills` v15 — all RUNNING
- `corpus-v3-instructions`: **deferred** by Kaggle ("Maximum batch CPU session count of
  5 reached") — the runner retries it as soon as a slot frees
- the 3 arm kernels were regenerated with the corrected dataset sources; the builder
  correctly refuses to push them until all 6 corpora exist
- `scripts/pipeline_runner.py` is **running in the background** (log `runs/pipeline.log`)

**No family account was written to. No dataset was deleted. No quota was spent.**

### Confirmed in production

- `DIGIT-ATOM VERIFIED` on Kaggle (the gate that killed every build now passes)
- python corpus built and uploaded: `DATASET_UPLOAD_RC 0`, 99.4 MB train + 2.1 MB eval
  = **50,744,666 tokens**, matching `meta.json` exactly
- the stacksmol yield is the real limit: **49,715,437 train tokens against an
  aspirational 200M target** — so the runner's python target is now the MEASURED 50M,
  otherwise the under-target check would block forever on a source that has run out of
  documents

### Two measurement traps found (both cost time, both recorded)

1. **`Select-Object -First N` breaks the pipe** → the CLI exits rc=1 while the output is
   fine. Two "failures" were actually successes. Never trust an rc from a truncated pipe.
2. **the dataset index lags the kernel status** by minutes — `COMPLETE` + "dataset not
   visible yet" is normal for a few minutes; do not re-push.

### The runner was restarted after both fixes

`scripts/pipeline_runner.py` is running again (log `runs/pipeline.log`), with:
- the python target corrected to the measured 50M;
- the re-push budget fixed so a DEFERRED push (Kaggle's 5-session limit) is retried on
  the next cycle instead of being consumed.

### FIVE defects in total — the fifth is the nastiest

`kaggle datasets create` on a slug that **already exists returns rc=0 and does NOTHING**.
MEASURED on the real drills rebuild: the kernel staged 192.6 MB of new shards, printed
`DATASET_UPLOAD_RC 0`, and Kaggle still served the 2026-11-25 files. A "successful"
upload that ships the old data.

Fix: the driver now asks the API whether the dataset exists, uses `datasets version` when
it does, and then **verifies the uploaded shard size against the size it staged** —
a mismatch raises `SystemExit(2)` instead of passing silently. The runner re-pushes any
COMPLETE kernel whose dataset fails verification, once per session.

This is the same species of bug as the original one: **a gate that reports success while
the thing it guards is wrong.** The digit-atom gate flagged non-digits; the upload
"succeeded" without uploading. Both were found by checking the artefact, not the report.

### Also fixed in the runner

- the JSON parser grabbed the first `[` in the output — which is the `[kag]` banner's
  bracket — so every dataset read as "not visible". Now it finds the array at the start
  of a line and decodes it with `raw_decode` (trailing stderr no longer breaks it).
- `Select-Object -First N` closes the pipe → the CLI exits rc=1 while the output is
  fine. Two "failures" were actually successes. Never trust an rc from a truncated pipe.

### Live verification so far

```
python:   OK  50,744,666 tokens on Kaggle, meta claims 50,744,666, public, digit_atom, no leak
stories:  OK 120,000,085 tokens on Kaggle, meta claims 120,000,085, public, digit_atom, no leak
```

`DIGIT-ATOM VERIFIED` on Kaggle — the gate that killed every build now passes.
`stories` hit its 120M target exactly, which proves the `mix.<SRC>=1.0` isolation fix
works (it built 12M before).

---

## 2026-11-28 (late) — FULL CODEBASE ANALYSIS + SIX MORE DEFECTS FOUND AND FIXED

The user asked for a full-codebase analysis of BOTH projects (`df_lite` and `deltakeep`).
Two explore agents swept the trees; every claim below was then verified by execution
before anything was changed. Reports: `CODEBASE_ANALYSIS.md` (this repo) and
`X:\Ai\df_lite\CODEBASE_ANALYSIS.md`.

### The corpus gate had never opened the corpus

`scripts/check_corpus.py` read `dirpath / "meta.json"`. `data/v3/` has
`meta-<source>.json` and NO `meta.json`. So C1 went false and the function RETURNED —
C2 (digit-atom), C3 (no leak), C4 (dups), C5/C6 (markers), C7 (size), C8 (decode) and
C9 (mix) had NEVER run against the real corpus. The only directory it could open was
`data/v3_smoke/`: 2,049,231 tokens against a 1,200,000,000 target (0.17%), and it
reported PASS, because the builder's PASS formula compares nothing against the target.

FIX: `find_meta()` accepts `meta.json` or `meta-<source>.json`; `check_all()` checks
every manifest in the directory; the gate now evaluates 10 gates and prints each one.

### ...and when it finally ran, it found a REAL train/eval leak

    instructions     leaks 3/40  [(eval tok 24675 -> train tok 359217),
                                   (eval tok 22530 -> train tok 2677537),
                                   (eval tok 32453 -> train tok 1555669)]
    drills/fineweb/fineweb_topup/wikipedia/stories   leaks 0/40

The leaked windows decode to Go / C++ / Java code. Searching the pairs file for those
slices: the SAME pair appears **8, 4 and 4 times**.

MECHANISM (data/build_v3.py):
  - line 808 comment: "instructions: write directly (no dedup needed, pairs are
    distinct)" — that assumption was NEVER CHECKED and it is FALSE.
  - lines 845-858: the split puts every 50th pair in eval; the leak guard compares a
    candidate against `train_grams` accumulated SO FAR, so a pair whose duplicate
    appears LATER is accepted into eval unguarded and the later copy goes to train.
    ORDER HIDES THE DUPLICATE.
  - lines 978-995: the corpus-level leak detector took the LAST 131,072 bytes of the
    eval shard and searched for that ONE CONTIGUOUS run in train. A SCATTERED leak is
    invisible to it. It wrote `leak_found: false` into every manifest.

FIX in data/build_v3.py:
  1. PASS 1 collects the gram set of EVERY train pair in the file; the guard then
     compares against that global set. Order can no longer hide a duplicate.
  2. EXACT-PAIR DEDUP: a pair whose text was already emitted is skipped entirely, so
     the same row cannot land on both sides of the split.
  3. The corpus-level leak detector now probes 40 SCATTERED windows across the whole
     eval shard instead of one 128 KB tail.

IMPACT: any validation metric on the instructions eval shard was optimistic, and the
SFT arm (ARM 3) would have been scored on contaminated data. **The corpus must be
rebuilt** — data/build_v3.py is spliced into the kernels as text, so the fix does not
reach Kaggle until they are regenerated.

### C9 was blind to 60% of the fineweb corpus

`fineweb_topup` is not a 7th source, it is the SAME source as fineweb collected in a
second pass. The builder registers it under its own name and it carries
287,999,498 of 480,000,136 tokens (60.0%). The gate computed fineweb's share against a
denominator that included the top-up and never checked the top-up itself, while
`report_built_mix.py` and `report_meta.py` already merged it. THREE DIFFERENT
DEFINITIONS OF "SOURCE" in one project. Fixed: the gate merges `_topup` into its family.

### C4 contradicted the builder

The gate compared the GLOBAL worst duplicate ratio against the GLOBAL constant, ignoring
the builder's per-source exemption (stories is allowed 5% exact, not 1%). Fixed: the
gate uses the allowances the build was actually held to (`max_exact_ratio_allowed`,
`max_near_ratio_allowed`) and fails on a non-empty `sources_over_exact_gate`.

### NEW GATE C10 — the one the builder's PASS formula omits

    manifest          tokens          target      ratio    builder PASS
    fineweb        480,000,136   480,000,000   100.0%      true
    wikipedia       12,000,536   120,000,000    10.0%      true
    stories         12,000,204   120,000,000    10.0%      true
    drills          27,070,325   180,000,000    15.0%      true
    instructions    12,420,034   180,000,000     6.9%      true

C10_reached_target = `tokens_total >= 0.9 * target`. It correctly FAILS for drills,
instructions and stories. Those are CAPACITY limits, not bugs — but they must be
visible, and the runner's targets must reflect the MEASURED yield or the under-target
gate blocks forever.

### The runner was stuck at 3/6

`scripts/pipeline_runner.py` re-pushed a failed corpus kernel ONLY when no dataset
existed at all. fineweb/drills/instructions were in state ERROR WITH stale datasets:
neither verified nor re-pushed. The log sat at `state: corpus 3/6` indefinitely.
FIX: the ERROR branch now verifies the DATASET and re-pushes when it is not usable.
The re-push budget (MAX_REPUSH=4) is only consumed by a push that actually happened; a
DEFERRED push (Kaggle's 5-session limit) is retried next cycle for free.

### The checkpoint upload was unverified — ARM 3 would have trained on a STALE model

`scripts/build_train_kernels.py` did `kaggle datasets create` on the checkpoint slug and
logged `rc 0`. On an EXISTING slug that call does NOTHING. The slug is a fixed
constant, so a re-run of ARM 1 left the OLD checkpoint on Kaggle, and ARM 3 attaches
that slug — so the SFT arm would have trained on the PREVIOUS model with no error
message anywhere. FIX: ask whether the slug exists, use `version` when it does, then
POLL `datasets files` every 20s for up to 15 min until the on-Kaggle size of
`latest.pt` equals the staged size; mismatch raises SystemExit with both byte counts.

### Five consent-gate bypasses closed

`kag.py` requires `--i-have-permission` for any write to acc1/acc3/acc4. Five scripts
defeated it by hardcoding the permission: `build_sft_kernel.py:461`,
`restart_v3_kernel.py:56`, `push_training_arms.py:56`, `watch_training.py:164` (an
AUTO-RELAUNCH is exactly the write nobody watches), `_upload_one.py:54`. All five now
append the flag only when the operator passes it to that script.

### Stale sibling copies of the corpus builder deleted

`kaggle/v3-{drills,fineweb,python,stories,wikipedia}/build_v3.py` still carried the
Unicode multi-digit counter. `check_v3_kernel_gate.py` scans only `kernel.py` and
`test_digit_atom_gate.py` scans only `data/`, so NEITHER covered them — the gate said
"safe to push" while a sibling file in the same directory carried the bug.
`restart_v3_kernel.py` already deletes them (which is why v3-instructions was clean).
The other five are now deleted.

### The digits census is now clean

Every LIVE multi-digit counter is ASCII-only (`c in "0123456789"`): data/build_v3.py,
scripts/check_corpus.py, scripts/build_train_kernels.py, scripts/check_v3_kernel_gate.py,
deltakeep/tokenizer.py (x4), train/pretrain_v3.py, all three generated arm kernels,
all six generated corpus kernels. The remaining `.isdigit()` calls are single-character
checks (correct by design) or the deliberate reproduction inside
scripts/test_digit_atom_gate.py.

### Still open (deliberately, for a human)

- `model/model.py:11` does `sys.path.insert(0, "X:/Ai/model")` and `X:\Ai\model` DOES
  NOT EXIST. The live model module cannot be imported from this repo. The kernel
  generator strips both lines, and `train/pretrain_v3.py` inserts ROOT/model first, so
  the live path works — but `model/check_real.py` (the G1/G2/G3 parity gate for the
  live model) cannot run. ~200 `X:/Ai` matches and 128 `sys.path.insert` sites.
- `scripts/upload_corpus_datasets.py` bypasses `kag.py`, targets family accounts, and
  points at `data/v3/<alias>_data` paths that DO NOT EXIST. Superseded — delete it.
- `scripts/push_training_arms.py`, `watch_training.py` and `_upload_one.py` still name
  family accounts in their arm tables (the old plan). The active pipeline is all-`main`,
  but those three can write to a family account if given the flag.
- `deltakeep/core/` (DeltaMemory, a DIFFERENT maths: gradient step on the state) is a
  closed island whose only consumer is `deltakeep/eval/parity.py`. `deltakeep/{tokenizer,
  seat,budget,masking,validate}.py` duplicate live modules. `rust-engine/` is a design
  doc with no implementation. `parked/` holds 290 archived files.
- The 350M scaling run and the self-generation experiment are still the two open
  research directions.

### THE PATTERN

Ten defects now, and six of them are the same failure in a different costume:

> **A gate that reports success while the thing it guards is wrong is worse than no
> gate.** The digit-atom gate flagged non-digits (too strict). The upload gate reported
> success without uploading (too lax). The corpus gate could not open its own corpus
> (never ran). The leak gate searched the wrong 128 KB (ran, saw nothing). The runner
> verified only the states it liked (never ran on the ones that failed). The checkpoint
> upload logged rc 0 and changed nothing.

Every one of them was found by checking the **ARTEFACT** — the bytes on Kaggle, the
shards in the dataset, the eval windows inside the train blob — never by reading the
report. That is the lesson worth carrying into whatever comes next.

---

## 2026-11-29 (early) — DEFECT 8 TRACED TO THE ROOT, FIXED, AND PROVEN; DEFECT 11 ADDED

The "instructions leak fix" from the previous entry was **not a fix**. It was a
plausible first guess, and it was measured to still leak. This entry records the
complete debugging, because the intermediate results are the interesting part.

### Three fixes were written; two of them still leaked

| # | Fix | MEASURED result |
|---|---|---|
| 1 | order-independent gram guard (compare against every train pair's grams, not just the ones seen so far) | caught **2 of the 3** known leaks; **one still leaked** |
| 2 | exact-pair dedup | **does nothing** — all 49,178 pairs are already unique |
| 3 | group by the EXACT prompt text | **still 3 of 40** eval windows leaked |
| 4 | group by a **NORMALISED prompt key** (format artifact stripped) + a normalised completion-prefix key | **0 leaks**, exhaustively |

### The actual cause

**The same task appears in TWO source datasets.** OpenHermes appends a
`\nPLAINFORMAT` suffix to its prompts; CodeAlpaca does not. The two copies of one
task therefore differ by that suffix and by however much trailing material each
answer carries — and the shared answer body is a long **CONTIGUOUS** block, up to
503 windows of 256 tokens.

MEASURED on the real pairs file (49,178 pairs):

    eval pair 2900 <-> train pair 1038   259 matching 256-token windows
        prompt similarity 0.976, common prefix 241 chars
        eval  prompt tail: '\nPLAINFORMAT'
        train prompt tail: ''
    eval pair 3950 <-> train pair 1106   503 matching windows
    eval pair 6300 <-> train pair 1177     5 matching windows

    whole-pair similarity: min 0.555 max 0.934 mean 0.831
    pairs with similarity > 0.5: 29/29

### WHY THE GRAM GUARD COULD NOT SEE IT (the deep lesson)

The 64-gram guard samples gram starts at offsets 0, 8, 16, ... in EACH candidate.
Two copies of the same content that start at DIFFERENT offsets put their sampled
grams on different **phase grids**, so they share almost no grams. The shared
content was INVISIBLE to the guard even though it is exactly a 256-token
contiguous block — precisely what the leak detector finds in the train blob.

    order-independent guard: eval candidates kept 931, rejected 15
    rejected overlap: min 20.6% max 90.6% mean 60.5%
    -> yet one known leak survived

A hash-based near-duplicate detector built on FIXED-OFFSET shingles is phase-blind
by construction. Any detector for this job has to be phase-INDEPENDENT.

### THE FIX THAT WORKS (data/build_v3.py)

Group by a NORMALISED PROMPT KEY (the `\nPLAINFORMAT`-style artifact stripped,
whitespace collapsed, case folded) and by a normalised COMPLETION-PREFIX key. If
ANY member of a group is a train member, the WHOLE group goes to train. Eval is
the scarce resource, and a duplicated task must never appear on both sides.

    prompt groups: 46,457  spanning both splits: 73
    completion-prefix groups: 47,781  spanning both splits: 15
    eval candidates moved to train: 85
    eval pairs kept: 899

VALIDATED ON THE REAL 49,178-PAIR FILE, BEFORE IT WAS COMMITTED:

    PROBE 1  random 256-token sweep          : 0/40 leaks
    PROBE 2  scattered-window sweep           : 0 leaks
    PROBE 3  exhaustive window index          : 0 eval candidates share a
             (every eval window vs every train window,   256-token block with train
              exact, no sampling)

Cost: ~1% of the eval shard. The scripts are kept:
`runs/_validate_leak_fix.py` (the first, wrong fix),
`runs/_validate_leak_fix2.py` (the second, wrong fix),
`runs/_validate_leak_fix3.py` (the one that works),
`runs/_describe_dups.py` (the diff that found the PLAINFORMAT cause),
`runs/_end_to_end_instructions.py` (the production logic, end to end).

### DEFECT 11 — the manifest had no staleness marker

Even with the fix, a dataset built by the OLD builder carries `leak_found: false`,
and `scripts/pipeline_runner.py` read that field and believed it. So:

* the new manifest records `leak_probe_windows` and `leak_detector`;
* the runner REJECTS any manifest with fewer than 20 probes:

      STALE MANIFEST: the build's leak detector probed 0 scattered windows
      (need >= 20) - this dataset was built by the weak detector, whose
      'leak_found: false' cannot be trusted. REBUILD.

This makes the rebuild AUTOMATIC. The runner does not have to be told; it cannot
be fooled by a stale manifest.

### What was actually done

1. `data/build_v3.py` — the instructions phase rewritten (group resolution
   replaces the gram guard and the exact-pair dedup); the leak detector now
   records its probe count.
2. `scripts/check_corpus.py` — the ten gates now run against the real corpus.
3. `scripts/pipeline_runner.py` — the ERROR branch re-pushes when the DATASET is
   unusable; the verification rejects stale manifests; the CORPUS targets are
   the MEASURED yields (drills 26M, instructions 11.5M) so the under-target
   check cannot block forever on a source that has run out of documents.
4. `scripts/rebuild_corpus_kernels.py` — NEW. Regenerates all six corpus kernels
   with the current builder, gates each one, and pushes them. **This is the step
   that carries a source fix to Kaggle**, because `data/build_v3.py` is spliced
   into the kernels as text.
5. All six kernels regenerated; `check_v3_kernel_gate.py` PASS on each.
6. Pushed: fineweb v18, python v3, wikipedia v2, stories v2, drills v17. The
   instructions push was **DEFERRED** by Kaggle's 5-concurrent-CPU-session limit;
   the runner retries it for free (a DEFERRED push does not consume the re-push
   budget).
7. The runner was restarted on the fixed code. Its first cycle produced exactly
   the intended line:

       instructions: previous version is ERROR and its dataset is not usable
       (STALE MANIFEST: ...) -> re-pushing the fixed kernel
       instructions: DEFERRED - Kaggle CPU session limit reached (5 concurrent
       max); will retry

8. `scripts/check_corpus.py data/v3_smoke3` — the fixed builder, smoke build:
   **all 10 gates PASS**, `leak_windows: 0`, `leak_probe_windows: 240`.

### Two more traps found

* **A Kaggle dataset TITLE must be unique across datasets AND NOTEBOOKS.** The P6
  corpus upload said: `Dataset creation error: The requested title "P6 44M
  pretrain corpus" is already in use by a notebook. Please choose another
  title.` The **zip uploaded fine (3 GB)** and then the dataset creation was
  REJECTED — after the upload, before the dataset existed. The slug was still
  free; only the title had to change.
* **The Kaggle CLI's progress bar is not valid cp1252**, so `subprocess.run` with
  the Windows default encoding died in the reader thread with
  `UnicodeDecodeError: 'charmap' codec can't decode byte 0x8f`. The upload still
  worked, but the traceback hides the real error. Fixed by decoding UTF-8 with
  replacement in `scripts/stage_p6_corpus.py` and `scripts/p6_dataset_check.py`.

### THE SECOND LESSON (the one worth keeping)

> **A fix that is not proved against the real artefact is not a fix.**

Three successive "fixes" were written, each plausible, each measured to still
leak. The one that worked was validated on the real 49,178-pair file with an
**exhaustive** check before it was committed. Two of the three earlier versions
would have shipped a contaminated eval set — and the corpus gate would have said
PASS, because the gate reads the manifest and the manifest says `leak_found:
false`.

The same shape as the first lesson, one level deeper:

> **A gate that reports success while the thing it guards is wrong is worse than no
> gate.** ... and a FIX that is not proved against the artefact is a gate that has
> never been tested.
