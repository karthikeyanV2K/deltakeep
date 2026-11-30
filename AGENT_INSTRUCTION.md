# AGENT INSTRUCTION — deltakeep corpus-v3: monitor, verify, finish the pipeline

**Copy everything below the line into the agent chat. Nothing else is needed.**

---

You are the **operator agent** for the `deltakeep` corpus-v3 pipeline on Kaggle.
WORKDIR: `X:\ai\Temp\deltakeep` — run every command from there.
Python: `python` (3.14, has `tokenizers` 0.22.1). Use `py -3.13` only if a script demands it.

## STATE YOU ARE INHERITING (verified — do not redo it)

**TWELVE** defects were found and fixed locally. All are proven by gates that pass.

> **A THIRTEENTH was found on 2026-11-29 late evening — DEFECT 13, "the corpus
> datasets were never public" — and it is written up at the end of this file.
> Read that section before you trust anything that says "public".**

| # | defect | evidence | fix | gate |
|---|---|---|---|---|
| 1 | the digit-atom gate flagged **non-digits** | Kaggle log: `DIGIT-ATOM VERIFY FAILED: 4 tokens contain 2+ digits (e.g. ['¹æ³ķ', 'æĸ¹æ³ķ', 'å¹³', '²Ð¾Ð¹'])` — every glyph is a ByteLevel rendering of a UTF-8 **continuation byte**, not a digit in the text. `str.isdigit()` counts Unicode `No` (superscripts ¹²³); the splitter `Split(Regex(r"\d"))` only isolates `Nd` | count **ASCII digits only** in `data/build_v3.py` + `data/tokenizer_digit.py`. The splitter is correct and was NOT touched | `scripts/test_digit_atom_gate.py` → `DIGIT-ATOM GATE TEST PASS` |
| 2 | **60% of the fineweb corpus was silently dropped** | the dataset's `meta.json` claims `tokens_train 470,349,224` but the uploaded shard held only `188,129,794` — the top-up pass writes `shard_fineweb_topup_train_u16.bin`, which the staging list never matched | stage **every** shard and concatenate them into the two names the training kernel knows | `scripts/check_v3_kernel_gate.py` G8 |
| 3 | private datasets are **silently not attached** across accounts | the real training arms: ARM 1 (main) found `['drills','fineweb','instructions']` = 3/6; ARM 2 (acc1) found `[]` = 0/6; ARM 4 (acc4) found `['stories']` = 1/6 — **they trained on different corpora, so the comparison was meaningless** | corpus datasets are now **public** (`"isPrivate": False`) and all six now live on `main` | `check_v3_kernel_gate.py` G9 |
| 4 | `datasets create` fails on an existing slug | 5 of the 6 datasets already exist, so a rebuild would have produced nothing | the driver tries `create`, then `version`, then `version` without `--dir-mode` | `check_v3_kernel_gate.py` G10 |
| 5 | **`datasets create` on an existing slug returns rc=0 and does NOTHING** | MEASURED on the real drills rebuild: the kernel staged 192.6 MB of new shards, printed `DATASET_UPLOAD_RC 0`, and Kaggle still served the 2026-11-25 files. A "successful" upload that ships the OLD data | the driver asks whether the dataset exists, uses `version` if it does, and then **verifies the uploaded shard size against the size it staged**; a mismatch raises `SystemExit(2)` | `check_v3_kernel_gate.py` G10 |

**Also fixed:** `scripts/watch_and_fire.py` and `scripts/build_train_kernels.py` hardcoded
`permission=True`, which would have pushed to the family accounts **without owner
consent**. Both now require an explicit `--i-have-permission`, and everything runs on
`main` anyway.

**Defects 6–12 in one line each:**

| # | defect | the evidence | the fix | the gate |
|---|---|---|---|---|
| 6 | the **64-gram leak guard was phase-blind** | two copies of the same content at different offsets land on different fixed-offset sampling grids and share almost no grams | group by a **normalised prompt key** + a normalised completion-prefix key; the whole group goes to train | `runs/_validate_leak_fix3.py` → 0 leaks, exhaustively |
| 7 | the **corpus gate could not open its own corpus** | it read `meta.json`; the corpus has `meta-<source>.json`, so it returned before running any gate | the gate resolves the real filename | `scripts/check_corpus.py` C1–C9 |
| 8 | the **instructions corpus really leaked** | 3 of 40 eval windows appeared verbatim in train | normalised-key grouping; validated exhaustively on the real 49,178-pair file | `runs/_validate_leak_fix3.py` |
| 9 | the **checkpoint upload was unverified** | `datasets create` on the checkpoint slug returns rc=0 and does nothing | `version` + a poll that compares on-Kaggle bytes to staged bytes | `check_v3_kernel_gate.py` G10 |
| 10 | the **runner could not get past 3/6** | a kernel in ERROR with a stale dataset was neither verified nor re-pushed | the ERROR branch verifies and re-pushes | `scripts/pipeline_runner.py` |
| 11 | the **manifest had no staleness marker** | a dataset built by the weak detector carried `leak_found: false` and the runner believed it | `leak_probe_windows` + the runner **rejects** a manifest with `< 20` probes | `scripts/pipeline_runner.py` |
| 12 | the **instructions target was unreachable** | a 180M target produced 12.42M tokens and an 11.5M target produced only 7.26M — the yield **fell** when the target fell. Plus a 12% raw-vs-written gap between the collection's estimate and the shards | redistribute the unspent budget to the sources that still have data; count the budget in **written** tokens via the real `fit_pair` | `runs/_validate_instruction_budget_fix.py` → 9 checks PASS |

> **Defect 12 changed the instructions kernel's source**, so
> `kaggle/v3-instructions/` is STALE until `scripts/rebuild_corpus_kernels.py` is run
> again. The rebuild is what carries `data/instructions.py` and `data/build_v3.py` to
> Kaggle — editing the source does nothing on Kaggle until the kernel is regenerated.

**Nothing is running on the laptop.** The pipeline runs on Kaggle: 5 corpus kernels are
RUNNING on `main` (CPU-only, $0, no GPU quota touched), the 6th (`instructions`) was
refused by Kaggle's "Maximum batch CPU session count of 5 reached" and is queued for
retry. `scripts/pipeline_runner.py` is running in the background and will push it, verify
each dataset, then push the three training arms and finally the SFT arm.

> ## ⛔ STOP — READ THIS BEFORE RUNNING ANYTHING (updated 2026-11-30)
>
> **The pretraining arms DIVERGED, and the learning rate is NOT the fix.**
> All three arms at LR 3e-4 diverged. The full **5,444-step re-run at LR 3e-5
> diverged too** — the divergence guard G0l fired at **step 1530** and
> deliberately published **no checkpoint**. The earlier claim that "3e-5 trains
> cleanly" came from an **800-step probe that was ~1.9× too short** to reach
> the failure it was meant to exclude; the full run falsified it.
>
> **Consequences for anyone following this instruction:**
>
> 1. **Do NOT launch the three training arms.** The watcher correctly refused to
>    advance, so no quota was spent on arms 2 and 4. Do not restart it.
> 2. **Do NOT record 3e-5 as a fix.** A lower learning rate **delays** the
>    onset (the minimum moves from step 130 to step 570) and **does not remove
>    it**.
> 3. **Do NOT spend quota on another learning-rate sweep**, and do **not**
>    trust the two-point 3e-6 extrapolation. It is explicitly marked
>    unverified in `docs/PRETRAIN_DIVERGENCE.md` §3.2, and it is exactly the
>    reasoning that produced the previous wrong answer.
> 4. **The mechanism is still open.** Three candidate causes have been
>    *measured and ruled out*: the corpus (independently verified), the
>    optimizer's step size (the Adam update ratio is bounded and shrinking,
>    and one real optimizer step still improves held-out loss), and the
>    retention state's explosion (measured: max ‖S‖ = 19.5 against a bound of
>    200 — closed as a negative result).
> 5. **The next step is free.** The probes in `runs/` are **read-only**
>    and cost **0 GPU-hours**:
>    `_diag_dk_onset.py`, `_diag_dk_census.py`, `_diag_dk_state.py`,
>    `_diag_dk_drift2.py` (the CORRECTED geometry probe),
>    `_diag_dk_tie_check.py` and `_diag_dk_names.py` (the two checks that
>    found the measurement defects), `_diag_dk_window.py` (reconstructs the
>    trainer's exact data window), `_diag_dk_nextstep.py` (the trainer's
>    exact next step). They are also **the only probes you may trust for
>    diagnostics**: the local `data/v3` corpus has **drifted** from the
>    published one (a different tokenizer), so any probe reading `data/v3`
>    is measuring the wrong function. Use `runs/corpus_real/`.
>
>    ⚠ `runs/_diag_dk_drift.py` is the **DEFECTIVE v1** and is kept only for
>    provenance. Do not use its conclusions; use `_diag_dk_drift2.py`.
>
> 6. **GATES: run these before you believe ANY probe's numbers.**
>    **The front door is one command:**
>    ```
>    python runs\verify_all.py
>    ```
>    It runs everything below and prints one table with one verdict. It is
>    read-only. It has its own proof that it can report a failure
>    (`python runs\verify_all.py --self-test`).
>
>    The individual gates it runs:
>    - `python runs\_diag_dk_paramspace_check.py` — 8 checks on the parameter
>      space (121 unique parameters, 129 checkpoint keys, the tied head).
>    - `python runs\_diag_dk_drift2_selftest.py` — 11 checks on the corrected
>      probe's pure functions, including the sign of the central difference.
>    - `python runs\_render_drift2_table.py --check` — does the write-up still
>      match its artefact? (The renderer is the only thing that writes those
>      tables; never type a number into them.)
>    - `python runs\_verify_drift2_claims.py` — an independent check that every
>      number in the write-up is in the artefact.
>    - `python runs\_verify_machine_limits.py` — 18 checks that
>      `docs/MACHINE_LIMITS.md` matches the artefacts it describes.
>    - `python runs\_verify_nextstep_claims.py` — an independent second reading
>      of the next-step probe's numbers, and its V6 cross-artefact gate.
>
>    These are not decoration. The corrected probe had **two more defects of
>    its own** after the first three were fixed, both found only when it was
>    run **in full** rather than in its short mode, and the record's own
>    verifier then found a sixth (an artefact field that was initialised and
>    never filled).
>
>    **The next-step probe (`runs/_diag_dk_nextstep.py`) is the current
>    experiment.** It reconstructs the trainer's **exact** next optimiser
>    step and measures the held-out loss before and after. Its
>    interpretation was **registered before the arms ran**
>    (`docs/PRETRAIN_DIVERGENCE.md` §3.6, cases A–D) and is computed by the
>    renderer, not typed. Three gates protect it: V1a (two independent
>    reconstructions of the data windows must agree exactly), V1b (the replay
>    must reproduce the checkpoint's own embedded loss) and **V6 (the
>    comparison arm must reproduce the OTHER probe's census arm — if it
>    cannot, nothing the probe says may be believed).**
>
>    ⚠ **Defect 8 — already found and fixed, but you must not undo it.**
>    PyTorch's `Optimizer.load_state_dict` keeps the saved state **tensors
>    by reference**, and `opt.step()` updates `exp_avg`/`exp_avg_sq` **in
>    place**. So loading the same checkpoint's optimiser state into several
>    arms makes them **share** one momentum, and an arm that zeroes the
>    momentum destroys it for the arm after it. **Always
>    `copy.deepcopy` the saved state before `load_state_dict`.** The proof
>    is `runs/_diag_dk_optstate_alias.py`; the regression gate is
>    `runs/_diag_dk_v5_repro_check.py` (artefact
>    `runs/dk_defect8_fix_check.json`), and `python runs\verify_all.py`
>    requires it to pass.
>
>    ⚠ **Defect 9** — a gradient must be computed at the state it claims to
>    describe. Reload the base state before **every** gradient, or you will
>    measure the gradient at the previous arm's stepped weights.
>
>    **BEFORE you run any probe on this laptop, read
>    `docs/MACHINE_LIMITS.md`.** Two probes died on 2026-11-30 because they
>    ran at the same time: one 8-sequence forward+backward costs **18.0 GB of
>    commit charge**, and the machine's commit limit is **41.16 GB**. The
>    benchmark that measures this is `python runs\_bench_nextstep_cost.py`,
>    and it **refuses to run** without 8 GB of headroom.
>
> **Read `docs/PRETRAIN_DIVERGENCE.md` first.** It carries the original claim,
> the measurement that falsified it, and the correction, side by side.

## HARD RULES — never break these

1. **$0. No local GPU.** Local CPU work only, max 2 threads, never saturate the machine.
2. **READ on any account is always allowed. WRITES** (push / create / delete / update) to
   `acc1` (family-acc1), `acc3` (family-acc3), `acc4` (family-acc4)
   require **that owner's explicit consent** AND `--i-have-permission`.
   `main` (karthikeyanv2k) is unrestricted. **Consent is not granted by default.**
   The current pipeline needs **no** family-account writes at all — keep it that way.
3. **Never use `KAGGLE_CONFIG_DIR`.** The CLI ignores it and silently authenticates as the
   default account. Use `python scripts\kag.py <alias> <args>` — it sets `KAGGLE_API_TOKEN`
   per command. The `kaggle` console script is not on PATH; `python -m kaggle` is.
4. **Do not re-push anything the runner is already handling** (the 6 corpus kernels and
   the 4 arms). A duplicate push creates a Kaggle version and burns the account's
   allowance for nothing.
5. **Do not touch anything in `data/`** — the fixes are in and gated. If a gate says a
   fix is missing, report it; do not improvise a different fix.
6. **Log every action** (append a timestamped line to `runs/agent_log.md`).
7. **ONE heavy probe at a time, and run it unbuffered.** Two probes ran at
   once on 2026-11-30 and both died with `0xC0000005` in `VCRUNTIME140.dll`
   because the machine ran out of **commit charge**. Use `python -u` so a
   crash cannot leave a **0-byte log** that reads as "no output". Check the
   headroom first: `python runs\_bench_nextstep_cost.py` refuses to run
   without 8 GB free. Full detail: `docs/MACHINE_LIMITS.md`.
8. **If a gate fails: STOP, report the failure verbatim, do not work around it.**

## 0. THE ONE COMMAND THAT MATTERS — the pipeline runner

> **⛔ THE RUNNER MUST NOT BE STARTED (2026-11-30).** Step 4 below pushes the
> three pretraining arms, and **those arms diverge**. The watcher correctly
> refused to advance past the failed arm, so arms 2 and 4 were never pushed and
> no quota was spent on them. **Starting the runner now would re-launch a
> known-divergent experiment.** Steps 1–3 (the corpus builds and their
> verification) are complete and public; steps 4–5 must not run until the
> mechanism is known. See the STOP box above and
> `docs/PRETRAIN_DIVERGENCE.md`.

It is already running in the background. Its log is `runs/pipeline.log`.

```powershell
cd X:\ai\Temp\deltakeep
Get-Content runs\pipeline.log -Tail 40
```

If it is NOT running (you were handed this instruction on another machine, or it died),
start it:

```powershell
python scripts\pipeline_runner.py --interval 60
```

> **⛔ DO NOT RUN THAT.** It is idempotent for the *corpus* work, but its step
> 4 pushes the three pretraining arms. Use the runner's **read-only** status
> path instead (`python scripts\status.py`), and run the zero-GPU probes in
> `runs/`.

It is idempotent and safe to re-run. It does, in order:

1. pushes any corpus kernel that is not running (a push refused with
   "Maximum batch CPU session count of 5 reached" is **deferred, not failed**, and
   retried on the next cycle);
2. polls the 6 corpus kernels;
3. for each COMPLETED one, **verifies** the dataset: it exists, it is **public**, the
   bytes actually uploaded match the token count `meta.json` claims, `digit_atom` is
   true, `leak_found` is false, `PASS` is true, and the token count is within 10% of the
   target;
4. ⛔ **once all 6 are verified: builds and pushes ARM 1 (`pretrain-s13`),
   ARM 2 (`pretrain-s7331`) and ARM 4 (`pretrain-seat`)** — **DIVERGED. DO NOT RUN.**
5. ⛔ once ARM 1's checkpoint dataset `karthikeyanv2k/dk-pretrain-s13-ckpt` exists:
   builds and pushes **ARM 3** (`sft`) — **DO NOT RUN: ARM 1 never produced a
   checkpoint, so this condition can never be met.**

## 1. READ-ONLY RECONNAISSANCE (first — no writes)

```powershell
cd X:\ai\Temp\deltakeep
python scripts\status.py
python scripts\kag.py --accounts
python scripts\kag.py main kernels logs karthikeyanv2k/corpus-v3-python
```

Record: which of the 6 corpus datasets exist, which kernels are in which state, quota per
account. This is your baseline; every later statement is compared against it.

## 2. THE TEN DEFECTS — in case you have to explain them

Full detail and the exact evidence are in `runs/agent_log.md`, in
`CODEBASE_ANALYSIS.md`, and in the comments at each fix site. In short:

- **Defect 1 (digit gate).** ByteLevel maps byte `0x30–0x39` to the glyphs `0`–`9`.
  ASCII digits are never UTF-8 continuation bytes (those are `0x80–0xBF`), so a glyph
  `0`–`9` in a token can only have come from a real ASCII digit in the source text.
  Counting ASCII glyphs therefore counts exactly the digits that are in the text. The
  old `str.isdigit()` also matched superscripts `¹²³` — which in ByteLevel are
  continuation bytes of ordinary characters (the prime sign U+2032 is `E2 80 B2`, and
  `0xB2` renders as the glyph `²`). That was a **false positive in the gate**, not a
  defect in the tokenizer.
- **Defect 2 (dropped shards).** `meta.json` counts the top-up pass; the staging list
  did not stage it. The check that catches it: the uploaded bytes must equal the token
  count `meta.json` claims. This is now gate G8 plus the runner's own verification.
- **Defect 3 (private datasets).** Kaggle drops another account's private dataset from
  `dataset_sources` **without an error**, so the kernel trains on whatever it could see.
  The three arms saw 3/6, 0/6 and 1/6 of the corpus. This is why the arms must be
  **re-run**, not just re-pushed.
- **Defect 4 (existing slugs).** `kaggle datasets create` refuses a slug that is taken.
- **Defect 5 (the silent no-op).** `kaggle datasets create` on a slug that is taken
  returns **rc=0 and does nothing** — no error, no warning, the old data stays. The
  driver now asks the API whether the dataset exists, uses `datasets version` when it
  does, and verifies the uploaded shard size against the size it staged.
- **Defect 6 (the corpus gate could not open the corpus).** `scripts/check_corpus.py`
  read `meta.json`; the corpus has `meta-<source>.json`. It set C1 false and
  **returned**, so C2–C9 had never run against the real corpus — only against
  `data/v3_smoke/`, 2.0M tokens against a 1.2B target. Fixed: `find_meta()` accepts
  both names, and `check_all()` checks **every** manifest in the directory.
- **Defect 7 (the leak detector searched the wrong 128 KB).** The builder's leak check
  took the **last** 131,072 bytes of the eval shard and searched for that one
  contiguous run in the train blob. A leak that is **scattered** through the shard is
  invisible to it — and the instructions shard leaks that way. It wrote
  `leak_found: false` into every manifest. Fixed: 40 scattered windows.
- **Defect 8 (the instructions corpus really leaks).** MEASURED on the real build:
  3 of 40 random 256-token eval windows were found verbatim in the instructions
  **train** shard, while the manifest said `leak_found: false`. The cause took three
  rounds of debugging to find completely, and the intermediate "fixes" were wrong:
  1. **The pairs are NOT exact duplicates.** 49,178 of 49,178 are unique, so
     exact-pair dedup does nothing. The duplication is **the same task appearing in
     two source datasets**: OpenHermes appends a `\nPLAINFORMAT` suffix to its
     prompts and CodeAlpaca does not, and the two answers carry different amounts
     of trailing material — so a long **contiguous** block (up to 503 windows of
     256 tokens) is shared.
  2. **The 64-gram leak guard was PHASE-SENSITIVE.** It samples gram starts at
     offsets 0, 8, 16, … in each candidate, so two copies of the same content that
     start at different offsets share almost no grams. The shared content was
     **invisible** to the guard even though it is exactly what the detector finds.
     Measured: an order-independent version of that guard caught **2 of the 3**
     known leaks and still left one behind.
  3. **Grouping by the exact prompt text also failed**, for the `\nPLAINFORMAT`
     reason. Measured: still 3 of 40.
  
  **The fix that works** (`data/build_v3.py`): group by a **normalised prompt key**
  (format artifact stripped, whitespace collapsed, case folded) and by a normalised
  **completion-prefix** key; if ANY member of a group is a train member, the WHOLE
  group goes to train. Eval is the scarce resource, and a duplicated task must never
  appear on both sides of the split. Validated offline on the real 49,178-pair file
  before it was written: **0 leaks** by the random sweep, by the scattered sweep,
  and by an **exhaustive** window index that compares every eval window against
  every train window. Cost: ~1% of the eval shard.
  **The corpus must be rebuilt for the fix to reach Kaggle.**
- **Defect 11 (the manifest had no staleness marker).** Even with the fix, a dataset
  built by the old builder carries `leak_found: false` — and the runner read that
  field and believed it. The new manifest records `leak_probe_windows` and
  `leak_detector`; the runner **REJECTS** any manifest with fewer than 20 probes,
  so a dataset built by the weak detector can never pass the pipeline's own
  verification. This is what makes the rebuild automatic rather than a thing
  somebody has to remember.
- **Defect 9 (the checkpoint upload was unverified).** `datasets create` on the
  checkpoint slug returns rc=0 and does nothing — so a re-run of ARM 1 left the **old**
  checkpoint on Kaggle, and ARM 3 attaches that slug and would have trained on the
  **previous model** with no error anywhere. Fixed: `version` + a poll that compares
  the on-Kaggle bytes of `latest.pt` against the staged bytes, and `SystemExit` on a
  mismatch.
- **Defect 10 (the runner could not get past 3/6).** A corpus kernel in `ERROR` with a
  stale dataset was neither verified nor re-pushed (the re-push only fired when **no**
  dataset existed). The pipeline sat at `corpus 3/6` indefinitely. Fixed: the ERROR
  branch verifies the dataset and re-pushes when it is not usable.
- **Defect 12 (the instructions target was unreachable — and the reason was NOT the
  data).** The `instructions` corpus came in at 6,403,366 tokens against an 11,500,000
  target, and the symptom was filed as "the source is too small". **That was false.**
  Two separate accounting errors, both measured:
  1. **The per-source budgets were independent.** Each source got `share × want_tokens`
     and a source that ran out of data left its budget **unspent and lost**. So the
     yield was **not monotonic in the target**: a **180M** target produced **12.42M**
     tokens, and an **11.5M** target produced only **7.26M** — *less*. OpenHermes was
     cut off at its 45% share (5.2M tok) although its dataset has a million rows;
     no_robots and CodeAlpaca were exhausted at 0.3M and 1.8M against 1.725M and
     4.6M budgets. **Fix:** after the nominal pass the unspent budget is
     **redistributed** to the sources that still have data, weighted by the same
     shares, in successive rounds; a redistributed pass re-opens the source and
     **resumes** after the rows the previous pass consumed, so no pair is emitted
     twice.
  2. **The two sides of the target were measured in different units.** The collection
     counted **raw** tokens (`len(tok.encode(txt).ids) + 1`) but the shards hold
     **written** ones, because `fit_pair` trims an over-long pair's prompt to fit the
     1024-token window and **drops** a pair whose completion alone cannot fit.
     MEASURED: raw estimate 7,255,471 vs shards 6,403,366 — a **12%** over-estimate.
     **Fix:** `iter_dataset` takes an optional `cost` callable and the builder passes
     the real `fit_pair`, so the budget is counted in **written** tokens and the
     target means the same thing on both sides.

  Proof: `runs/_validate_instruction_budget_fix.py` — nine checks against FAKE
  sources (no network), including a reproduction of the old non-monotonic behaviour,
  a monotonicity check, a no-duplicates check across the redistribution passes, and
  the zero-budget and bounded-fallback behaviour that the original OOM fix depends
  on. The first run of that file reported **two false failures** — the test's own
  token accounting had forgotten the `+1` for the EOS. The fix was in the test, not
  in the loader.

### The pattern behind all thirteen
**A gate that reports success while the thing it guards is wrong is worse than no
gate.** Defects 1, 5, 6, 7, 8, 9, 11, 12 and 13 are all that failure in a different
costume. Every gate in this project must be checked against the **artefact**, never
against the report — and a gate that cannot be shown to FAIL is not a gate.

And a second lesson, learned the hard way on defect 8: **a fix that is not proved
against the real artefact is not a fix.** Three successive "fixes" were written, each
plausible, each measured to still leak. The one that worked was validated on the real
49,178-pair file with an **exhaustive** check before it was committed — and two of the
three earlier versions of it would have shipped a contaminated eval set.

And a third, from defect 12: **a target is a contract, and both sides of it must be
measured in the same unit.** "11,500,000 tokens" meant 11.5M *raw* tokens on one side
of the build and 11.5M *written* tokens on the other. The symptom was filed as "the
source is too small", which was **false** — the source was large enough and the
accounting was wrong. **Before concluding that a source is too small, measure what it
actually yields, and check that the number is monotonic in the target.** A yield that
*falls* when the target falls is an accounting bug, not a data limit.

### Defect 13 — the corpus datasets were NEVER public, and the gate that said they
### were could not fire 🔴 FIXED

**The symptom.** The runner's log printed `public` for all six corpus datasets, and
`check_v3_kernel_gate.py` **G9 passed**. Both were wrong: every corpus dataset was
**PRIVATE**.

**The root cause, measured in the CLI's own source** (`kaggle_api_extended.py` 2.2.5,
installed at `C:\Users\karth\AppData\Roaming\Python\Python314\site-packages\kaggle`):

```python
def dataset_create_new(self, folder, public: bool = False, ...):
    ...
    request.is_private = not public          # <-- the FLAG, not the file

def dataset_create_version(self, folder, version_notes, ...):
    ...
    body = ApiCreateDatasetVersionRequestBody()
    body.version_notes = version_notes
    body.subtitle = subtitle
    body.description = description
    body.files = []
    body.category_ids = keywords
    body.delete_old_versions = delete_old_versions
    # <-- NO is_private. A VERSION CANNOT CHANGE VISIBILITY.
```

So, for **datasets**:

- the privacy comes from the `--public` **flag** on `datasets create`
  (default: **private**), and the `isPrivate` key in `dataset-metadata.json` is
  **NEVER READ**;
- `datasets version` has **no** privacy field at all, so **no number of re-uploads
  can ever flip an existing dataset**.

**Why G9 passed anyway.** G9 checked that the string `"isPrivate": False` appeared in
the kernel source. That string is in the metadata file the CLI ignores. G9 was
checking a wish.

**Why the runner's own privacy check never fired either.** `dataset_is_private()` read
`dataset-metadata.json` from a temp directory, but `kag()` ran every command with
`cwd=ROOT`, so the file was downloaded into the **repository root** and was never in
the temp directory. The function therefore **always** returned `None`, the consuming
check was `if priv is True`, and `None is not True` — so the branch was
**unreachable**. The success message then hardcoded the word "public".

**The fix, in three parts:**

1. `scripts/set_dataset_visibility.py` (new) flips a dataset's visibility through
   `update_dataset_metadata` — the same endpoint the web UI's Settings → Visibility
   uses. It is **read-only by default**, and it **verifies every write by reading the
   metadata back on two independent paths** (the API and the CLI). All six corpus
   datasets are now **PUBLIC**, verified on both.
2. `push_v3_kernels.kag()` takes a `cwd`, and `pipeline_runner.dataset_is_private()`
   uses it, so the metadata file is downloaded where the reader looks for it. The gate
   now **REFUSES TO PASS ON AN UNKNOWN**: an unmeasured visibility is a failure, not a
   pass. The success message reports **MEASURED PUBLIC**, not a hardcoded word.
3. The corpus kernel now passes **`--public`** on `datasets create` — the flag the CLI
   actually reads — and G9 checks for that flag instead of the decorative string.

**The proof:** `runs/_validate_privacy_gate.py` — T1 the two read paths agree; T2 a
non-existent dataset is refused; T3 the OLD code path is reproduced and shown to
return `None` on a real dataset; T4 a **1-byte PRIVATE probe dataset** is created and
the gate is required to FAIL with "still PRIVATE", then the probe is deleted; T5 all
six real datasets are measured PUBLIC on both paths. **PASS.**

**Two things worth knowing:**

- **A public dataset can NOT be changed back to private.** MEASURED: the API answers
  *"A public dataset can NOT be changed to private"*. The visibility change is a
  **one-way door** — make it public deliberately.
- **A public dataset's metadata has NO `isPrivate` key at all.** A private one's
  contains `"isPrivate": true`. Reading the absent key as "unknown" makes a
  *successful* flip look like a failure.

**The lesson, and it is the fourth kind of lesson this project has produced:**

> **A field you write is not a field the server reads.** Three times now: the
> kernel's `id` (Kaggle derives the slug from the *title*), the `isPrivate` key
> (Kaggle reads the *flag*), and the SDK's own `to_dict()` (it **drops** a field
> whose value equals its default — so a request to make a dataset public omitted
> the field that says so).
>
> **Before you write a value into a request and trust it, find the line of code
> that reads it. If you cannot name that line, you have written a wish, not a
> setting.**
>
> And: **a check that can only ever return "unknown" is not a check.** Make the
> unknown case a FAILURE, so that a broken reader cannot masquerade as a passing
> one.

## 3. IF THE RUNNER IS NOT ENOUGH — manual equivalents

```powershell
# corpus kernel status
python scripts\kag.py main kernels status karthikeyanv2k/corpus-v3-python
python scripts\kag.py main kernels logs   karthikeyanv2k/corpus-v3-python

# one read-only kernel watcher (polls until a terminal state, then checks
# for the dataset) - it pushes NOTHING
powershell -NoProfile -File X:\ai\Temp\deltakeep\scripts\monitor_kernel.ps1 -Kernel karthikeyanv2k/corpus-v3-python -Alias main -Interval 30

# the corpus datasets
python scripts\kag.py main datasets list -m -v --page-size 100
python scripts\kag.py main datasets files karthikeyanv2k/corpus-v3-fineweb-data --format json
python scripts\kag.py main datasets metadata karthikeyanv2k/corpus-v3-fineweb-data

# the gates
python scripts\test_digit_atom_gate.py
python scripts\check_v3_kernel_gate.py kaggle\v3-python

# the arms' linkage to the corpus
python scripts\check_arm_linkage.py
python scripts\check_dataset_slug.py
```

The `datasets metadata` command writes `dataset-metadata.json` into the **current
directory** — run it from a temp directory, or delete the file afterwards.

## 4. IF YOU MUST PUSH SOMETHING BY HAND

Only these, and only after the corresponding gate passes:

```powershell
python scripts\kag.py main kernels push -p kaggle\v3-python
python scripts\kag.py main kernels push -p kaggle\dk-pretrain-s13
```

Never push to `acc1`/`acc3`/`acc4` without the owner's consent in writing.

## 5. THE VERIFICATION THE RUNNER PERFORNS (know it, so you can read the log)

For every corpus dataset:

| check | what a failure means |
|---|---|
| the dataset exists | the build did not finish, or the upload failed |
| `isPrivate` is false | arms on another account cannot attach it (defect 3) |
| uploaded bytes / 2 ≥ 98% of `meta.json` tokens | a shard was dropped (defect 2) |
| `meta.json: digit_atom == true` | the tokenizer gate was not satisfied |
| `meta.json: leak_found == false` | train/eval contamination |
| `meta.json: PASS == true` | the build's own gate failed |
| tokens ≥ 90% of the target | the isolation still under-builds the source |

Targets: fineweb 480M · python 200M · drills 180M · instructions 180M ·
wikipedia 120M · stories 120M.

## 6. REPORT BACK (exactly this shape, no essay)

```
DELEGTAKEEP CORPUS-V3 - AGENT REPORT
  recon:      <n>/6 corpus datasets present; kernels: <slug>=<state> ...
  accounts:   <alias> <quota> ...
  gates:      digit_atom_test=PASS  v3_kernel_gate=PASS (G2-G10)
  corpus:     <source> <state> <tokens on Kaggle / claimed / target> ...
  arms:       ARM1=<state> ARM2=<state> ARM4=<state> ARM3=<state>
  runner:     running (pid N) | log: runs/pipeline.log
  next:       <the single next thing that will happen>
  blocked:    <anything that needs owner consent, stated in one line>
```

## 7. FOUR TRAPS THAT WILL WASTE YOUR TIME IF YOU DO NOT KNOW THEM

1. **A truncated pipe turns a success into rc=1.** `python scripts\kag.py ... | Select-Object
   -First 20` closes the pipe, the CLI dies with a broken pipe, and you read `rc=1`
   while the output is perfectly fine. This happened twice in the session that wrote
   this file. **Never trust an exit code that came from a truncated pipe** — re-run
   without the truncation (`> file.json 2>&1`) before believing a failure.
2. **A dataset appears minutes after its kernel completes.** Kaggle's dataset index
   lags the kernel status. `COMPLETE` with "dataset not visible yet" is normal for a
   few minutes. The runner retries; do not re-push.
3. **`datasets create` on a slug that exists returns rc=0 and does NOTHING.** It is not
   an error, it is not a warning, it is a silent no-op — and the old data stays. This
   bit the corpus (defect 5) and the checkpoint (defect 9). **Always `version` an
   existing slug and then verify the uploaded bytes.**
4. **A Kaggle dataset TITLE must be unique across datasets AND notebooks.** The first
   P6 corpus upload said:
   `Dataset creation error: The requested title "P6 44M pretrain corpus" is already in
   use by a notebook. Please choose another title.`
   The **zip uploaded fine (3 GB)** and then the dataset creation was REJECTED — so
   the failure happened *after* the upload and *before* the dataset existed. The slug
   was still free; only the title had to change. **If the upload "succeeded" but no
   dataset exists, read the message after "Upload successful".**

And the lesson the eleven defects share, which is the thing worth carrying forward:

> **A gate that reports success while the thing it guards is wrong is worse than no
> gate.** The digit-atom gate flagged non-digits (too strict); the upload "succeeded"
> without uploading (too lax); the corpus gate could not open its own corpus (never
> ran); the leak gate searched the wrong 128 KB (ran, saw nothing); the runner
> verified only the states it liked (never ran on the ones that failed); the
> checkpoint upload logged rc 0 and changed nothing; and the manifest carried a
> `leak_found: false` that the detector was not capable of producing. All were found
> by checking the **artefact** — the token bytes on Kaggle, the shards in the dataset,
> the eval windows inside the train blob — not by reading the report.

## 7a. THE REBUILD — IT IS RUNNING, AND IT IS AUTOMATIC

The leak fix (defect 8) lives in `data/build_v3.py`, and `data/build_v3.py` is
**spliced into the corpus kernels as text**. A fix in the source does **not** reach
Kaggle until the kernels are regenerated. There is now one command for that:

```powershell
cd X:\ai\Temp\deltakeep
python scripts\rebuild_corpus_kernels.py            # regenerate + gate all six
python scripts\rebuild_corpus_kernels.py --push    # regenerate, gate and push
```

It regenerates all six kernels with the current builder, runs
`scripts/check_v3_kernel_gate.py` on each (each must PASS), and pushes them.
**The rebuild has already been run and pushed** — fineweb v18, python v3,
wikipedia v2, stories v2, drills v17 — and the instructions push was **DEFERRED**
by Kaggle's 5-concurrent-CPU-session limit. The runner retries it.

You do **not** have to remember to rebuild: the new manifest carries
`leak_probe_windows`, and `scripts/pipeline_runner.py` rejects any dataset whose
manifest has fewer than 20 probes, so a dataset built by the weak detector can never
pass verification. The runner log will say:

```
instructions: previous version is ERROR and its dataset is not usable
  (STALE MANIFEST: the build's leak detector probed 0 scattered windows
   (need >= 20) - this dataset was built by the weak detector ... REBUILD.)
  -> re-pushing the fixed kernel
```

That line is the system working, not a problem. **The old corpus datasets on Kaggle
still contain the leak until the rebuild finishes and the upload is verified.**

## 8. STOP CONDITIONS — stop and report, do not improvise

- Any gate fails.
- A corpus kernel reaches `ERROR` again — fetch the log and report the EXACT new line.
- The runner reports `corpus N/6` with N stuck at the same value for 3 consecutive
  cycles — report which source, its state, and its last log lines.
- A dataset verification fails — report the exact mismatch (uploaded bytes vs claimed
  tokens) and the `meta.json` fields; **do not** push the arms anyway.
- Any step would require a write to acc1/acc3/acc4 without recorded owner consent.
- The user says stop.

**Do not** delete any kernel or dataset. **Do not** retrain anything locally. **Do not**
change any threshold, target size, seed, or source mix. The corpus build is CPU-only on
Kaggle and costs $0 — the only scarce resource is correctness.
