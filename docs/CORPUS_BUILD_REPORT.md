# CORPUS BUILD REPORT — what actually built, and what it teaches us

**Date:** 2026-11-29 (reconciled; the previous version of this file, dated
2026-11-22, described a single monolithic build that no longer exists)
**Artefact:** the six Kaggle datasets, read back from Kaggle by the pipeline
runner's own verification step (`runs/pipeline.log`), not from local files.
**Reproduce the table:** `python runs\_corpus_table.py`

---

## 1. THE HEADLINE

The corpus is **six separate datasets**, not one. They are all **PUBLIC**, all
pass the digit-atom gate, and all pass a **40-probe** train/eval leak
detector. The token count on Kaggle matches each dataset's own `meta.json`
claim **exactly** for all six.

| source | tokens | share | visible | leak probes | claim matches |
|---|---:|---:|---|---:|---|
| fineweb | 480,000,953 | 59.50% | **MEASURED PUBLIC** | 40 | yes |
| wikipedia | 120,000,593 | 14.87% | **MEASURED PUBLIC** | 40 | yes |
| stories | 120,000,085 | 14.87% | **MEASURED PUBLIC** | 40 | yes |
| python | 50,000,997 | 6.20% | **MEASURED PUBLIC** | 40 | yes |
| drills | 25,649,490 | 3.18% | **MEASURED PUBLIC** | 40 | yes |
| instructions | 11,278,736 | 1.40% | **MEASURED PUBLIC** | 40 | yes |
| **TOTAL** | **806,930,854** | 100% | | | |

The corpus slugs are `karthikeyanv2k/corpus-v3-<source>-data`, and the
tokenizer is a single **byte-identical** 32,768-token `digit_atom` tokenizer
(sha256 `f88ac0a984f0ca80dad44c466beb221899ea0899516f499a5d5e5da833971d02`,
six copies, one file).

**What this report used to say, and why it was wrong.** The 2026-11-22 version
of this file described a single monolithic build claiming
`tokens_total 1,200,000,010 / BUILD PASS False` and a mix that was "off by
+31.3% on fineweb". That build no longer exists. The six-dataset split was
made **because** the monolithic mix could not be balanced: each source is now
built and published independently, with its own measured yield as its target,
and the mixture is decided at **training** time by the budget planner rather
than at build time. That is the fix for the old report's central finding, and
the old finding is preserved below because it is one of the project's best
lessons.

---

## 2. THE MIX IS OFF — AND THE REASON IS A REAL BUG *(the 2026-11-22 finding, kept)*

The old monolithic build produced this mix against its own spec:

```
source          tokens        actual   spec    delta
---------------------------------------------------------
fineweb     855,016,956       71.3%   40%   +31.3%  OFF
wikipedia   120,001,012       10.0%   10%    +0.0%  ok
stories     120,000,085       10.0%   10%    +0.0%  ok
```

The "obvious" conclusion — *the builder is broken* — was wrong. Two
independent accounting errors were behind it, and both hide inside
plausible-looking code:

- **The per-source budgets were independent.** Each source received
  `share × want_tokens`, and a source that ran out of data left its budget
  **unspent and lost**. The yield was therefore **not monotonic in the
  target**: a 180M-token target produced **12,420,034** tokens and an
  11.5M-token target produced only **7,255,471** — *less*. That is not a data
  limit; it is an accounting bug. A yield that **falls** when the target
  falls is the signature.
- **The two sides of the target were measured in different units.** The
  collection counted *raw* tokens; the shards hold *written* ones, because
  `fit_pair` trims an over-long pair's prompt to fit the 1024-token window
  and drops a pair whose completion alone cannot fit. Measured:
  **7,255,471 raw vs 6,403,366 written — a 12% over-estimate.**

**The fix.** Redistribute the unspent budget to the sources that still have
data, and count the budget with **the same function that writes the shards**
(`cost=fit_pair`, a real callable, not a constant).

**Measured effect on the instructions corpus: 6,403,366 → 11,278,736 tokens
(+76%).** And the yield is now monotonic in the target.

> **A target is a contract, and both sides must be measured in the same unit.**

---

## 3. THE LEAK THAT SURVIVED THREE FIXES *(the 2026-11-22 finding, kept)*

The instructions corpus leaked train/eval pairs. The first reading — "the
same pair appears 4–8 times" — was **wrong**: all 49,178 pairs are unique.

The true cause is that **the same task appears in two source datasets** — one
appends a `\nPLAINFORMAT` suffix to its prompts and one does not — so the two
copies differ by that suffix while sharing a long contiguous answer body (up
to 503 windows of 256 tokens).

The existing 64-gram near-duplicate guard could not see it because it samples
gram starts on a **fixed-offset grid**: two copies of the same content at
different offsets land on different phase grids and share almost no grams.

Four fixes were written. Each was plausible. Each was measured. **Three still
leaked.**

| fix | measured result |
|---|---|
| order-independent gram guard | caught 2 of 3 known leaks; one survived |
| exact-pair dedup | does nothing — all pairs already unique |
| group by the **exact** prompt text | still 3 of 40 eval windows leaked |
| group by a **NORMALISED** prompt key + a normalised completion-prefix key | **0 leaks**, exhaustively |

The working fix was validated on the **real 49,178-pair file** with an
**exhaustive** window index (every eval window against every train window,
exact, no sampling), at a cost of ~1% of the eval shard.

> **A fix not proved against the real artefact is not a fix.**

---

## 4. DEFECT 11 — STALENESS *(found 2026-11-29)*

Every manifest now carries `leak_probe_windows` and `leak_detector`.
`scripts/pipeline_runner.py` **rejects** any dataset whose manifest has fewer
than **20** probes. All five old local manifests were verified to be
**REJECTED** by the new rule, so a dataset built by the old weak detector
cannot pass verification — the fix reaches production without anyone having
to remember to rebuild.

---

## 5. DEFECT 13 — PRIVACY WAS DECIDED BY A FLAG, NOT BY THE METADATA *(found 2026-11-29)*

All six corpus datasets were **PRIVATE** while the runner printed "public" and
the privacy gate **passed**. Two separate bugs:

1. **The CLI's `--public` flag is what sets visibility.** The
   `"isPrivate": false` field in `dataset-metadata.json` is **not** what the
   server reads for a `datasets create`. The runner never passed `--public`.
2. **`datasets version` can NEVER change visibility.** It only replaces the
   files. So the privacy of an existing dataset cannot be fixed by
   re-uploading it.

**The fix** is `scripts/set_dataset_visibility.py`, which uses the service
API directly (`DatasetApiService` / `client.datasets.dataset_api_client` with
`ApiUpdateDatasetMetadataRequest` and `DatasetSettings`), overrides
`to_dict` so that `isPrivate=False` is **not dropped** on the floor, sends
exactly one CC0-1.0 licence, checks **both** `resp.errors` (plural) and
`resp.error_message`, retries transient network failures, and verifies every
write by **read-back on two independent paths**. It is **read-only by
default** and needs an explicit `--public` / `--private`.

**Proof:** `runs/_validate_privacy_gate.py` — T1 both read paths agree; T2 a
non-existent dataset is **refused**; T3 the **old** code path is reproduced
and shown to return `None`; T4 a **1-byte PRIVATE probe dataset** is created
and the gate is required to FAIL with "still PRIVATE", then deleted; T5 all
six real datasets measured PUBLIC. **PASS.**

A public dataset **cannot be changed back to private** — a one-way door. That
is now documented in the script's help text and in `LESSONS.md` §4.4.

---

## 6. WHAT THE SIX-DATASET SPLIT TEACHES

| lesson | where it came from |
|---|---|
| **Build each source independently, then decide the mix at training time.** | The monolithic mix could not be balanced because a source that runs out of documents silently loses its budget. Six datasets, six measured yields, and a planner that redistributes. |
| **The target must be a measured yield, not an aspiration.** | A 180M-token target on a source with 27M tokens of material is not a target; it is a lie the builder will tell you about. |
| **Count with the function that writes.** | `cost=fit_pair` is a callable; `cost=1024` is a guess. The difference was 12%. |
| **A manifest must carry the evidence that it was built with the current code.** | `leak_probe_windows` in the manifest; the runner rejects a stale one. |
| **A field you write is not a field the server reads — find the line of code that reads it.** | `"isPrivate": false` in the metadata vs the `--public` flag on the CLI. |
| **A check that can only ever return "unknown" is not a check.** | The privacy gate returned `None` for a missing dataset and the caller treated that as "not private". The unknown case is now a **FAILURE**. |
| **A public dataset is a one-way door.** | Visibility cannot be reverted. Decide deliberately. |

---

## 7. THE CURRENT STATE OF THE PIPELINE

```
state: pretrain_running
```

**The corpus phase is complete: 6/6, all public, all gates passing.**

**The pretrain phase is where it stops, and it stops for a reason that is now
diagnosed.** All three pretrain kernels completed, and all three:

- **diverged** (loss 10.30 → 41–56 nats; see
  [`docs/PRETRAIN_DIVERGENCE.md`](PRETRAIN_DIVERGENCE.md)), and
- **failed to upload their checkpoint dataset**, because the kernel called
  `[sys.executable, "-m", "kaggle", …]`, and the Kaggle image's kaggle 2.0.2
  has no `__main__` module.

Both defects are fixed and proved (`runs/_validate_pretrain_kernel_fixes.py`,
34/34 PASS), including a fail-fast gate so a broken CLI costs 20 seconds
instead of 4 GPU-hours, and a divergence guard that aborts a diverged run at
**5% of its length** instead of letting it burn four hours and publish a
garbage checkpoint.

**The SFT arm has not run**, because it attaches the checkpoint dataset of
ARM 1 by slug, and that dataset does not exist yet. It will start once an
arm trains without diverging and publishes a checkpoint that the
`CKPT_UPLOAD_VERIFY` step has confirmed byte-for-byte.
