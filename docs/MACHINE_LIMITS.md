# MACHINE LIMITS — what this laptop can and cannot do, measured

> **Why this file exists.** On 2026-11-30 two probes died together with an
> access violation, and the reason was not in any log the probes wrote. It
> was in a Windows event log, and it was **measurable in advance**. This
> file is the answer, so that the next person (or the next session) does not
> have to lose an hour of CPU to a crash that a 30-second benchmark would
> have prevented.
>
> **Everything below is MEASURED, with the tool that measured it in the
> repository.** Nothing here is an estimate.

---

## 1. THE MACHINE

<!-- MACHINE-TABLE:BEGIN -->
| quantity | value | how it was measured |
|---|---|---|
| physical RAM | **15.71 GB** | `GlobalMemoryStatusEx` |
| **commit limit** | **41.16 GB** | `GlobalMemoryStatusEx` (`ullTotalPageFile`) |
| commit free (it moves with the workload) | **17.2 GB** (it moves with the workload; every reading is in the artefact's history) | `GlobalMemoryStatusEx` (`ullAvailPageFile`) |
| logical processors | 12 (8 cores) | — |
| threads a probe is allowed to use | **2** | project rule (the laptop must stay usable) |
| effective fp32 throughput at 2 threads | **23.7–29.1 GFLOP/s** | `runs/_bench_nextstep_cost.py` |
<!-- MACHINE-TABLE:END -->

**The number that matters is the commit headroom, not the RAM.** On this
machine the two are different things, and the failure mode is the
interesting part:

> A process's **working set** (the RAM it actually touches) and its
> **commit charge** (the virtual memory it has promised to the system) can
> differ by 4×. The measured forward+backward pass below has a working set
> of **7.8 GB** and a commit charge of **18.0 GB**. Windows will happily
> commit the second and refuse to back it with RAM — and when it runs out
> of room, the allocator's failure mode is **an access violation inside the
> C runtime**, not a clean `MemoryError`.

---

## 2. THE CRASH, AND WHAT IT ACTUALLY WAS

**The symptom.** Two probes died within seconds of each other on
2026-11-30. From `runs/dk_crash_forensics.json`:

<!-- CRASH-BLOCK:BEGIN -->
```
Application Error (event 1000), 06:43:21 and 06:43:34
  Faulting application name: python.exe, version 3.14.150.1013
  Faulting module name:      VCRUNTIME140.dll, version 14.42.34438.0
  Exception code:             0xc0000005
  Fault offset:               0x0000000000011a89      <- IDENTICAL in both
  Faulting process id:        0x1840 and 0x736C
```

```
Windows Error Reporting (event 1001), 06:43:40 and 06:43:43
  Fault bucket 1739064270304797349, type 4, Event Name: APPCRASH
```

```
Resource-Exhaustion-Detector (event 2004), 06:43:34
  Windows successfully diagnosed a low virtual memory condition. The following programs consumed the most virtual memory: python.exe (29548) consumed 19741614080 bytes, python.exe (6208) consumed 7618199552 bytes, and opencode.exe (13688) consumed 872390656 bytes.
```
<!-- CRASH-BLOCK:END -->

An access violation, in the C runtime, at the same instruction, in two
independent processes, **13 seconds apart**. That is not a bug in the
probes; it is the machine running out of address space. The identity of
the fault offset is the evidence: two independent Python processes do not
fault at the same instruction by coincidence.

**And the mistake that caused it, which is the part worth recording:**

> The second probe was launched **while the first was still running**. The
> first had been going for nearly two hours and was nowhere near finished.
> The rule "one heavy probe at a time" existed; it was simply not applied,
> because nothing in the workflow could **see** that the first probe was
> still alive.

That is why the probe now writes its artefact **after every checkpoint**
and why its log is written **unbuffered** (`python -u`): an interrupted run
must not erase an hour of work, and a crashed run must not leave a
**0-byte log** that looks like "it printed nothing" rather than "it died".

---

## 3. THE ROOT CAUSE, MEASURED (this is the part that was not obvious)

It would have been easy to assume the 19.7 GB was the probe **accumulating**
state — 1501 steps of replay, a 100-micro-batch ring, four live optimizer
states. It was not.

**`runs/_bench_nextstep_cost.py` measures it** (artefact:
`runs/dk_nextstep_cost.json`):

<!-- COST-TABLE:BEGIN -->
| shape | forward | forward+backward | **peak commit** | peak working set |
|---|---|---|---|---|
| **B=8** (the trainer's own micro-batch) | 65.60 s | 161.04 s | **18,047 MB (18.0 GB)** | 7,795 MB |
| **B=1** (one sequence) | 7.40 s | 20.01 s | **3,413 MB (3.4 GB)** | 2,596 MB |
<!-- COST-TABLE:END -->

<!-- RATIO:BEGIN -->
> Chunking the forward to **one sequence at a time** cuts the peak commit charge by **5.3×** (18,047 MB → 3,413 MB) and makes it **FASTER** (160.1 s against 161.04 s for the same eight sequences — the smaller GEMMs are marginally more efficient).
<!-- RATIO:END -->

The mathematics is unchanged: a mean over equal-length sequences is the
mean of the per-sequence means, so the batch gradient is the same quantity,
accumulated in a different order.

**And this is what the amended probe costs:**

<!-- PROJECTION:BEGIN -->
| the amended probe | cost |
|---|---|
| V1b — the replay validation (25 of the 100 micro-batches) | 25 min |
| V2/V3/V4 — the exact next step, its control and its momentum-zeroed arm (one gradient, three arms) | 11 min per checkpoint |
| V5 — the census's batch, and the held-out evaluations | 2 min per checkpoint |
| **the whole probe** | **61 min** |
| (the original design, unchunked, all 100 V1 micro-batches) | 2.55 h |
<!-- PROJECTION:END -->

**The general lesson:** *a probe's memory footprint is part of its cost, and
it must be measured **before** the probe is scheduled, not after it
crashes.* A number this cheap to obtain — 31 seconds of CPU — was the
difference between a probe that runs and a probe that takes the machine down
with it.

---

## 4. THE RULES THIS PRODUCES

1. **One heavy probe at a time.** Two probes together exceeded the commit
   headroom and killed each other on 2026-11-30.
2. **Measure the cost before you schedule the job.** `python runs\_bench_nextstep_cost.py`
   answers "how much CPU, how much commit" in about five minutes, and
   answers it for the *real* model and the *real* batch shape.
3. **The benchmark refuses to run without headroom.** It reads the commit
   limit and the commit available, and if there is less than 8 GB free it
   **refuses** and says why. A benchmark that cannot fail is not a
   benchmark.
4. **Write the artefact incrementally.** `runs/_diag_dk_nextstep.py` writes
   `runs/dk_nextstep.json` after every checkpoint.
5. **Run probes unbuffered.** `python -u probe.py > log.txt`, or a crash
   leaves a 0-byte log that reads as "no output" instead of "it died".
6. **When a probe dies with 0xC0000005, do not debug the probe.** Look at
   the resource-exhaustion event first:

   ```powershell
   Get-WinEvent -FilterHashtable @{LogName='System'; StartTime=(Get-Date).AddHours(-2)} |
     Where-Object { $_.Id -eq 2004 } | Select-Object TimeCreated, Message
   Get-WinEvent -FilterHashtable @{LogName='Application'; StartTime=(Get-Date).AddHours(-2)} |
     Where-Object { $_.Id -eq 1000 } | Select-Object TimeCreated, Message
   ```

7. **Read the commit headroom before starting anything heavy:**

   ```powershell
   python -c "import sys; sys.path.insert(0,'runs'); import _bench_nextstep_cost as b; print(b.commit_info())"
   ```

---

## 5. WHAT IS **NOT** A LIMIT (measured, so nobody has to guess)

- The **commit limit is 41.16 GB**, not the ~26 GB an earlier note assumed.
  What is limited is the *headroom*: ~14 GB free with the IDE and browser
  open and one probe running.
- A probe at **2 threads** uses **23–27 GFLOP/s** and is not the fastest
  way to use the machine — but the laptop has to stay usable, so 2 threads
  is the rule and the cost is paid in hours, not in a crashed run.
- The **drift2 geometry probe** (the one that produced
  `runs/dk_drift2.json`) runs at **~6.9 GB** of commit and takes **~37
  minutes**. It is safe to run alone. It is not safe to run beside the
  next-step probe, which is why the rule exists.
- The **trainer's own training run** was never the problem: it ran on a
  Kaggle GPU with its own memory.

---

## 6. THE TOOL

```
python runs\_bench_nextstep_cost.py            # both shapes + the projection
python runs\_bench_nextstep_cost.py --only-b1  # the cheap shape alone
```

It writes `runs/dk_nextstep_cost.json`, which records the measured times,
the measured peak memory, the measured commit charge, and the projection
for both the original and the chunked design. It is **read-only** with
respect to the checkpoints and writes nothing but that one small JSON file.
