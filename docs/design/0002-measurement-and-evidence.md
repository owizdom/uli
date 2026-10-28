# Design 0002: measurement runs and evidence bundles

> Last updated: 2026-10-28

Status: In progress, 2026-10-27. Approved by Wisdom Okechukwu.

How uli measures A1, A2 and A3, and what every measurement leaves behind so a
number in a report or the paper can be traced to a raw run, a source tree and a
machine state. The approach follows the evidence bundles Darkbloom keeps under
its `docs/reports/evidence/`, written here in uli's own terms.

## Rules

1. Every number in `docs/reports/` or `papers/` comes from one evidence bundle,
   cited by its directory. No number is computed by hand for a report.
2. A run that cannot record its source state, model identity or machine state
   refuses to start.
3. A run that loses observations (a gap above 1 s in the sampler stream, or a
   missing event) is marked invalid in its summary and cannot back a claim.
4. Baseline and candidate are measured in the same session on the same machine,
   interleaved (baseline, candidate, baseline, candidate), so heat and memory
   pressure drift affect both equally.
5. Every random choice (example order, arrival times, prompt order) comes from a
   seed recorded in the bundle; rerunning with the same seed reproduces the
   schedule exactly.
6. Thresholds are read from the spec's acceptance table and stored in the
   summary next to the measured value and the verdict.

## Bundle layout

Raw runs land in `runs/<date>-<run>-<short sha>/` (git-ignored). The committed
copy lands in `docs/reports/evidence/<date>-<run>/` and holds:

| File | Contents |
|---|---|
| `metadata.json` | Run name and arguments; start and end time; exit code; git commit and whether the tree was dirty; sha256 of each applied patch; vendor pins; model directory, artifact revision and weight hash from the model index; chip, GPU core count, RAM, macOS version; power source and low-power mode at start and end; thermal state at start and end |
| `events.jsonl.gz` | One line per event: request submitted, first token, finished (with token counts and adapter); micro-step start and end (with loss, tokens, optimizer update) |
| `samples.jsonl.gz` | A sampler line every 500 ms: MLX active, peak and cache memory, process resident memory, thermal state, power source, and the system-wide fields of amendment 5 |
| `summary.json` | Computed statistics (counts, p50, p90, p99, max), accuracy where relevant, each threshold with its value and verdict, and the validity checks (sampler gaps, missing events) |
| `manifest.json` | sha256 and size of every other file in the bundle |

## Runs

| Run | Measures | Procedure | Summary fields |
|---|---|---|---|
| `a1-learning` | A1 | Load the base; grade the 500 held-out rows with the base given the full label list; train the adapter on the 2,000 training rows through the scheduler with no serving load; grade the held-out rows with the adapter given only the query. Greedy decode, exact case-sensitive label match | base accuracy, adapter accuracy, delta in points, training wall time, micro-step count, optimizer updates, final loss |
| `a2-serving` | A2 | Poisson arrivals at 0.5 requests per second from a seeded schedule, 200-token prompts, 64 output tokens, 10 minutes per arm; arms alternate baseline (no job) and candidate (job attached), two of each | per arm: failed requests, TTFT p50 and p99, added wait per request (first-token time minus the time it would have started with no micro-step running), micro-step duration p99, optimizer updates per minute |
| `a3-memory` | A3 | Load the base; record memory; attach a trainer and run past one optimizer update while serving; record memory | active and peak memory before and after, adapter plus optimizer bytes, the A3 verdict |

## Code shape

| Piece | Where | Note |
|---|---|---|
| Evidence writer, sampler, manifest, machine probe, statistics, Poisson schedule, verdicts | `node/Sources/ULIMeasure/` | A library with no model dependency, unit-tested in `node/Tests/ULIMeasureTests/` |
| The three runs and the command line | `node/Sources/uli-bench/` | `uli-bench <run> --model <dir> --data <dir> --out runs/ [--seed N]` |
| Report pages | `docs/reports/<date>-<run>.md` | Written from `summary.json`; cite the evidence directory |

## Amendments

### 2026-10-27, after design 0003

1. With layer-granular stepping, a request waits behind one piece, not a whole
   micro-step, and a micro-step's wall span includes serving that ran while it
   was suspended. `a2-serving` therefore reports, per micro-step, the longest
   piece, the compute time (`MicroStepReport.computeNanos`) and the wall span,
   and judges waits by the longest piece (spec 0001, A2, as amended).
2. Added wait is measured by pairing: each pair of arms replays one arrival
   schedule and one prompt order, so a request's added wait is its
   candidate-arm TTFT minus the TTFT of the same request index in the baseline
   arm (`pairedDifferences` in `ULIMeasure`). This replaces the earlier overlap
   definition, which counted suspended time.
3. Every `micro_step_end` event records `pieces`, `longest_piece_ns` and
   `compute_ns`.

### 2026-10-28, system-wide samples

4. Every sample also records the machine's state outside the uli process, so a
   slowdown that MLX's own counters cannot see is visible in the bundle. The
   A2 run at `1b2e2cea` motivated this: in its first candidate arm, decode ran
   about 15% slower for five minutes while MLX active and cache memory matched
   the other candidate arm, and nothing in the bundle could say why.
5. The new sample fields, each read with a system call and no process spawn:

   | Field | Source |
   |---|---|
   | `sysFreeBytes` | `host_statistics64(HOST_VM_INFO64)`, free pages times the page size |
   | `sysCompressedBytes` | the same call, pages held by the compressor |
   | `sysWiredBytes` | the same call, wired pages |
   | `sysSwapins`, `sysSwapouts` | the same call, cumulative counters since boot |
   | `sysSwapUsedBytes` | `sysctl vm.swapusage` |
   | `sysMemoryPressure` | `sysctl kern.memorystatus_vm_pressure_level`: 1 normal, 2 warning, 4 critical |
   | `sysCPUBusy` | `host_statistics(HOST_CPU_LOAD_INFO)`, the busy share of all CPU ticks since the previous sample, 0 to 1 |
   | `gpuUtilization` | the `AGXAccelerator` registry entry's `PerformanceStatistics`, `Device Utilization %`, for the whole GPU and every process, 0 to 100 |

6. Each new field is optional. A field the machine cannot report is absent
   from the line and does not make the run invalid; bundles written before this
   amendment still decode. These fields describe the machine; they gate
   nothing.
7. `summary.json` gains, per arm for `a2-serving` and for the whole run for
   `a1-learning`, the minimum, median and maximum of `sysFreeBytes`, the maximum
   `sysMemoryPressure`, the swap-outs during the arm, and the median and maximum
   of `sysCPUBusy` and `gpuUtilization`.

8. `a1-learning`'s `summary.json` lists every wrong completion of both grading
   passes under `base_misses` and `adapter_misses`, each with the held-out row
   index, the expected label and the graded answer. The two-epoch A1 run could
   not say which intents its adapter missed, which is what choosing a tuning
   round needs.

## Related

- [Spec 0001, section 7](../specs/0001-uli-v1.md)
- [Design 0001: node M0 seams](0001-node-m0-seams.md)
- [Reports](../reports/README.md)
