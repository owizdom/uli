# Run a measurement

> Last updated: 2026-10-28

How to run one of the `uli-bench` measurements on the real model and turn its
evidence bundle into a report. The rules every run follows are in
[design 0002](../design/0002-measurement-and-evidence.md).

## Prerequisites

1. The node builds; see [Build the node](build.md).
2. The Qwen3.5-9B artifact in `~/.uli/models/Qwen3.5-9B-MLX-4bit-mtp`.
3. For `a1-learning` and `a2-serving`: the Banking77 splits in
   `~/.uli/data/banking77/`, made by `python3 -I demo/banking77/prepare.py`.
4. A clean git tree. A dirty tree is recorded in `metadata.json` and the run
   cannot back a claim.
5. AC power for `a2-serving` and any timing claim. The machine probe records the
   power source at start and end.
6. Nothing else heavy running on the machine, including other builds.

## Steps

1. Build in release mode and put the Metal library next to the binary:

   ```sh
   cd node && swift build -c release --product uli-bench
   cp ../vendor/mlx.metallib "$(swift build -c release --show-bin-path)/"
   ```

2. Run one measurement from `node/`, keeping the Mac awake:

   ```sh
   caffeinate -i "$(swift build -c release --show-bin-path)/uli-bench" a3-memory \
     --model ~/.uli/models/Qwen3.5-9B-MLX-4bit-mtp \
     --data ~/.uli/data/banking77 --out ../runs --seed 0
   ```

   Replace `a3-memory` with `a1-learning` or `a2-serving`. Optional flags:
   `--seed N`, `--epochs E` and `--decay-epochs D` (A1), `--minutes M` and `--rate R` (A2, default
   0.2 requests per second), `--cache-limit-mb N`. A2 runs under 10 minutes per arm are marked
   `smoke` in the summary.

   `--decay-epochs D` (an integer of at least 0, default 0) makes A1's learning rate fall
   linearly over the last D epochs of training, from 1e-4 down to 1e-4 divided by the number of
   micro-steps in those epochs (`Trainer.learningRate`, see the
   [trainer page](../architecture/trainer.md)). With 0 the rate stays at 1e-4, and a D above
   `--epochs` decays over the whole run. The `a1-learning` results record `decay_epochs` and
   `learning_rate` (the base rate), and every `micro_step_end` event whose micro-step applied an
   optimizer update carries the rate it used as the value `lr`.

   The scheduler caps MLX's buffer cache at 1 GiB when it starts
   (`Scheduler.defaultMLXCacheLimitBytes`), which bounds the memory MLX keeps
   for reuse between allocations. `--cache-limit-mb N` overrides that cap with
   N megabytes. The summary records the limit read back from MLX after the
   scheduler started as `mlx_cache_limit_bytes` in `results`, so a run without
   the flag records 1,073,741,824. Runs with different limits are not compared
   by accident. Every `micro_step_end` event carries
   `longest_piece_kind`, and the A2 and A3 summaries count micro-steps per kind
   under `longest_piece_kind_counts`.

3. Check the exit code and the printed bundle path:

   | Exit code | Meaning |
   |---|---|
   | 0 | Every verdict passed |
   | 1 | At least one verdict failed; the bundle is still valid evidence |
   | 2 | Refused to start, or failed after starting (bundle marked invalid) |
   | 64 | Bad arguments |

4. Copy the bundle into the docs, named by date and run:

   ```sh
   cp -R runs/<date>-<run>-<sha> docs/reports/evidence/<date>-<run>
   ```

5. Write `docs/reports/<date>-<run>.md` from `summary.json` and
   `events.jsonl.gz`, citing the evidence directory, and add it to
   `docs/reports/README.md`.

Each 500 ms sample in `samples.jsonl` also carries system-wide fields: `sysFreeBytes`,
`sysCompressedBytes`, `sysWiredBytes`, `sysSwapins`, `sysSwapouts`, `sysSwapUsedBytes`,
`sysMemoryPressure` (1, 2 or 4), `sysCPUBusy` (share since the previous sample) and
`gpuUtilization` (percent). A field is omitted when it could not be read. `summary.json`
results carry a `system` entry (free memory min, median and max, worst pressure, swapouts,
CPU and GPU median and max): per arm for `a2-serving`, over the whole run for `a1-learning`.
An arm's system entry covers the arm through its drain, and its swap-outs count from the
last sample before the arm. Swap-outs during the setup between two arms belong to the next arm
only when they fall after its last earlier sample, at the 500 ms sampling grain.
`a1-learning` results also list every wrong completion under `base_misses` and
`adapter_misses`: held-out row, expected label and the graded answer.

After training, `a1-learning` saves the trained adapter's arrays as safetensors to
`<out>/<bundle directory name>.adapter.safetensors`, next to the bundle directory and not inside
it, so the bundle's `manifest.json` is unchanged, and prints the path. The file name is the
`adapter_file` entry of `results`; it is null when the save failed, which does not invalidate
the run. `AdapterBank.load` reads the file back.

## Verify

Every file in the copied bundle matches its sha256 in `manifest.json`, and
`summary.json` has `"valid": true`.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `refusing to start: cannot record: model` | The model directory or its index is missing |
| `warning: git tree is dirty` | Uncommitted changes; commit or discard them and run again |
| MLX aborts about a missing default metallib | Step 1's copy was skipped |
| A2 latencies grow through each arm | The arrival rate exceeds what the node serves; lower `--rate` |

## Related

- [Design 0002: measurement runs and evidence bundles](../design/0002-measurement-and-evidence.md)
- [Reports](../reports/README.md)
- [Test the node](test.md)
