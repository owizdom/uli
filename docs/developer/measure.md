# Run a measurement

> Last updated: 2026-10-29

How to run one of the `uli-bench` measurements on the real model and turn its
evidence bundle into a report. The rules every run follows are in
[design 0002](../design/0002-measurement-and-evidence.md).

## Prerequisites

1. The node builds; see [Build the node](build.md).
2. The Qwen3.5-9B artifact in `~/.uli/models/Qwen3.5-9B-MLX-4bit-mtp`.
3. For every run except `a3-memory`: the Banking77 splits in
   `~/.uli/data/banking77/`, made by `python3 -I demo/banking77/prepare.py`. `a3-memory` loads them
   too, for its training examples.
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

   Replace `a3-memory` with `a1-learning` or `a2-serving`. The EngineV2 runs are in
   [Runs on EngineV2](#runs-on-enginev2) below. Optional flags:
   `--seed N`, `--epochs E` and `--decay-epochs D` (A1), `--minutes M` and `--rate R` (A2, default
   0.2 requests per second, the spec rate for M0 and M1), `--cache-limit-mb N`. A2 runs under 10 minutes per arm are marked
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

### Runs on EngineV2

`--engine m0|v2` picks the serving loop. The default is `m0`, the M0 `Scheduler`, and its
evidence is unchanged apart from the `engine` entry in `metadata.json`. `--engine v2` runs the
same procedure through `EngineScheduler` (`node/Sources/ULINode/EngineScheduler.swift`) on
EngineV2, with the training gate `TrainingGate.live()`. Design 0004 section 8.1 defines the runs:

| Command | What it does |
|---|---|
| `uli-bench a1-grade --engine v2 --adapter FILE` | Imports the saved adapter into a scratch `AdapterStore` as `banking77`, then grades the 500 held-out rows in windows of 8: the base with the label list, the adapter by name with the query only. Passes at adapter accuracy at least base plus 15 points. Records the adapter's sha256 as `adapter_sha256` |
| `uli-bench a1-equivalence --engine v2 --steps 200` | Runs the first `--steps` micro-steps of A1's training twice from the same initial adapter (`--seed`, `--epochs`, `--decay-epochs` as for A1): by calling `Trainer.microStep` directly, then through `EngineScheduler` idle calls with no request. Passes only when every loss and every adapter array match bit for bit over at least 200 micro-steps, the design's bar; a shorter `--steps` run fails `steps_compared` |
| `uli-bench a2-serving --engine v2` | The A2 procedure on EngineV2, at the spec rate of 0.2 requests per second. `--minutes 2` is the pilot of two 2-minute arms per pair; `--minutes 10` is the full run |
| `uli-bench a3-memory --engine v2` | Serving only, then serving plus a trainer past one update, through `EngineScheduler` |

`a1-grade` and `a1-equivalence` refuse `--engine m0`, and `a1-learning` refuses `--engine v2`.
`a1-equivalence` compares float32 bit patterns of each array, so NaN equals the same NaN and
negative zero differs from zero (`Equivalence.compare` in `node/Sources/ULIMeasure/Engine.swift`).
The idle-call run stops after the requested micro-step and drops the next, partly done one, which
changes neither the adapter nor the counters; `idle_run_micro_steps_past_requested` records any
micro-step that finished anyway and fails the run if it is above 0. The idle-call pass trains under
a gate that checks MLX headroom alone (`RunContext.mlxHeadroomOnlyGate` in
`node/Sources/uli-bench/Support.swift`; design 0004 amendment 7), because the run compares
arithmetic and not gate policy: system memory pressure from other apps would stall it without
changing a bit. `metadata.json` records it as `engineConfig.gate.policy` `mlx-headroom-only`, with
`headroomBytes` and no pressure, free-memory or swap threshold. If MLX headroom is short for 5
minutes in a row the run ends invalid. Every other run keeps `TrainingGate.live()`.

`a2-serving --engine v2` trains for a warm-up between its two serving warm-up requests and arm 0
(`runTrainingWarmup` in `node/Sources/uli-bench/A2.swift`; section 10.6 of
[design 0004](../design/0004-m1-adapter-serving-on-enginev2.md)). A throwaway adapter `a2-warmup`,
made with the arms' adapter config and seed, trains on the arms' examples and training config through
idle calls with no request in flight. The warm-up ends when a micro-step has applied one optimizer
update, then detaches the trainer and removes the adapter. If no update completes within 300 s
(`TrainingWarmup.timeoutSeconds`) the run ends at once with exit code 2 and the validity reason
`run aborted: training warm-up: no optimizer update after N s (limit 300 s), M micro-steps`, where an update that ends after the limit does not count. The warm-up's micro-steps end
before the first `arm_start`, so no arm summary or verdict counts them; they do appear as
`micro_step_start` and `micro_step_end` events. `a2-serving --engine m0` has no warm-up and its
evidence is unchanged.

Evidence added on EngineV2 (design 0004 section 8.2):

| File | Field |
|---|---|
| `metadata.json` | `engine` (`m0` or `enginev2`) and, on EngineV2, `engineConfig`: `backend`, `kvBytes`, `kvDType`, `maxConcurrentRequests`, `prefillChunkSize`, `maxPrefillRowsPerStep`, `prefixCache` (`off`), `mtpInactiveReason`, `maxAdaptersPerBatch` and the `gate` thresholds; `a1-equivalence` records `gate` as `policy` `mlx-headroom-only` and `headroomBytes` |
| `events.jsonl.gz` | `gate_skip` events, one per change of refusal reason, with the reason in `reason` and `skips_total`, `idle_calls`, `pieces_run` in `values`. `idle` events, one per second at most, with the idle calls, pieces run and skips in that second. A piece that runs between two refusals clears the reason, so the next refusal logs again. The bench reads the node's counters every 250 ms (`EnginePoller`), so a reason that changes twice inside one reading logs once |
| `summary.json` | `a2-serving` results carry `training_warmup`: `micro_steps`, `optimizer_updates`, `seconds` (wall, from attach to detach), `longest_piece_seconds` and `longest_piece_kind` (the kind label), and `update_piece_seconds` (the longest `update` piece of any warm-up micro-step); the field is absent on `m0`. `a2-serving` arms carry `engine`: `idle_calls`, `pieces_run`, `skips_by_reason`, `idle_fraction` (share of the arm with no request outstanding), `untargeted_forward_count` and `packed_prefill_groups`. Every EngineV2 run carries `engine_final_counters` |
| validity | A run with an untargeted forward or a packed prefill group is invalid (`Validity.evaluate`) |

Not yet recorded: `engine_first_token_offset_ns` on request events. It comes from
`usage.timing.firstTokenNanos`, which `EngineScheduler.usage(of:)` keeps internal, so `uli-bench`
cannot read it.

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
| `a2-serving --engine v2` ends with `run aborted: training warm-up: no optimizer update` | The warm-up trained for 300 s with no update; the `gate_skip` events name the reason the gate refused (usually `pressure` or `swapping`) |
| `a1-equivalence` ends with `idle-call training stalled` | The gate refused for 5 minutes. It checks MLX headroom only, so the `gate_skip` events name `mlxHeadroom`; close other apps and run again |

## Related

- [Design 0002: measurement runs and evidence bundles](../design/0002-measurement-and-evidence.md)
- [Reports](../reports/README.md)
- [Test the node](test.md)
