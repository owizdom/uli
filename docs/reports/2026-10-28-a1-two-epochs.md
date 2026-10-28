# A1 tuning round 1, two epochs, 2026-10-28

> Last updated: 2026-10-28

A1 tuning round 1 changed one variable, the epoch count from 1 to 2. The
adapter reached 86.2% on held-out Banking77 from the query alone, against the
base model's 73.8% with the full label list: +12.4 points. A1 fails against
the threshold the approver locked at +15 before this result existed. The run is
valid, the first valid A1 run. Frozen record.

## Run

| Item | Value |
|---|---|
| Evidence | [bundle](evidence/2026-10-28-a1-learning-2ep/manifest.json), 4 files, all sha256 match |
| Source | commit `1b2e2cea`, clean tree; head on completion positions and the 1 GiB cache cap by default |
| Time (UTC) | 02:00:02 to 08:21:08 |
| Machine | M1 Pro 16 GiB, thermal state nominal in every sample; AC power except about 41 minutes on battery, from 4.9 to 5.6 hours into the run |
| Data | 2,000 training and 500 held-out Banking77 rows, stratified, seed 0 (unchanged) |
| Training | 2 epochs, 4,000 micro-steps, 1,000 optimizer updates (accumulation 4), learning rate 1e-4, rank 8, `AdapterConfig.v1Targets` |
| Prompts and grading | Unchanged from the [first A1 run](2026-10-27-a1-learning.md) |
| Threshold | Adapter at least base plus 15 points, locked on 2026-10-28 at 07:36 UTC while this run trained (`c6b2494`) |
| Validity | valid: no sampler gap, no missing event |

## Results

| Measure | Value |
|---|---|
| Base accuracy, with the label list | 73.8% (369 of 500), identical to the first run |
| Adapter accuracy, query only | 86.2% (431 of 500) |
| Delta | +12.4 points |
| A1 verdict (at least +15 points, locked) | fail |
| Failed requests | 0 |

| Micro-steps | Mean loss |
|---|---|
| 1 to 100 | 1.551 |
| 401 to 500 | 0.443 |
| 1,901 to 2,000 | 0.246 |
| 2,001 to 2,100 | 0.114 |
| 2,901 to 3,000 | 0.167 |
| 3,901 to 4,000 | 0.143 |

## Training speed, idle Mac

No serving load runs during A1 training, so these are the rates of a Mac with
nothing else to do. Under serving load, A2 measured 15.1 tokens per second of
compute in the gaps.

| Measure | Value |
|---|---|
| Training wall time, 2 epochs | 20,354 s (5.65 hours) |
| Tokens trained | 280,526 |
| Training throughput | 13.8 tokens per second (14.2 in epoch 1, 13.4 in epoch 2) |
| Compute per micro-step, p50 / p90 / p99 | 4.97 / 6.55 / 8.10 s |
| One epoch, this run against the first run | 9,894 s against 14,465 s |

## Findings

1. The second epoch lifted the adapter from 79.0% to 86.2% [INFERENCE: the
   79.0% comes from the first run, which is invalid, so the 7.2-point step is
   indicative].
2. The gain is 2.6 points short of the locked threshold.
3. Mean training loss in epoch 2 stayed between 0.11 and 0.17 per 100
   micro-steps, so training had not converged at learning rate 1e-4.
4. An epoch took 32% less time than in the first run. The head on completion
   positions and the cache cap are the two changes between the runs
   [INFERENCE: the bundle cannot split the saving between them].
5. Kill criterion 1 allows one more tuning round and one task change. This
   round used epochs.
6. The bundle records no per-row predictions, so it cannot say which intents
   the adapter misses or whether misses are near-miss label strings. That is
   the evidence the choice of round 2 needs.

## Not established

1. Which intents account for the 69 misses.
2. Whether a third epoch, a higher learning rate, a higher rank, or more
   gated-delta targets closes the 2.6 points.
3. The base model's accuracy without the label list.
