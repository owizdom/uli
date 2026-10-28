# A1 tuning round 2, three epochs with decay, 2026-10-28

> Last updated: 2026-10-28

A1 tuning round 2 trained for 3 epochs, with the learning rate held at 1e-4
for epochs 1 and 2 and decayed linearly to zero across epoch 3. The adapter
reached 91.2% on held-out Banking77 from the query alone, against the base
model's 73.8% with the full label list: +17.4 points. A1 passes. The
approver locked the +15 threshold before round 1's result existed. The run is valid.
Frozen record.

## Run

| Item | Value |
|---|---|
| Evidence | [bundle](evidence/2026-10-28-a1-learning-3ep-decay/manifest.json), 4 files, all sha256 match; the trained adapter stays out of the docs |
| Source | commit `2ac7bfcb`, clean tree; patches `0001`, `0002` and vendor pins recorded in `metadata.json` |
| Time (UTC) | 10:04:52 to 17:50:51 |
| Machine | M1 Pro 16 GiB, AC power and thermal state nominal at start and end; memory pressure normal in 55,875 samples and warning in 38, never critical; 15,900 pages (16 KiB) swapped out over the run |
| Data | 2,000 training and 500 held-out Banking77 rows, stratified, seed 0 (unchanged) |
| Training | 3 epochs, 6,000 micro-steps, 1,500 optimizer updates (accumulation 4), rank 8, `AdapterConfig.v1Targets`; learning rate 1e-4 through micro-step 4,000, then `1e-4 x (6000 - m + 1) / 2000` at micro-step m, applied at each update |
| Prompts and grading | Unchanged from the [first A1 run](2026-10-27-a1-learning.md) |
| Threshold | Adapter at least base plus 15 points, locked on 2026-10-28 (`c6b2494`) |
| Validity | valid: no sampler gap, no missing event |

## Results

| Measure | Value |
|---|---|
| Base accuracy, with the label list | 73.8% (369 of 500), identical to rounds 0 and 1 |
| Adapter accuracy, query only | 91.2% (456 of 500) |
| Delta | +17.4 points |
| A1 verdict (at least +15 points, locked) | pass |
| Failed requests | 0 |

| Micro-steps | Mean loss | Learning rate |
|---|---|---|
| 1 to 100 | 1.545 | 1e-4 |
| 1,901 to 2,000 | 0.241 | 1e-4 |
| 3,901 to 4,000 | 0.128 | 1e-4 |
| 4,001 to 4,100 | 0.054 | 1e-4 falling to 9.5e-5 |
| 4,901 to 5,000 | 0.030 | about 5e-5 |
| 5,901 to 6,000 | 0.009 | 5e-6 falling to 5e-8 |

The events record the rate at every micro-step: 1.0e-4 at micro-step 4,000,
9.985e-5 at micro-step 4,004 (the first decayed update), 4.985e-5 at
micro-step 5,004, and 5.0e-8 at micro-step 6,000 (the last update).

## Misses

| Measure | Base | Adapter |
|---|---|---|
| Wrong completions | 131 | 44 |
| Completions that are not one of the 77 labels | 9 | 5 |
| Rows both miss | 26 | 26 |

The adapter fixes 105 of the base's misses and misses 18 rows the base gets
right. Its misses are neighbouring intents. No label accounts for more than 3.
The most frequent pairs are top-up intents (`automatic_top_up` answered as
`top_up_limits` or `top_up_by_cash_or_cheque`), transfer states
(`balance_not_updated_after_bank_transfer` answered as `pending_transfer`), and
declined against failed transfers. Its 5 off-label completions are near-miss
strings, such as `pending_card` for `pending_card_payment` and
`why_verify_source_of_funds` for `verify_source_of_funds`.

## Training speed, idle Mac

| Measure | Value |
|---|---|
| Training wall time, 3 epochs | 25,673 s (7.13 hours) |
| Tokens trained | 420,789 |
| Training throughput | 16.4 tokens per second, the same in every epoch |
| One epoch | 8,552 to 8,567 s, against 9,894 s in round 1 |
| Compute per micro-step, p50 / p90 / p99 | 4.35 / 4.72 / 5.98 s |

## Comparison with round 1

Both rounds draw the same data in the same order: the token count of every one
of the first 4,000 micro-steps matches. They do not compute the same
trajectory. Round 1 ran at `1b2e2cea` with 67 pieces per micro-step; round 2
runs sublayer pieces, 131 per micro-step. The losses agree on the first 4
micro-steps and differ from the fifth, the first after an optimizer update
[INFERENCE: the sublayer split changes the order of floating-point
accumulation in the backward pass, and the difference grows through training].
Mean loss in micro-steps 3,901 to 4,000 was 0.128 here against 0.143 in round 1.

## Findings

1. A1 passes: +17.4 points against the locked +15, on a valid run.
2. Loss in epoch 3 fell from 0.128 to 0.009 per 100 micro-steps as the rate
   decayed; round 1's epoch 2 stayed between 0.11 and 0.17 at a constant rate.
3. Accuracy rose 5.0 points from round 1's 86.2%. The bundle cannot split
   that gain between the third epoch and the decay. The two rounds' first
   two epochs are not bit-identical, so round 1's 86.2% is the nearest
   available epoch-2 figure, not a checkpoint of this run.
4. The adapter's misses are near neighbours in the label set, not format
   failures: 5 of 44 are off-label strings, against 9 of 131 for the base.
5. An epoch took 13% less time than in round 1 [INFERENCE: sublayer pieces and
   round 1's 41 minutes on battery are the two differences; the bundles cannot
   split the saving between them].
6. Kill criterion 1 can no longer be met in M0: A1 passed within the two
   tuning rounds, with no task change.

## Not established

1. Accuracy after epoch 2 of this run; no checkpoint was scored.
2. Whether the result holds for another seed or another split.
3. The adapter trained under serving load; A1 trains on an idle Mac, and A2
   measures training under load separately.
