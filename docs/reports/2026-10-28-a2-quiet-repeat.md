# A2 on a quiet machine, repeat, 2026-10-28

> Last updated: 2026-10-28

The repeat of the [quiet-machine A2 run](2026-10-28-a2-quiet-machine.md),
which the approver required before closing M0 because the first run's update
rate sat exactly at its threshold. Every A2 verdict passes again. The longest
piece per micro-step has p99 0.130 s, and the slowest arm made 1.1 optimizer
updates per minute. Frozen record.

## Run

| Item | Value |
|---|---|
| Evidence | [bundle](evidence/2026-10-28-a2-serving-quiet-repeat/manifest.json), 4 files, all sha256 match |
| Source | commit `b0db4330`, clean tree; the binary is the one built at `2ac7bfcb`, and the commits between are docs only |
| Time (UTC) | 19:10:26 to 19:50:51 |
| Machine | M1 Pro 16 GiB, AC power, thermal state nominal; 233,446 free pages (3.6 GiB) before the run |
| Load | 0.2 requests per second, 200 prompt and 64 output tokens, four 10-minute arms |
| Validity | valid |

## Verdicts

| Verdict | First quiet run (`a427c49c`) | This run | Threshold |
|---|---|---|---|
| Longest piece p99 | 0.136 s (pass) | 0.130 s (pass) | at most 0.25 s |
| Updates per minute, slowest arm | 1.0 (pass) | 1.1 (pass) | at least 1.0 |
| TTFT p99, candidate | 18.62 s (pass) | 18.06 s (pass) | at most 18.44 s here |
| TTFT p50, candidate | 3.28 s (pass) | 3.23 s (pass) | at most 3.67 s here |
| Failed requests | 0 (pass) | 0 (pass) | 0 |

## Pieces and tail

| Measure | First quiet run | This run |
|---|---|---|
| Longest piece per micro-step, p50 / p90 / p99 | 0.085 / 0.112 / 0.136 s | 0.086 / 0.106 / 0.130 s |
| Pieces over 0.25 s | 0 of 12,052 | 0 of 12,183 |
| Gated-delta mixer backward, p50 / p99 / max | 0.076 / 0.112 / 0.136 s | 0.076 / 0.114 / 0.130 s |
| Optimizer updates, arm 1 / arm 3 | 10 / 12 | 11 / 12 |
| Paired added wait, p50 / p90 / p99 / max | -0.06 / 0.10 / 0.35 / 0.56 s | -0.02 / 0.28 / 0.68 / 0.79 s |
| Swap-outs, every arm | 0 | 0 |
| Worst memory pressure | normal | normal |
| GPU utilization, median per arm | 92% | 92% |

## Findings

1. The quiet-machine result repeats: both runs pass every verdict, with the
   longest piece p99 within 6 ms and no piece reaching 0.25 s.
2. The update rate passes in both runs, at 1.0 and 1.1 per minute. The margin
   stays small, because serving keeps the GPU about 92% busy at this load.
3. Paired added wait p99 rose from 0.35 to 0.68 s with the longest piece
   unchanged [INFERENCE: one-request serving lets a delay pass on to the
   requests queued behind it, which depends on the arrival schedule]. A2's
   TTFT verdicts pass in both runs; batched serving at M1 is the named lever.

## Not established

1. The free memory below which the bound fails; the two runs started with
   5.8 and 3.6 GiB free and both pass.
2. Behaviour on a Mac with more memory or a different chip.
