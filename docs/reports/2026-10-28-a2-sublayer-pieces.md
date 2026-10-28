# A2 with sublayer pieces, 2026-10-28

> Last updated: 2026-10-28

The A2 run after tracks F8 and F9: every decoder layer is now two pieces each
way, every piece's time is recorded, and every sample carries system-wide
memory, swap, CPU and GPU fields. The longest piece p99 got worse, 0.83 s
against 0.25 s, and the update rate fell to 0.7 per minute. TTFT p99 now
passes. Typical pieces are short; the tail comes from the gated-delta mixer's
backward piece and from spikes under heavy system memory pressure. Frozen
record.

## Run

| Item | Value |
|---|---|
| Evidence | [bundle](evidence/2026-10-28-a2-serving-sublayer/manifest.json), 4 files, all sha256 match |
| Source | commit `be94de67`, clean tree; binary built at `9186266`, later commits docs only |
| Time (UTC) | 09:05:22 to 09:45:52 |
| Machine | M1 Pro 16 GiB, AC power; memory pressure warning in every arm, critical once in arm 3 |
| Load | 0.2 requests per second, 200 prompt and 64 output tokens, four 10-minute arms |
| Validity | valid |

## Verdicts

| Verdict | Head fix (`1b2e2cea`) | This run | Threshold |
|---|---|---|---|
| Longest piece p99 | 0.67 s (fail) | 0.83 s (fail) | at most 0.25 s |
| Updates per minute, slowest arm | 0.8 (fail) | 0.7 (fail) | at least 1.0 |
| TTFT p99, candidate | 26.99 s (fail) | 21.71 s (pass) | at most 23.56 s here |
| TTFT p50, candidate | 3.58 s (pass) | 4.03 s (pass) | at most 1.10 x baseline |
| Failed requests | 0 (pass) | 0 (pass) | 0 |

## Worst case and tail

| Measure | Value |
|---|---|
| Paired added wait, p50 / p90 / p99 / max | -0.04 / 0.99 / 4.17 / 4.59 s |
| Longest piece per micro-step, p50 / p90 / p99 | 0.29 / 0.50 / 0.83 s |
| Pieces over 0.25 s | 60 of 7,991 |
| Micro-steps, arm 1 / arm 3 | 28 / 33 |
| Compute per micro-step, p50 | 5.25 s |

| Piece | Count | p50 | p99 | Max | Over 0.25 s |
|---|---|---|---|---|---|
| Backward, gated-delta mixer | 1,464 | 0.081 s | 0.381 s | 0.696 s | 36 |
| Backward, gated-delta MLP | 1,464 | 0.029 s | 0.091 s | 0.440 s | 6 |
| Backward, attention mixer | 488 | 0.016 s | 0.093 s | 0.417 s | 1 |
| Backward, attention MLP | 488 | 0.029 s | 0.084 s | 0.203 s | 0 |
| Forward, gated-delta mixer | 1,464 | 0.032 s | 0.072 s | 0.421 s | 1 |
| Forward, other sublayers | 2,440 | 0.010 to 0.018 s | 0.027 to 0.085 s | 0.332 s | 1 |
| Head | 61 | 0.069 s | 0.391 s | 0.391 s | 10 |
| Update | 61 | 0.036 s | 0.829 s | 0.829 s | 4 |
| Embed | 61 | 0.013 s | 0.291 s | 0.291 s | 1 |

| System, per arm | Arm 0 | Arm 1 | Arm 2 | Arm 3 |
|---|---|---|---|---|
| Free memory, min / median | 21 / 80 MB | 16 / 94 MB | 15 / 79 MB | 16 / 108 MB |
| Worst memory pressure | warning | warning | warning | critical |
| Swap-outs (16 KiB pages) | 279,444 | 493,031 | 320,426 | 503,708 |
| GPU utilization, median | 92% | 92% | 91% | 91% |

## Findings

1. Sublayer pieces made typical pieces short: every kind has a median of
   0.081 s or less, and every forward kind a p99 of 0.085 s or less.
2. The longest piece per micro-step rose, from a median of 0.21 to 0.29 s.
   A micro-step now has 131 pieces instead of 67, so its longest piece is the
   maximum of more draws from the same heavy tails.
3. The gated-delta mixer's backward piece is the largest compute tail: 36 of
   the 60 pieces over 0.25 s, p99 0.381 s. It runs the recurrence through the
   differentiable ops path, because the fused kernel has no gradient.
4. Short pieces spike as well: embed (median 0.013 s) reached 0.291 s, the
   update (median 0.036 s) 0.829 s, the head 0.391 s. Those pieces touch
   memory used once per micro-step: the embedding table, the output head and
   the optimizer state [INFERENCE: under memory pressure their pages are
   compressed or swapped out between uses, and touching them again stalls].
5. The machine was under heavy memory pressure in every arm, the baseline
   arms included: free memory down to 15 to 21 MB, 4.6 to 8.3 GB swapped out (16 KiB pages)
   per arm, pressure critical once. Other applications were open during the
   run. The GPU was busy about 92% of the time even without training.
6. The update rate fails because serving leaves training little GPU time at
   this load on this machine (finding 5); training ran 28 and 33 micro-steps in
   two 10-minute arms.

## Next levers

| Problem | Lever |
|---|---|
| Gated-delta mixer backward tail | Split the mixer sublayer further: input projections and convolution, the recurrence by time chunk, and the output projection, each its own piece |
| Spikes under memory pressure | Run A2 with other applications closed, so the measurement separates uli's tail from the machine's; record free memory before the run |
| Update rate at 0.2 requests per second | Depends on the two above and on batched serving at M1 |

## Not established

1. How much of the tail remains on a machine without memory pressure.
2. Whether time-chunking the gated-delta backward keeps its pieces under
   0.25 s.
