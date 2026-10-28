# A2 on a quiet machine, 2026-10-28

> Last updated: 2026-10-28

The A2 run repeated with the same code as the
[sublayer A2 run](2026-10-28-a2-sublayer-pieces.md), on the same Mac with
5.8 GiB free at the start instead of under 0.2 GiB. Every A2 verdict passes. The longest piece
per micro-step has p99 0.136 s against 0.25 s, and no piece of 12,052 took
0.25 s or more. The machine swapped out nothing and stayed at normal memory
pressure. The update rate passes exactly at its threshold, 1.0 per minute in
the slowest arm. Frozen record.

## Run

| Item | Value |
|---|---|
| Evidence | [bundle](evidence/2026-10-28-a2-serving-quiet/manifest.json), 4 files, all sha256 match |
| Source | commit `a427c49c`, clean tree; the binary is the one built at `2ac7bfcb`, and the commits between are docs only |
| Time (UTC) | 18:06:47 to 18:47:12 |
| Machine | M1 Pro 16 GiB, AC power, thermal state nominal; 380,677 free pages (5.8 GiB) before the run |
| Load | 0.2 requests per second, 200 prompt and 64 output tokens, four 10-minute arms |
| Validity | valid |

## Verdicts

| Verdict | Sublayer run (`be94de67`) | This run | Threshold |
|---|---|---|---|
| Longest piece p99 | 0.83 s (fail) | 0.136 s (pass) | at most 0.25 s |
| Updates per minute, slowest arm | 0.7 (fail) | 1.0 (pass) | at least 1.0 |
| TTFT p99, candidate | 21.71 s (pass) | 18.62 s (pass) | at most 19.20 s here |
| TTFT p50, candidate | 4.03 s (pass) | 3.28 s (pass) | at most 3.74 s here |
| Failed requests | 0 (pass) | 0 (pass) | 0 |

## Pieces and tail

| Measure | Value |
|---|---|
| Longest piece per micro-step, p50 / p90 / p99 | 0.085 / 0.112 / 0.136 s |
| Pieces over 0.25 s | 0 of 12,052 |
| Pieces over 0.10 s | 159 of 12,052 |
| Micro-steps, arm 1 / arm 3 | 43 / 49 |
| Optimizer updates, arm 1 / arm 3 | 10 / 12 |
| Compute per micro-step, p50 | 4.32 s |
| Paired added wait, p50 / p90 / p99 / max | -0.06 / 0.10 / 0.35 / 0.56 s |
| Longest piece kind | backward in 88 micro-steps, head in 4 |

| Piece | Count | p50 | p99 | Max |
|---|---|---|---|---|
| Backward, gated-delta mixer | 2,208 | 0.076 s | 0.112 s | 0.136 s |
| Backward, gated-delta MLP | 2,208 | 0.027 s | 0.038 s | 0.067 s |
| Backward, attention mixer | 736 | 0.015 s | 0.022 s | 0.037 s |
| Backward, attention MLP | 736 | 0.027 s | 0.038 s | 0.053 s |
| Forward, gated-delta mixer | 2,208 | 0.030 s | 0.045 s | 0.062 s |
| Forward, other sublayers | 3,680 | 0.009 to 0.017 s | 0.015 to 0.033 s | 0.042 s |
| Head | 92 | 0.065 s | 0.087 s | 0.087 s |
| Update | 92 | 0.008 s | 0.075 s | 0.075 s |
| Embed | 92 | 0.013 s | 0.030 s | 0.030 s |

| System, per arm | Arm 0 | Arm 1 | Arm 2 | Arm 3 |
|---|---|---|---|---|
| Free memory, min / median | 58 / 111 MB | 57 / 589 MB | 574 / 1,277 MB | 57 / 572 MB |
| Worst memory pressure | normal | normal | normal | normal |
| Swap-outs (16 KiB pages) | 0 | 0 | 0 | 0 |
| GPU utilization, median | 92% | 92% | 92% | 92% |

## Findings

1. A2 passes on a Mac without memory pressure. With the code unchanged, the
   longest piece p99 fell from 0.83 s to 0.136 s when swap-outs fell from
   4.6 to 8.3 GB per arm to zero.
2. The tail in the sublayer run came from memory pressure. The gated-delta
   mixer backward, the largest compute piece, has p99 0.112 s and max
   0.136 s here, against p99 0.381 s and max 0.696 s under pressure.
3. The update rate has no margin: arm 1 made exactly 10 updates in 10
   minutes. Serving keeps the GPU busy about 92% of the time at this load, so
   training gets little GPU time.
4. Time-chunking the gated-delta backward (design 0003 amendments 16 to 22)
   is not needed for the piece bound on a quiet machine. It adds compute per
   micro-step [INFERENCE: the design estimates 0.4 to 0.7 s], which would put
   the update rate below 1.0 per minute at this load.
5. Added wait p99 0.35 s exceeds the longest piece, because one-request
   serving lets a delay pass on to queued requests. Batched serving at M1 is
   the lever named in the M0 go or no-go report.

## Not established

1. A second quiet-machine run; the update-rate verdict rests on one run at
   its threshold.
2. How much free memory the bound needs; this run started with 5.8 GiB free.
3. Behaviour on a Mac with more memory or a different chip.
