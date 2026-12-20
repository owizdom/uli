# Journal

> Last updated: 2026-12-20

Snapshot first, then an append-only log. The snapshot is rewritten at every
milestone; log entries are never edited.

## Snapshot

| Field | Value |
|---|---|
| Phase | Phase 0 wave 25 closed 2026-11-03: audit R12 of waves 23 and 24 (four Opus area reviewers, verifiers, mutation passes, four rounds), 23 in-scope findings and 5 later ones fixed test first; design 0009 amended with D9 to D12 and MX15 to MX20. Waves 22 to 24 closed 2026-11-02; M3 closed 2026-10-31; M4 paper drafted; M0 to M2 closed; F11 parked |
| Built | M0 core; M1 on EngineV2; M2 hub, CLI, checkpoint and resume; M3 provider patches `0000` to `0003`, hosted scheduler and node; Phase 0 wave 22: `uli mcp`, `skills/uli/SKILL.md`, the job id rule on hub and node. At `e2ca987`: 310 node tests and all 7 hub packages pass, 0 skipped; wave 23 (private alpha readiness): tester keys and owners, `uli tester`, `uli_eval` system, release, install and health scripts, tester quickstart and terms; wave 24 (usage metrics): counts and timings per tester, exact chat tokens, tokens trained through checkpoints, node kind, `uli stats`. Wave 25 at `bb04299`: every chat that passes the key check writes an event, the job keeps its node kind, `uli stats` counts a job on its end day and skips unreadable lines outside the range; 241 hub tests, node hub and checkpoint tests 38, health 6, release 6, all passing, 0 skipped |
| Next action | None. Parked 2026-12-20 by the approver: training works and there is no demand for training jobs yet. Reopen only on the approver's word. The roadmap's Now items 9 to 13 were not started. |
| Blockers | None |
| Pins | Node: `mlx-swift-lm` `aee6ebb6` plus patches `0001` to `0003`, `mlx-swift` `eedca444`. Provider: d-inference `6ffeaf06c` plus patches `0000` to `0003`, its `mlx-swift-lm` `7933a0fa` plus the rebased set |

## Log

### 2026-10-27

- Name chosen: uli, the Igbo art of drawing temporary designs on skin and
  walls with dye from the uli plant. The design sits on an unchanged surface
  and fades within about a week, as a LoRA adapter sits on an unchanged base.
- Research frozen in
  [the gap and prior-art report](reports/2026-10-27-darkbloom-gap-and-prior-art.md).
- License boundary found: d-inference is proprietary, the `mlx-swift-lm` fork
  holding EngineV2 is MIT. Spec section 4.7 records the rules that follow.
- The development Mac has 16 GB; every Darkbloom catalog model has a 24 GB
  floor. v1 targets Qwen3.5-9B (6.11 GB) on uli's own node.
- The separate "measurement day" was dropped: M0's acceptance tests are the
  measurement, and its kill criteria decide go or no-go before the hub is built.

- Spec 0001 approved by Wisdom Okechukwu with D1 to D5 as recommended.
  Wave 0 started: four scouts on section 10, reference checkouts of the
  three pinned MLX repositories, and the Qwen3.5-9B artifact download.
- Wave 0 done. Answers in
  [the wave 0 report](reports/2026-10-27-wave0-scout-answers.md). The
  orchestrator re-checked each load-bearing claim against source.
- Found: the pinned Qwen3.5 text forward cannot be trained (always the Metal
  gated-delta kernel, which has no gradient). Fix is patch `0001`, one line.
- Found: EngineV2 has no public step or idle hook; M1 needs patch `0002`.
- Spec 0001 corrected without changing any goal: SwiftPM pins, the training
  path, the adapter targets, the patch rule (D2 now uses a local `vendor/`
  checkout), the 6.09 GB weight size, and A1's sampling rule.
- Wave 1 done. `scripts/bootstrap.sh` ran in 2 min 32 s: `mlx-swift-lm` at
  `aee6ebb6` plus patch `0001` (one line in `Qwen35.swift`, the only change in
  the vendor diff), `mlx-swift` at `eedca444`, and `mlx.metallib` built.
- First `swift build` of `node/` against the seam contract: `Build complete!`
  in 172 s, 0 errors.
- Track T2 (test-writer, `claude-sonnet-5-5`) landed the Banking77 tool:
  13 tests pass with 0 skipped on the orchestrator's re-run; the real run gives
  2,000 training rows (75 labels x 26, 2 x 25) and 500 held-out rows
  (38 x 7, 39 x 6), byte-identical across runs. Data stays in `~/.uli/data/`.
- Qwen3.5-9B artifact downloaded; shard sizes match the Hugging Face listing.
- Track T1 (test-writer, `claude-sonnet-5-5`) landed 25 tests in two targets
  and `scripts/test-node.sh`. Orchestrator re-run: 25 run, 0 skipped, 1 pass
  (patch 0001), 24 fail on `unimplemented` (22 at `AdapterBank.init`, 2 at
  `BaseModel.load`).
- Patch 0001 proven necessary: with it reversed, the backward pass crashed on
  `[Primitive::vjp] Not implemented for CustomKernel`; restored, it passes.
- Design 0001 amended from T1's contract gaps: adapter arrays live outside the
  model's parameter tree, `alreadyInstalled`, thread-safe counters, stop-token
  semantics, micro-step timestamps. Red run unchanged after the amendment.
- Track I2 (implementer, `claude-sonnet-5-5`): `BaseModel.load`, the adapter
  layer and `AdapterBank`. Orchestrator re-run: 25 run, 0 skipped, 8 pass; the
  17 issues are all `Trainer.init` or `CompletionHandle.value` stubs (I3, I1).
  The acceptance tests now load the real model and reach the scheduler stub.
- I2's throwaway measurement on the real model (debug build): load 6.55 s;
  active memory 5,038 MB after load and unchanged after `AdapterBank` install;
  one rank-8 adapter adds 304 arrays, 64.5 MB.
- Orchestrator fixes outside I2's files: `node/Package.swift` adds the
  `Tokenizers` product (swift-transformers 1.3.3, the version the pin resolves),
  needed by `#huggingFaceTokenizerLoader`. One test check in
  `AdapterBankTests.swift` asserted the new layer is not a `QuantizedLinear`,
  which contradicts the design's subclass rule; it now compares exact types.
- For the M0 review: `AdapterBank.replace` reports a key or shape mismatch as
  `ULIError.unimplemented`, and `withBound` binds an unknown id with the
  default scale.
- Design 0002 (measurement runs and evidence bundles, modelled on Darkbloom's
  evidence layout) approved by Wisdom Okechukwu; I4 builds it after I1 and I3.
- Track I1 (implementer, `claude-sonnet-5-5`) merged as the scheduler loop and
  greedy generation. Orchestrator re-run in its worktree: 23 fast tests, 0
  skipped, 10 pass; every remaining issue is the `Trainer.init` stub.
  I1 detaches the job on any micro-step error, not only `jobFinished`.
- `ULIMeasure` library and test targets added for track I4 (design 0002);
  I4 started in `~/Desktop/code/uli-wt/i4-measure`.
- Track I3 (implementer, `claude-sonnet-5-5`) merged as the trainer. With I1,
  I2 and I3 together on `main`, the fast suite is green for the first time:
  23 tests, 0 skipped, 0 issues, 10.3 s (`scripts/test-node.sh --filter
  ULINodeTests`).
- I3 choices outside the spec, for the M0 review: AdamW weight decay 0.01 (the
  pinned default) applies to the adapter arrays; the job's last micro-step
  flushes a partial accumulation.
- First real-model run, `scripts/test-node.sh --filter ULIAcceptanceTests` at
  `58e4b7b` on the M1 Pro 16 GB: 2 tests, 0 skipped, both pass in 196.5 s.
  A3 (trainer past one optimizer update while serving stays within the 1.0 GB
  peak and no-copy thresholds) passed in 35.3 s; A5 (20 prompts, first 64 tokens
  identical with a trainer attached mid-job) passed in 161.2 s. The tests assert
  thresholds only; the measured values come from the `a3-memory` bundle
  (design 0002) once I4 lands.
- Track R1 started: independent review of the M0 core by the `reviewer` agent,
  briefed with the spec, design and code only.
- Track I4 (implementer, `claude-sonnet-5-5`) merged: `ULIMeasure` (evidence
  bundles, probes, 500 ms sampler, statistics, Poisson schedule, verdicts) and
  `uli-bench` runs `a1-learning`, `a2-serving`, `a3-memory`. Orchestrator re-run:
  28 tests, 0 skipped, all pass. I4's choices are recorded in each run's
  `summary.json` (A1 prompt format, the added-wait definition, A3 assumes Adam
  state is 2x adapter bytes).
- Risk from I4: A2 at 0.5 requests per second with 64 output tokens saturates a
  one-request-at-a-time scheduler if decode is under about 32 tokens per second.
  Decided after `a3-memory` measures the decode rate.
- Checked on the real tokenizer (throwaway test, deleted): `<|im_start|>` and
  `<|im_end|>` in prompt text encode to the single ids 248045 and 248046, and
  `encode` adds no extra tokens with or without `addSpecialTokens`. The A1
  training text is therefore tokenized as intended.
- `node/Package.swift`: `uli-bench` now declares `MLXLMCommon`, which it imports.
- Every measurement uses a release build (`swift build -c release`).
- First evidence bundle: [A3 memory run](reports/2026-10-27-a3-memory.md).
  Peak added 1.19 GB fails the tentative 1.0 GB; active added 258 MB passes.
  Micro-steps of one 64 to 73 token example take 2.5 to 7.8 s; decode is about
  30.5 tokens per second. Ran on battery power.
- Review R1 (`reviewer`, `claude-opus-5-5`): no crash, data loss or corruption
  found. In scope: F1 one-request serving saturates A2's load (now confirmed by
  the measured decode rate); F2 the scheduler never runs spec 4.2's memory
  check; F3 `AdapterBank` evaluates on the caller's thread; F4 `detachJob`
  returns while a micro-step runs. Twelve out-of-scope follow-ups recorded in
  the review output; none start another round.
- Approver decision: M0 runs A2 at 0.2 requests per second; 0.5 stays the
  target for M1 with batched serving. Spec 0001 test A2 amended.
- Exploratory profile (throwaway `uli-bench` command, release build at
  `2a373e1`, battery power; not an evidence bundle, so not citable in a report
  or the paper). Forward in eval mode: 0.24, 0.67, 1.76 s at 16, 65, 256 tokens.
  Forward in training mode (gated-delta ops path): 0.35, 1.2 to 1.7, 4.4 to 5.1 s.
  Full micro-step: 0.89, 2.6 to 4.3, 32 to 49 s; peak 10.7 GB at 256 tokens.
  Backward dominates and grows faster than linearly in sequence length.
  Layer-granular stepping at about 100 ms per layer piece fits the 250 ms kill
  line [INFERENCE]. A differentiable gated-delta Metal kernel is a candidate
  speed-up.
- Fix track F (implementer, `claude-sonnet-5-5`) merged in three commits:
  F2 memory check before each micro-step (default headroom 1.5 GB,
  `memorySkips`), F4 `detachJobAndWait`, F3 documented. Each fix had a
  regression test shown red first. Orchestrator re-run: 26 fast tests, 0
  skipped, all pass. `uli-bench a2-serving --rate` defaults to 0.2.
- A1 (`uli-bench a1-learning`) started at `6a85a9a` on a clean tree; the fix
  track's and the orchestrator's tiny-model test runs shared the GPU with it for
  a few minutes, which can only affect its wall-time figure.
- Design 0003 (layer-granular stepping) proposed.
- Design 0003 moved to In progress on the approver's "keep building"; patch
  `0002` interface fixed (`LayerwiseLanguageModel`); the M1 idle hook is now
  patch `0003`. Track P started in `~/Desktop/code/uli-wt/p0002-layerwise` with
  its own library clone, so `main`'s vendor checkout stays untouched during A1.
- Track P (implementer, `claude-sonnet-5-5`) merged: patch `0002` adds
  `LayerwiseLanguageModel` to Qwen3.5 (50 lines, one file); its test shows the
  layer-by-layer composition bitwise equal to the full forward in eval mode at
  lengths 7 to 40 and within 1e-3 in training mode. Red was a compile error.
  The patch applies cleanly on a fresh pin plus `0001`. `main`'s vendor checkout
  re-bootstrapped with both patches while A1 ran from its already-loaded binary.
  Orchestrator re-run on `main`: 30 fast tests, 0 skipped, all pass.
- Contract: `Trainer.advance(shouldYield:)` stub and `MicroStepReport.pieces`,
  `longestPieceNanos` added (`2eb4acf`).
- Track T3 (test-writer, `claude-sonnet-5-5`) landed 5 tests for design 0003.
  Orchestrator re-run: 35 run, 0 skipped, 30 pass, the 5 new ones fail on the
  stub or on the old one-piece reports. Design 0003 amended with T3's yield
  semantics. The preemption test is timing-based and may be sensitive to load.
- Track I5 (implementer, `claude-sonnet-5-5`) merged: `Trainer.advance` as a
  resumable state machine of 2L + 2 pieces and the scheduler's one-piece
  training unit. Orchestrator re-run: 35 tests, 0 skipped, all pass, including
  the five design 0003 tests (preemption test 7.1 s). Trainer and scheduler
  architecture pages rewritten to the as-built mechanism. Design 0003 marked
  Implemented with I5's additions recorded as amendments 5 to 7.
- The first A1 run (started at `6a85a9a`) was stopped after 2 h 30 min without
  a bundle. The Mac entered "Low Power Sleep" at 17:48:59 on battery at 1 per
  cent and slept 2,755 s (`pmset -g log`), so the run's sampler stream had a
  46-minute gap and design 0002 rule 3 would mark it invalid. Runs now go on
  AC power, in the order A3, A2, A1, all from the code with layer-granular
  stepping.
- A3 re-run at `ed6ffff` with layer-granular stepping, AC power, clean tree:
  valid, all three verdicts pass; peak added 0.20 GB (was 1.19 GB); active
  added 200 MB. Its micro-step durations (25 to 34 s) span the serving that ran
  between pieces, so they do not measure compute or wait.
- Found before running A2: its added-wait metric and micro-step verdicts use
  whole micro-step spans, which now include suspended time. Fix: record
  `computeNanos` and piece counts, judge waits by the longest piece, and measure
  added wait as each candidate request's TTFT minus its paired baseline
  request's TTFT (paired arms share schedule and prompts).
- Approver decision: A2 judges longest-piece p99 at most 0.25 s, and TTFT p99
  at most baseline p99 plus longest-piece p99 plus 100 ms. Spec 0001 amended.
- A3 and A2 started from `8840628` (release, AC power, clean tree). Review R2
  of wave 5 started, read-only, with no builds or tests while A2 measures.
- Review R2 (`reviewer`, `claude-opus-5-5`, read-only, no execution): the
  piecewise backward is the whole-sequence gradient by trace (masks, cotangent
  flow, per-layer keys, training mode, gated-delta state), and the A2 bench
  matches the amended spec row. In scope: R2-1 detach or re-attach while a
  micro-step is suspended (not in flight) leaves it suspended, breaking design
  0003 amendment 5; R2-2 the piecewise-gradient test compares adapters after one
  bias-corrected AdamW step, which sees only gradient signs; R2-3 the end-of-step
  update in `finish` is neither a yield point nor counted in `longestPieceNanos`,
  so A2's piece verdict can understate the worst wait; R2-4 `scheduler.md`
  invariants 3 and 7, `trainer.md` item 8 (`computeNanos`), and design 0003's
  status line. Seven out-of-scope follow-ups recorded in the review output.
- Plan: let the running A2 finish (its piece sizes inform R2-3), start A1, fix
  R2-1 to R2-4 with regression tests, then re-run A2 for the citable result.
- A3 and A2 at `8840628e`, both valid: [report](reports/2026-10-27-layered-a3-a2.md).
  A3 passes all verdicts (peak added 0.203 GB). A2: 0 failures, TTFT p50 and
  p99 pass; longest piece p99 1.04 s fails 0.25 s; 0.8 updates per minute fails
  1.0. Paired added wait p50 -0.03 s, p99 0.56 s. Pieces under load run 2 to 4
  times their training-alone length; thermal nominal throughout; MLX buffer
  cache 0.68 to 7.04 GB.
- A1 started from `b015a3a` (binary built at `8840628`; later commits are
  docs only).
- Fix track F6 (implementer, `claude-sonnet-5-5`) merged in three commits:
  R2-1 discard of a suspended micro-step on detach or attach, on the loop
  thread; R2-2 a raw-gradient test against a whole-sequence reference, shown
  sensitive (a doubled layer gradient fails it while the old test still passes;
  measured difference 0 on the tiny model); R2-3 the update is its own last
  piece, so a micro-step has 2L + 3 pieces; diagnostics `longestPieceKind` and
  `uli-bench --cache-limit-mb`; R2-4 docs corrected. Each fix was red first.
  Orchestrator re-run on `main`: 74 tests, 0 skipped, all pass. F6 disclosed
  one read-only `git status` against its brief; nothing changed.
- `docs/architecture/overview.md` added; its description of the update piece
  now matches the code.
- Wave 6 chained: a separate release build (`--scratch-path .build-wave6`,
  so A1's running binary is untouched) waits for A1 to exit, then runs A2 twice
  in a row: without a cache cap, and with `--cache-limit-mb 1024` (A2's MLX
  buffer cache peaked at 7.04 GB).
- A1 at `b015a3a9`: [report](reports/2026-10-27-a1-learning.md). Invalid under
  design 0002 rule 3 (2 sampler gaps, longest 2.21 s). Indicative: base 73.8%
  with the label list, adapter 79.0% query only, +5.2 points against the
  tentative +15; training loss 1.55 to 0.26 over 2,000 micro-steps; 14,465 s of
  training. Kill criterion 1 is not reached: no tuning round has run.
- A2 at `403e5d0f` without a cache cap, valid: longest piece p99 1.22 s and
  0.8 updates per minute fail again; paired added wait p50 -0.01 s, p99 1.06 s.
  Longest piece by kind over 69 micro-steps: head 41 (median 0.53 s), backward
  17 (median 0.39 s), update 6 (median 0.51 s), embed 4, forward 1. The head
  computes logits over 248,320 entries for every token while the loss uses only
  completion tokens [INFERENCE: limiting the head to completion positions cuts
  its work several times].
- The chained cache-cap run did not run: zsh passed `--cache-limit-mb 1024` as
  one word from an unquoted variable and `uli-bench` exited 64. Restarted with
  the arguments written out.
- A2 at `335e9dcf` with `--cache-limit-mb 1024`, valid: cache 0.28 to 1.12 GB;
  longest piece p50 0.21 s, p99 0.66 s (fail); 1.0 update per minute (pass);
  head longest in 49 of 82 micro-steps (median 0.20 s). [Report](reports/2026-10-28-a2-cache-cap.md).
- [M0 go or no-go](reports/2026-10-28-m0-go-no-go.md) written: continue, with
  named levers for A2's tail and A1's gain; no kill criterion met.
- Approver decision on the go or no-go report: go. Levers 1 (head on completion
  positions, default cache cap) then 2 (A1 tuning round 1). Round 1 changes only
  the epoch count, 1 to 2; learning rate 1e-4, rank 8 and targets stay as they
  were, so the round isolates one variable. It runs overnight.
- Design 0003 amendments 11 and 12 recorded.
- Main pushed to the private remote by the approver at `926e403`.
- Track F7 (implementer, `claude-sonnet-5-5`) merged in two commits: the head
  piece runs only on completion positions (loss and every raw gradient equal
  the all-positions reference; an off-by-one in either direction fails the
  test), and the scheduler caps MLX's buffer cache at 1 GiB by default, with
  `uli-bench` recording the effective limit. Each was red first. Orchestrator
  re-run: 81 tests, 0 skipped, all pass. The cap now applies when the scheduler
  starts, after the model loads; the cache-cap A2 run applied it before the
  load.
- Training speed context for A1: it trains with no serving load, so its wall
  time is the idle-Mac rate; A2 gives the rate in the gaps under load.
- Approver decision, 2026-10-28, while A1 tuning round 1 (2 epochs) was still
  training at about 2,550 of 4,000 micro-steps with no accuracy yet computed:
  A1's threshold is locked at base plus 15 points. It is no longer tentative and
  does not change after this or any later result.
- The Mac ran on battery for part of the A1 round 1 run (79% at 07:34 UTC); the
  approver reconnected AC power. The run's samples record the power source.
- A2 at `1b2e2cea`, valid (AC power and nominal thermal state throughout):
  failed 0 (pass), TTFT p50 3.58 s (pass), TTFT p99 26.99 s against 19.74 s
  (fail), longest piece p99 0.67 s (fail), 0.8 update per minute (fail).
  Longest piece by kind over 77 micro-steps: backward 67, head 5, embed 3,
  forward 1, update 1. Paired added wait p99 9.52 s. Report to follow.
- Approver decision, 2026-10-28: M1 does not start until M0 fully passes, A1
  at the locked +15 points and all five A2 verdicts. The work order is the A1
  result, then the A2 tail (backward pieces), then any A1 tuning still needed.
- While waiting on A1, the approver asked whether uli's own tuning runs could
  be posted as a job on Darkbloom to finish faster. They cannot: Darkbloom
  serves inference requests to its own engine and takes no training jobs or
  outside code, and its repository has no issue or PR on LoRA, fine-tuning or
  training ([gap report](reports/2026-10-27-darkbloom-gap-and-prior-art.md),
  line 34); fine-tuning appears only as a claim in its patent and paper. The
  job we wanted to post is the job Darkbloom cannot take yet, and uli is what
  would let it take it. The same hour, every Scaleway Apple silicon machine was
  out of stock (M4 Pro, 64 GB, 20 GPU cores, listed at 0.49 euro per hour
  before tax).
- A1 tuning round 1 at `1b2e2cea`, valid: base 73.8% (369 of 500), adapter
  86.2% (431 of 500), +12.4 points, fail against the locked +15. 2 epochs in
  20,354 s of training, 13.8 tokens per second on an idle Mac; about 41 minutes
  on battery late in the run, no sampler gap.
  [Report](reports/2026-10-28-a1-two-epochs.md). The bundle has no per-row
  predictions, so round 2's lever cannot yet be chosen from the misses.
- F8 and F9 code written by implementers without compiling while A1 ran;
  F9's patch 0002 change sits in the shared `vendor/` checkout, applied after
  the A1 binary was built. Builds unblocked after A1 ended.
- `node/Sources/uli-bench/A1.swift` still calls the A1 threshold tentative in a
  comment; fixed on the F8 branch, which owns that file.
- Track F8 merged at `7db5afd`: system-wide sample fields, per-arm system
  summary, A1 misses (design 0002 amendments 4 to 8). Review round 1
  (`claude-opus-5-5`): one in-scope finding, the per-arm swap-out count missed
  the arm's edges; fixed in `8a4c63e` with `SystemWindowTests`, red first.
  Round 2: no in-scope finding. Main after the merge: 118 tests, 0 skipped.
- Track F9 merged at `7564ff7`: sublayer pieces and piece timing (design 0003
  amendments 13 to 15). Its tests were written before the code but could not
  be compiled while A1 trained, so they were never observed red; the reviewer
  judged them strong enough to fail a wrong piece order or key partition. One
  test expression timed out the type checker and was split (`eb4218c`). Review
  round 1 (`claude-opus-5-5`): one in-scope finding, A2 gave no piece event to
  a single-piece micro-step; fixed in `bc09706` with `PieceLabelsTests`, red
  first. Round 2: no in-scope finding. F9 suite: 125 tests, 0 skipped.
- F9 changed patch 0002, which had first been edited in the shared `vendor/`
  checkout; `vendor/` was reset to main's patches before any measured build,
  and F9 used its own vendor copy. After the merge, `scripts/bootstrap.sh`
  re-applied 0001 and the new 0002 to main's `vendor/`.
- Step 8b's separate training-only profile is folded into the next A2 run,
  which now writes a `piece` event for every piece.
- Approver decision pending: A1 tuning round 2 (3 epochs locally, or three
  settings in parallel on rented Macs). Nothing starts until the approver asks.
- Approver decision, 2026-10-28: A1 tuning round 2 runs locally, the last
  tuning round kill criterion 1 allows. Recorded before the run starts: one
  variable, epochs 2 to 3; learning rate 1e-4, rank 8, `AdapterConfig.v1Targets`,
  data, prompts and grading unchanged; pass at base plus 15 points (locked).
  If it fails, the next step is the one task change the criterion allows. It
  starts right after the A2 run at the merged main and uses the same build.
- Approver decision, 2026-10-28, before A1 tuning round 2 started: the round
  registered at `be94de6` (3 epochs, constant rate) is replaced before any run.
  Round 2: 3 epochs; learning rate 1e-4 for epochs 1 and 2, then a linear
  decay across epoch 3 to 1e-4 divided by the epoch's micro-steps; rank 8,
  scale 10, `AdapterConfig.v1Targets`, data, prompts and grading unchanged; pass
  at base plus 15 points (locked); the adapter after the last update is the one
  graded. Both changes are levers kill criterion 1 names (learning rate,
  epochs). The run also saves the adapter. Track F10 builds the decay first.
- Checks behind the choice, from the two-epoch run's evidence and the code:
  training and grading prompts tokenize identically (all 2,000 training
  sequences rebuilt with the model's tokenizer and chat template: 140,263
  tokens, equal to the logged sum and to the logged per-sequence counts); the
  gated-delta ops path that training uses matches the Metal kernel to one part
  in 10,000 (upstream `testGatedDeltaOpsPathMatchesTheKernel`); in epoch 2, 63%
  of training examples had per-token loss under 0.02 and 19% had 0.1 or more,
  with the top 10% of micro-steps carrying 75% of the loss; the learning rate
  times the adapter scale (1e-3) is five times MLX's LoRA defaults (1e-5 times
  20) [INFERENCE: a high constant rate leaves the weights noisy; decaying it is
  the standard remedy]. Data order depends only on the seed and the epoch, so
  epochs 1 and 2 replicate the two-epoch run.
- Prior-art survey before the paper:
  [report](reports/2026-10-28-prior-art-survey.md). LLMStation (ATC '25),
  DeltaServe (arXiv, July 2026) and LOCAL (arXiv, August 2026) overlap uli more
  than FlexLLM: shared base, suspendable training, idle-capacity fine-tuning.
  The pitch and paper must not describe co-serving or suspendable training as
  new; uli's newness is consumer Macs, a quantized resident base in the
  engine's process, and sublayer pieces with one visibility point.
- A2 at `be94de67` with sublayer pieces, valid:
  [report](reports/2026-10-28-a2-sublayer-pieces.md). Longest piece p99
  0.83 s (fail), updates 0.7 per minute (fail), TTFT p99 passes. 60 of 7,991
  pieces over 0.25 s, 36 of them gated-delta mixer backward pieces; short
  pieces also spiked while free memory sat near 15 to 108 MB and 4.6 to 8.3 GB
  swapped out per arm. Next levers: split the gated-delta mixer further (time
  chunks), and run A2 with other applications closed.
- Track F10 merged: learning-rate decay (`TrainingConfig.decayEpochs`,
  `Trainer.learningRate`), `--decay-epochs`, `lr` per update in events, A1
  saves the adapter beside its bundle. Tests written first could not compile
  before the code (missing symbols); after it, 140 tests, 0 skipped. Review
  round 1 (`claude-opus-5-5`): no in-scope finding; it traced the rate as
  exactly 1e-4 through epoch 2 and 1e-4/2000 at the last update, with AdamW
  reading the live rate.
- A1 tuning round 2 at `2ac7bfcb`, 3 epochs with the rate decayed over epoch
  3, valid: [report](reports/2026-10-28-a1-three-epochs-decay.md). Adapter
  91.2% (456 of 500) against base 73.8%, +17.4: A1 passes the locked +15.
  44 misses, 5 off-label, all near-neighbour intents; the rate reached 5e-8 at
  the last update; 16.4 tokens per second, 7.13 hours.
- Correction to the entry choosing round 2: epochs 1 and 2 of round 2 use the
  same data order as round 1 (every micro-step's token count matches) but do
  not replicate it. Losses differ from micro-step 5, the first after an update,
  because round 2 runs 131 sublayer pieces against round 1's 67. Round 1's
  86.2% is therefore not this run's epoch-2 accuracy.
- Design 0003 amendments 16 to 22 (time-chunked gated-delta mixer backward,
  row 8c) drafted by the architect (`claude-opus-5-5`) and approved by the
  approver: library default `recurrenceChunk` 0, bench default 32, new
  `ULIError.invalidConfig`. From the sublayer A2 bundle, leaving out every
  gated-delta mixer backward piece moves the longest piece per micro-step from
  0.291 / 0.501 / 0.829 s to 0.184 / 0.359 / 0.829 s (p50 / p90 / p99): the
  split is needed for A2 but cannot pass it alone, because the p99 is a
  memory-pressure spike. A2 rerun on a quiet machine started 18:06 UTC at
  `a427c49` with about 6 GB free.
- T4 tests for amendments 16 to 22 written (`claude-sonnet-5-5`), 20 tests on
  `owizdom/t4-recurrence-chunk`, not compiled while A2 measured.
- A2 at `a427c49c` with 5.8 GiB free, valid:
  [report](reports/2026-10-28-a2-quiet-machine.md). Every verdict passes with
  no code change: longest piece p99 0.136 s, 0 of 12,052 pieces over 0.25 s,
  0 swap-outs, pressure normal; updates 1.0 per minute in the slowest arm,
  exactly the threshold. The sublayer run's 0.83 s tail was memory pressure.
  F11 would add compute per micro-step and endanger the update rate, so its
  next step waits for the approver.
- Approver decisions after the quiet-machine A2: repeat A2 once before closing
  M0, because the update rate sits at its threshold on one run; park F11 with
  its approved design and the T4 tests kept on `owizdom/t4-recurrence-chunk`.
- A2 repeat at `b0db4330` with 3.6 GiB free, valid:
  [report](reports/2026-10-28-a2-quiet-repeat.md). Every verdict passes
  again: longest piece p99 0.130 s, 0 of 12,183 pieces over 0.25 s, 1.1
  updates per minute in the slowest arm, 0 swap-outs.
- Real-model acceptance tests at `19441ab`, clean tree:
  `scripts/test-node.sh --filter ULIAcceptanceTests`, 2 tests, 0 skipped,
  both pass in 153.8 s (A3 thresholds 31.9 s, A5 first 64 tokens identical
  122.0 s).
- A3 at `cbf9c719`, clean tree, valid: peak added 0.276 GB, active added
  258.6 MB against 260.6 MB, one optimizer update
  ([bundle](reports/evidence/2026-10-28-a3-memory-close/manifest.json)). Full
  suite at `cbf9c71`: 140 tests, 0 skipped, A6 included.
- M0 closed: [report](reports/2026-10-28-m0-close.md). Every M0 acceptance
  test passes; no kill criterion is met. Margins: free memory (both passing A2
  runs had 3.6 GiB or more), update rate (1.0 and 1.1 per minute), active
  memory (2 MB under the A3 bound).
- `main` rewritten after the push of `562da16`: the 42 commits after
  `1b2e2ce` lost a co-author trailer from their messages, which the
  approver's git rules forbid. Trees are unchanged. Old hashes in this log, in
  frozen reports and in evidence bundles resolve through the
  [commit map](reports/commit-map.md); `docs/TASKS.md` cites the new ones.

### 2026-10-29

- M1 started on the approver's word. Three read-only scouts
  (`claude-haiku-5-5`), reports in `docs/reports/2026-10-29-m1-scout-*.md`.
  The orchestrator checked the load-bearing citations against the code: the
  engine queue (`EngineLoopV2.swift:892-893`), the idle branch and its 1 ms
  re-arm (`:3115-3132`, `:3202-3206`, `:354`), `enqueue` through
  `engineQueue.async` without a wake (`:2123-2130`), and `cacheSalt`
  replacing the hash scope (`PrefixCacheV2.swift:185-190`). Pre-mortem rank 5
  does not hold: EngineV2 is driven through public API, plus one idle-hook
  patch. The architect (`claude-opus-5-5`) is drafting design 0004.
- Design 0004 (M1 on EngineV2) drafted by the architect (`claude-opus-5-5`),
  approved by the approver. The orchestrator checked its row-order claim:
  for recurrent models every decode, solo prefill and packed prefill forward
  goes through `targetForward` (`EngineLoopV2.swift:3809`, `:4556-4566`,
  `:4908`); the paths that bypass it are multimodal, MTP and the paged probe,
  all off in M1. Decisions: A2 pilot first at 0.5 requests per second; training
  floor 1 GiB free, revisited after the pilot; A1 is not retrained overnight.
  It is graded on the saved round-2 adapter through EngineV2, plus a
  200-micro-step check that training through idle calls is bit-identical to
  the trainer alone (A1e), because the trainer's arithmetic, not its caller,
  produced the +17.4.
- Track C2 (wave 9) merged at `0efe522`: section 10 stubs, patch `0003`
  skeleton (observer protocol, `EngineV2.init` parameter, counter, no call
  sites), `uli-node` and `ULINodeHTTPTests` targets. Implementer
  `claude-sonnet-5-5`; it could not run git, so the orchestrator committed.
  The orchestrator added the `AdapterBank` row-binding stubs (design 0004
  section 3.1, outside section 10, needed by N8 to N12) and an HTTP test
  placeholder. Patches 0001 to 0003 apply in order to a clean pin
  (`git apply` in a scratch worktree at `aee6ebb6`). `scripts/test-node.sh`:
  140 tests, 0 skipped. Main's vendor re-bootstrapped with `0003`.
- Wave 10 written by five test-writers (`claude-sonnet-5-5`) in one worktree
  without compiling; the orchestrator compiled once, fixed a missing import
  and a sendable capture in T7's file, and added the seams the tests needed
  (design 0004 section 10.1). Red run on `owizdom/t5-t9-m1-tests` at
  `f2a2b8f`: 192 tests, 0 skipped; all 140 existing tests pass; 51 of the 52
  new tests fail, 36 on `unimplemented` and the rest on expectations (no idle
  calls, no brackets, refusing gate); `N31_anUnavailableReadingIsUnreadable`
  passes against the refusing gate stub and must pass again against the real
  gate. A4 fails here on its missing adapter file, which exists under main's
  `runs/`. A first run crashed on the `TrainingGate.live()` stub; it now
  refuses instead. The tests stay off `main` until wave 11 makes them green.
- Wave 11a closed. F12 (patch `0003` call sites, `claude-sonnet-5-5`): N1 to
  N7 green, 6 of 6 runs after design 0004 amendment 2 corrected N1 and N5;
  review round 1 (`claude-opus-5-5`) found nothing in scope; three follow-ups
  fixed (patch header, copyright line now uli's, `patches/README.md`).
  F13 (per-row binding, adapter store, format, export, `claude-sonnet-5-5`):
  N8 to N18 green; review round 1 (`claude-opus-5-5`) found two in-scope
  gaps against section 5.1 (no float32 check; a missing weights file threw a
  raw Foundation error), fixed with regression tests N15f and N15g; round 2
  (`claude-opus-5-5`) found nothing in scope and showed both tests fail with
  the fixes removed. Both merged into `owizdom/m1-int` (`0bb4cad`): 194 tests,
  0 skipped, every earlier pass still passing; red tests remain only in the
  F14 and F15 tracks. F14 (the EngineV2 driver) started from `0bb4cad`.
- F14 (EngineV2 driver, `claude-sonnet-5-5`) through two review rounds
  (`claude-opus-5-5`). Round 1: four confirmed breaks of design 0004 (load on
  the engine queue at first forward, small store accepted, deltas after
  failure, engine API calls from the idle call) and two plausible (trainer
  adapter evictable, pin leak on stop), fixed with N39a to N39f. Round 2: the
  fixes hold under mutation; an adapter request starved under continuous base
  load (54 base requests served while it waited), settled by the approver as
  amendment 4 (load at a forward boundary; store `maxResident` at least the
  cap plus one, default 5); N39c replaced by a form that fails with the fix
  removed. The approver asked whether the loop was over-engineering: the
  trainer pin hardened a path no shipped caller uses and produced the round 2
  slot finding; two test-sharpening items (ended-load pin release, idle cancel
  routing) were dropped as follow-ups. Earlier the approver chose exact
  per-row adapter terms (A4 20 of 20, decode about 25% slower with four rows
  on one adapter) and no free-memory floor (amendment 3). Full suite at
  `e39527e` with the real model: 202 tests, 0 skipped; failing only N33 to N38
  (F15) and A5v2, which failed once while the full suite kept memory pressure
  above normal (the live gate refused, as designed) and passed on a quiet run.
- F14 review round 3 (`claude-opus-5-5`): no in-scope finding; N40a, N39c and
  N40b each fail with their change removed; EngineScheduler 21 of 21 and
  AcceptanceV2 4 of 4 on the real model. Loop closed. Merged into
  `owizdom/m1-int` at `ea86ccf` (tree identical to the reviewed and tested
  branch). Wave 11b done. Follow-ups listed in `docs/TASKS.md`. Paused for the
  approver before F15 and F16, at the approver's request.
- Wave 11c. F15 (`uli-node` over `MLXLMServer`, `claude-sonnet-5-5`): N33 to
  N38 green; a manual run on the 9B model imported the round-2 adapter and
  served base, adapter, 404 and streamed requests. Review round 1
  (`claude-opus-5-5`) found three places where section 6 asked for more than
  the server library carries; the approver chose to amend the design
  (amendment 5) with no new code, and three doc inaccuracies were fixed.
  F16 (`uli-bench --engine m0|v2`, `a1-grade`, `a1-equivalence`, engine
  evidence, `claude-sonnet-5-5`): 32 new ULIMeasure tests written first;
  smoke runs on the 9B model wrote valid bundles, A1e over 8 micro-steps
  bit-identical (8 losses, 304 arrays). Review round 1 (`claude-opus-5-5`):
  every verdict path correct for correctly launched runs; two flag defaults
  could let a mislaunched run pass, fixed (A1e's bar is 200 micro-steps, A2 on
  v2 defaults to 0.5 requests per second); two evidence fields that change no
  verdict logged as follow-ups. Both merged: `owizdom/m1-int` at `b04db90`.
  Wave 11 done.
- Full suite on `owizdom/m1-int` at `b04db90`, clean tree, real model with
  `ULI_A4_ADAPTER_X` set: `scripts/test-node.sh` 231 tests in 44 suites, 0
  skipped, all pass (557.5 s), including A4, A5v2, A5b and A3v2. Wave 11 is
  green end to end. Wave 12 (review, A2 pilot, measurements, M1 close) waits
  for the approver. The approver plans M3 on a rented or cloud Mac that meets
  the model's RAM floor.
- Wave 12. R3 whole-M1 review (`claude-opus-5-5`, read-only): license
  boundary clean, seams agree, no stubs, M0 loop intact; three low findings
  (A4's adapter path undocumented in `docs/developer/test.md`, one evidence
  field unrecorded, `enqueuedNanos` taken at node submit) folded into the M1
  close.
- A2 pilot on EngineV2 at 0.5 requests per second (`b04db90`, AC power,
  pressure normal, no swap-outs): valid; longest piece p99 0.094 s; added wait
  p99 0.02 s; but first-token time p50 23 s and p99 55 s in the baseline arms
  too, idle about 4%, no optimizer update. Diagnosis on the 9B model, four
  concurrent 200-token prompts with 64 output tokens: bare upstream EngineV2
  decodes 40.6 tokens per second in total against 34 for one request alone,
  so a batch of four takes 3.5 times as long per step. uli's adapter layer
  and the 250 ms stats poller cost nothing; `maxPrefillRowsPerStep` 1 costs
  about 6% of wall time. The node serves about 0.36 requests per second at
  this size. The approver set M1's A2 rate to 0.2 (spec 0001 A2 row).
- Cleanup asked for by the approver: stale stub and track-label comments
  rewritten in source and tests; M0-era `ULIError.unimplemented` uses for real
  failures renamed to `adapterFile` and `invalidConfig`, the case removed.
- A2 on EngineV2 at 0.2 requests per second (`50875a6`): four of five
  verdicts pass; longest piece p99 0.296 s fails on two first-in-process
  pieces. The approver added a training warm-up (design 0004 amendment 6).
  A1 grade at `50875a6`: adapter 91.2% against base 73.6%, +17.6, pass. A1e
  at `50875a6` invalid: other applications drove memory pressure to warning
  and the live gate refused every piece; A1e now gates on MLX headroom only
  (amendment 7). Track F17 built both, reviewed clean in round 2, merged
  `c9bbc6c`.
- Final runs at `c9bbc6c`, clean tree, AC power, other applications closed:
  A2 passes all five verdicts (longest piece p99 0.145 s, TTFT p50 1.41 s, p99
  8.87 s, 1.3 updates per minute in the slowest arm, 0 untargeted forwards);
  A1e passes (200 of 200 losses, 304 of 304 arrays bit-identical); A3 passes
  (peak added 0.296 GB). `scripts/test-node.sh` at `c9bbc6c` with
  `ULI_A4_ADAPTER_X` set: 248 tests in 47 suites, 0 skipped, all pass (554 s),
  including A4, A5v2, A5b and A3v2. R3's findings 2 and 3 written into the
  design as amendment 8. `owizdom/m1-int` merged into `main`. M1 closed:
  [M1 close](reports/2026-10-29-m1-close.md).
- M2 wave 13: scouts S4 to S6 reported; design 0005 approved with section
  14's answers as recommended; spec 0001 now measures A7 inside the A8 run.
- Waves 14 and 15 on `owizdom/m2-int`: seam C4, tests T10 to T14, then F23
  (hub core), F18 (routing), F21 (CLI), F19 (checkpoint), F22 (demo) and F20
  (node runner). Implementers and test-writers `claude-sonnet-5-5`; the
  orchestrator committed for them.
- R4 (`claude-opus-5-5`, read-only) in three parts: the hub, checkpoint and
  the end-to-end script, and the node runner. In-scope findings fixed with
  regression tests in F24 to F26; every loop closed. Out-of-scope findings are
  the M2 follow-ups in TASKS.
- Smoke run 1 failed S1 (`dataDeleted` read before the node's next heartbeat)
  and stopped silently on a broken pipe under `pipefail`. F27 fixed both.
  Smoke run 2 at `0a9054a`: S1 to S4 and the live A10 check pass; bundle at
  `03f7e88`.
- Overnight run started 18:43 UTC at `03f7e88`, clean tree, AC power,
  pressure normal.

### 2026-10-30

- From about 23:58 UTC memory pressure sat at warning with 44% of memory
  available, and the gate refused every piece at update 1040. `purge` and a
  2 GB allocation left it at warning. At 00:46 the operator stopped the run
  script without its cleanup, killed and restarted the node, and continued
  the run's own A8, A7 and A10 steps (bundle `operator/`). Pressure returned
  to warning once the model reloaded. Three chat requests through the hub
  returned it to normal at 00:52 and training ran to the end.
- Overnight verdicts: A8 passes, adapter 90 of 100 against the base's 69. A10
  passes: 20 of 20 training queries absent, `dataDeleted` true. A7's scripted
  verdict fails on two resumes (100 and 1025, each the last checkpoint); 1,500
  of 1,500 updates and losses; the adapter equals the A1 round 2 adapter in
  all 304 arrays. The approver closed A7 on spec 0001's criterion without a
  rerun.
- At `03f7e88`: `scripts/test-hub.sh` 124 tests, 0 failed, 0 skipped;
  `scripts/test-node.sh` with `ULI_A4_ADAPTER_X` set: 272 tests in 54
  suites, 0 skipped, all pass (605 s).
- M2 closed: [M2 close](reports/2026-10-30-m2-close.md).
- M4: the paper drafted on `owizdom/m4-paper` (`papers/paper/`, LaTeX, 12 pages, six figures drawn from evidence bundles). Three independent review rounds (`claude-opus-5-5`, read-only): round 1 ready after fixes (framing, tuning on held-out rows, latency labels, prior art on consumer GPUs); round 2 ready after fixes (repeat run, apps-closed scope, operator steps, scripted A7 FAIL); round 3 wording only. No number was found wrong. Merged into `main`. The PDF is also served at uli-web.vercel.app/uli-paper.pdf.

### 2026-10-31

- Roadmap approved by Wisdom Okechukwu ([roadmap](roadmap.md)). M3 comes next, as spec 0001 planned, then Phase 0.
- M3 wave 0: scouts S7 to S10 (`claude-haiku-5-5`, read-only) on d-inference `bab16fe8a` and `6ffeaf06c`; answers in [the M3 scout report](reports/2026-10-31-m3-scouts-s7-s10.md). [Design 0006](design/0006-m3-darkbloom-provider-patch.md) proposed, awaiting the approver on D1 to D5.
- M3 wave 16 done and merged on `owizdom/m3-int`: C5 seam contract (design 0006 section 10, `claude-opus-5-5`); P1 patch rebase onto `7933a0fa`, provider bootstrap and `scripts/check-patches.sh` (`claude-sonnet-5-5`); T15 gate tests and F28 gate fix (`claude-sonnet-5-5`), 24 gate tests green and 290 node tests green with `runs/` present. d-inference `6ffeaf06c` builds on Swift 6.3.3 only with patch `0000` (two shadowed names); its test targets need the macOS 27 SDK. The approver accepted section 10.10 changes 1 to 10 on 2026-10-31.
- M3 waves 17 and 18 merged on `owizdom/m3-int` (`2cdbbaa`): C6 stubs (`claude-opus-5-5`); T16 HS1-HS10, T17 HN1-HN6, T18 R1-R11 and L1 with a tiny Qwen3.5 vision fixture, T19 `scripts/m3/` with 31 offline tests; F29 hosted `EngineScheduler`, F30 patch `0001` call sites, F31 `HostedNode`, F32 `ULIProviderHost` (all `claude-sonnet-5-5`). Evidence: uli node suite 306 tests, 0 skipped (F31 run); provider research tests 13 of 13 passed on a rerun by the orchestrator with `ULI_ONLY_RESEARCH_TESTS=1` at vendor commit `59e46b61c`; `scripts/check-patches.sh` all sets apply. Review R5 (`claude-opus-5-5`, read-only) started.
- Review R5 (`claude-opus-5-5`): one in-scope finding, a slot abandoned after `slotDidBuild` left the host attached (design 0006 amendment R5-1). T20 wrote R12 (failing: no retire; second attach refused), F33 fixed patch `0001` (both `claude-sonnet-5-5`). At `3840dd3`, vendor stack `5bf621c9b`: provider research tests 14 of 14 passed, 0 skipped, rerun by the orchestrator. Review R6 (`claude-opus-5-5`): no in-scope finding; the review loop for waves 16 to 19 is closed.
- First real-model run on the 16 GB Mac: the patched provider started (`--local --no-auth --port 8000`, isolated `HOME`, `mtp_mode = "off"`, `DARKBLOOM_ULI_ZERO_LOAD_HEADROOM=1`, research flag off) and answered `/v1/models`, but every chat returned 503 `token_budget_exhausted`: its load gate refused the model with about 7.5 GB available against about 10.8 GB required by its formula with the 4 GB reserve (S8 arithmetic; the provider does not log the gate's message). The real-model checks (M3-A2, L2, P1, M3-A3 to M3-A5) move to the rented Mac with M3-A6 and the M3-A1 suite. Local work for M3 is done.
- Cloud Mac rented 2026-10-31 for M3-A6: MyRemoteMac "Mac Mini M6 (24GB)", Apple M6, 24 GiB, macOS 27.2, Swift 6.4, Command Line Tools only (no Xcode), one 24-hour daily period with auto-renew off. The model was downloaded there from Hugging Face at `556dcba57d`; every safetensors shard, `config.json` and `tokenizer.json` hash equal to the development Mac's copy, and the M2 adapter's sha256 matches (`1843758f…4415`).
- Environment differences found on the cloud Mac, none in uli's code: SwiftPM 6.4 defaults to the `swiftbuild` system, which compiles `.metal` and needs Xcode, so builds use `--build-system native` with the prebuilt metallibs (sha256 checked after upload); the provider's serve mode runs under AppKit and hangs without a logged-in desktop session, so runs start through `launchctl asuser` after a VNC login; the model cache needs `refs/main`; huggingface_hub 1.8.0 writes no `.cache/huggingface/trees/<commit>.json`, so the base had no revision and the adapter was refused until that file was copied; the load gate refused the model with `token_budget_exhausted` until `sudo purge` dropped the page cache an earlier load had left.
- M3-A1 on the cloud Mac: `scripts/check-patches.sh` passes for all sets; the provider test suites do not build, because the Command Line Tools ship no XCTest. A1's suite needs Xcode.
- M3-A2 exit form, L2 and P1 on the cloud Mac at uli `81d4825` (vendor `6c7c06d3f`): unpatched against patched with the flag, no headroom switch, 24 GiB: M3-A2 PASS (20 of 20 rows token-identical), L2 PASS (20 of 20 differ), P1 PASS (prompt tokens equal on 20 of 20). P1 first failed on all 20 rows by exactly 2 tokens: the provider renders Qwen3.5 with thinking on by default and uli trains with it off. Approved fix: every M3 request sends `enable_thinking` false (`d389f70`), and the host forces thinking off for admitted adapter requests (design 0006 section 10.6 rule 9; T22 R13 red then F34 green; provider research tests 16 of 16 locally; `4b9bc16`, `81d4825`). Live check without the flag: adapter requests render 21 prompt tokens and answer `activate_my_card` in `content`, even with `enable_thinking` true; base requests keep thinking on at 19 tokens.
- M3-A3 to M3-A7 on the cloud Mac at uli `81d4825` (tree equal to `be7078c` after the commit split), `demo/m3-provider.sh`, 11:42 to 16:56 UTC: every verdict PASS. Job `m3-banking77-20261031-115246` succeeded with 1,500 of 1,500 updates in 5 h 02 min; adapter 91 of 100; time to first token p99 0.130 s without training and 0.159 s during it; no `unhealthy` line; `dataDeleted` true and no training query found in the node store or logs. Evidence: `reports/evidence/2026-10-31-m3-a3-a7/` and `reports/evidence/2026-10-31-m3-cloud-extra/`. [M3 close](reports/2026-10-31-m3-close.md).
- Commit `d389f70` split into `e978b64` (thinking off on every provider request) and `37f6bf6` (driver review fixes); each passes `scripts/m3` offline tests on its own, and the final tree is unchanged.

### 2026-11-02

- Design 0007 (agent interface and job id guard) approved by Wisdom Okechukwu with section 9 answered as recommended: the official MCP Go SDK, L1 at 200 rows for 1 epoch, and `uli_cancel_job` included (`944f1c8`). Scouts S11 and S12 (`claude-haiku-5-5`) supplied section 3.
- Wave 22, failing tests. T23 (`claude-sonnet-5-5`) landed MC1 to MC8 and pinned `github.com/modelcontextprotocol/go-sdk` v1.8.0 (`a2daba0`): `uli/hub/cli` failed to build on the missing server, and with a stub server the tests failed on the missing behaviour. T24 (`claude-sonnet-5-5`) landed JG1 to JG3 and WP1 (`6617175`): JG3 failed with `loaded 11 jobs, want 2`, and the node's `JobIDGuard` suite failed with 28 issues while the valid id passed. WP1 passed from the start, because the hub computes `epoch`, `percent` and `elapsedSeconds` when it serves a job.
- F35 (`claude-sonnet-5-5`): `uli mcp` with eight tools over stdio, the D5 refactor and the skill (`383edef`, `847eb06`, `f4330bc`). MC1 to MC6 and MC8 pass, and the CLI tests pass unchanged (MC7). Review R7 round 1 (`claude-opus-5-5`) found three in-scope items: `uli_eval` dropped the hub's error code, the MCP path handed the real stdout to every tool, and the skill described the error text wrongly. Failing tests `1fbaf91`, fixes `1e23f74` and `ea7a27e` (both `claude-sonnet-5-5`). Round 2 (`claude-opus-5-5`): each new test fails with its fix removed, and no in-scope finding remains, so the loop is closed. At `ea7a27e`, `go test -count=1 ./...` passes in all seven hub packages. Merged at `a3a62ea`.
- F36 (`claude-sonnet-5-5`): one id rule, `^j-[0-9a-f]{8}$`, in `hub/store` and in `JobRunner` (`3318405`, `413f8a2`). `JobIDGuard` ran 3 tests with 0 skipped and passed, and JG3 passes. The full node suite in the F36 worktree ran 309 tests, 0 skipped; the one failure was A4, whose adapter path was not set. F36 was merged into `owizdom/p0-agent` at `bea3aad` before its review had started, out of the wave's order.
- Review R8 of F36 (`claude-opus-5-5`): the guard holds on both sides, and a valid id runs end to end. In scope: JG2 still passes when the body of `removeDirectChild` is replaced by a plain delete, because every invalid id becomes the `.rejected` placeholder before `end()` runs (D6). Out of scope: a comment in `prepare()` names an id re-check that `end()` does not do, `prepare()` checks the id twice, and a skipped `job.json` stays on disk.
- K3 (`claude-haiku-5-5`): `docs/reference/mcp.md`, `uli mcp` in the CLI guide, a job id section in the hub API page, and a changelog fragment (`46eb790`). `docs-check`: 62 pages, 0 failures.
- macOS file-access control stopped the session from reading `~/Desktop` partway through R8, so R8 did not run the full node suite or the HostedNode tests. The full node suite with the A4 adapter aborted with 0 tests run, and T26's first attempt wrote nothing. The next session reads the repository normally; at `bea3aad` all seven hub packages pass.
- R8's finding fixed test first: T26 (`claude-sonnet-5-5`) added `JG2_removeDirectChildDeletesOnlyDirectChildren`, which failed to build on the missing seam (`0569006`); F37 (`claude-sonnet-5-5`) made `removeDirectChild` an internal static with the same body (`39bb409`). R8 round 2 (`claude-opus-5-5`): three weakened guards each fail the new test, the body is byte-identical, and at `39bb409` the full node suite with the A4 adapter ran 310 tests in 57 suites, 0 skipped, all passing (831.7 s). No in-scope finding; the loop is closed. Merged at `acd30eb`; all seven hub packages pass there.
- Review R9 of K3 (`claude-opus-5-5`) took four rounds. Round 1: three doc sentences contradicted the code (refused-id removal, when the MCP server reads its settings, schema errors as protocol errors), fixed by `claude-haiku-5-5` in `7af7ba5`. Round 2: undecodable params are also -32602 (`d15921e`). Round 3: the citation for that case named the wrong SDK function (`6b3ed76`). Round 4: no in-scope finding; the loop is closed. Merged at `7ec075e`; `docs-check` 62 pages, 0 failures.
- L1 at `e2ca987`, clean tree, on the 16 GiB M1 Pro: a headless Claude Code 2.1.316 session (`claude -p`, model default), given only the uli skill and `uli mcp` added with `claude mcp add -s local` in a scratch folder, with a scratch hub and node. Allowed tools: the uli MCP tools, `Skill` and `sleep`. With no input after the prompt it checked both files (200 rows and 500 rows, 77 labels, 0 bad rows), listed nodes, submitted `l1-banking77` (`j-9978e330`) for 1 epoch, polled every 60 s, graded the adapter and the base on every fifth held-out row and chatted once. Job `succeeded`: 50 of 50 updates, loss 3.27 to 0.81, 2,102 s. Adapter 36 of 100, base 0 of 100. Chat "I still have not received my new card, what should I do?" answered `card_not_arriving` in 0.88 s. Agent cost USD 2.00. Evidence: `reports/evidence/2026-11-02-l1-agent/`.
- During L1: for the first 18 minutes the gate refused on `warningLowAvailable` and `swapping`, with Chrome, VS Code, Slack and Spotify open beside the node; the approver closed them and the first update followed within a minute. The agent was not touched. The agent first passed the held-out path with one slash typed as a dash, read the error, named its mistake and reran both evals with the right path. It reported the stall as model loading, which it was not. A Python overlap check it tried was refused by its tool allowlist.
- The base scores 0 because the held-out file's system prompt carries no label list, so the base answers in prose; A8 gave the base the list and it scored 69 of 100. L1 proves the loop, not accuracy (design 0007 section 5). Follow-up: the skill's base-eval step should give the base the label list, as A8 does.
- Approver's ruling on L1: it counts. Closing other applications mid-run relieved memory pressure on the machine; the agent received no input between the prompt and its final answer. Phase 0's agent exit item is met.
- Approver's ruling on M3-A1: Darkbloom's provider test suites, which need full Xcode and did not build on the rented Mac's Command Line Tools, are skipped. M3 is closed with no open item.
- Approver's decision: no agreement with Darkbloom is needed to keep building. Work continues under the licence's research terms, and Darkbloom sees the finished result; the agreement and the privacy mapping come then.
- Wave 23 (design 0008, approved 2026-11-02). T25 and T26b (`claude-sonnet-5-5`) wrote TK1 to TK8, EV1, SK1, IN1 and HC1, each red for the missing behaviour. F40 (`claude-sonnet-5-5`) wrote the release, install and health scripts: IN1 3 of 3 and HC1 5 of 5 pass; the orchestrator changed the install default to `~/.local/bin`. F38 and F39, one `claude-sonnet-5-5` context: tester keys, owners, `uli tester`, `uli_eval` system, the skill. TK4 chatted with the adapter by job id, but the hub serves adapters by job name (`putAdapter`), so the test was fixed. At `b176692` all seven hub packages pass, 0 skipped. The tester quickstart and data terms are written; every claim in the terms was checked against the code.
- Review R10 of wave 23 (`claude-opus-5-5`). Round 1: all tests pass and 17 of 19 mutants were killed, with three in-scope findings: a revoked tester could not be re-added, `GET /v1/nodes` showed testers other testers' adapter names, and the hub API page named a field the response lacks. TK10 and TK11 were written red, then fixed (`claude-sonnet-5-5`, `56fa372`, `dec7e29`). Round 2: each new test fails with its fix removed, no in-scope finding, loop closed. Six follow-ups are in TASKS. Wave 23 closed.
- Wave 24 (design 0009, approved 2026-11-02 with tokens trained and node kind added at the approver's request). T27, T28, T29 wrote MX1 to MX14 red; F41 to F44 (`claude-sonnet-5-5`) built the event log, exact chat tokens from the node's `usage`, tokens trained summed per micro-step and kept through checkpoints, node kind in heartbeats, and `uli stats`. The orchestrator fixed two test inconsistencies, two stale wire fixtures, and MX1, which created two jobs at one instant and failed 8 of 25 runs. Full node suite: 313 of 314 passed; NH1 failed on a heartbeat fixture without `kind`, fixed in `37058d3`. Review R11 (`claude-opus-5-5`): round 1 found the CSV without the node-kind split and a race that could drop the last micro-steps' tokens from `job_ended`; both fixed test first (`ba614ca`, `bd80416`), the upload now carries `Uli-Tokens`. Round 2: none; loop closed. Wave 24 closed.

### 2026-11-03

- Audit R12 of waves 23 and 24 (`44fa488..d0868ad`, uli-web `2d001f1`), asked for by the approver because each wave had one review. Baseline at `d0868ad`: 214 hub tests, IN1 3 of 3, HC1 3 of 3, node hub suite 29, all passing, 0 skipped. Four area reviewers (`claude-opus-5-5`): keys and isolation, metrics and stats, the node's tokens and kind, scripts and docs. Each finding was checked by a verifier (`claude-opus-5-5`) or by the orchestrator rerunning the mutation. The orchestrator's mutation pass: 12 of 12 meaningful mutants of the tester checks killed; 14 survivors in metrics and stats.
- In scope and confirmed: TK5 and TK4 passed without the guards they test (A1 to A3); `uli stats` gave 0 training hours to a job that crossed a UTC day in `--daily` rows and `--from` ranges (B1, live fixture); chats refused before routing wrote no event (B2); a no-node chat counted as `uli-node` (B3); `job_ended` lost `node_kind` after a hub restart (B4); several metrics fields and the cancel event were untested (B5); the terms and the site said all training data is deleted, but a shared system message stays with the adapter (D1); the quickstart listed error codes the CLI does not print (D2); the CLI guide gave `uli stats` a `--hub` flag (D3); `health.sh` called a 401 unreachable (D5); a missing `go` passed the release test (D6); four script behaviours were untested (D7); three node token guarantees were untested (C1 to C3).
- Approver's decisions: a job's hours, tokens and kind count on its end day; a chat that names no node is in no per-kind figure. Design 0009 section 7 records D9 to D12 and MX15 to MX20.
- Fixes, failing tests first: T30, T31, T32, T33, T34, T35 (`claude-sonnet-5-5`); F45 to F48 (`claude-sonnet-5-5`); K6 docs and the uli-web data page by the orchestrator. Round 2 (`claude-opus-5-5`): reading every day file let one bad old line break every report; D9 was narrowed to chats that pass the key check; two doc sentences were fixed. Round 3: a line over 4 MiB outside the range still failed the report. Round 4: no in-scope finding by its gate; its test gap R4-1 was fixed in T35, and both mutants that drop lines around an over-long line fail it (orchestrator rerun). Loop closed.
- At `bb04299`: `go test -count=1 ./...` 241 passed, 0 failed, 0 skipped, all seven packages; `scripts/test-node.sh --filter 'ULINodeHubTests|CheckpointTests'` 38 tests, 0 skipped, with the C1 and C3 mutants each failing their test; HC1 6 of 6; IN1 6 of 6; `docs-check` 66 pages, 0 failures. A full node suite run by reviewer C during the audit reported 4 issues in the real-model suites while several agents were building; the audit changed no node source, and those suites were not rerun.
- Commit trailers name Opus 5.5 as the session's attribution; the test-writers and implementers ran as `claude-sonnet-5-5`, every reviewer and verifier as `claude-opus-5-5`.

### 2026-12-20

- Approver's decision: uli is parked. Milestones M0 to M3 and Phase 0 waves 22 to 25 stand as built and measured. The private alpha did not open and no outside user has run a job. No new work is planned until there is demand for training jobs.
- The README status, the roadmap status line and this snapshot say so. No code changed.
