# Journal

> Last updated: 2026-10-27

Snapshot first, then an append-only log. The snapshot is rewritten at every
milestone; log entries are never edited.

## Snapshot

| Field | Value |
|---|---|
| Phase | Wave 0 done; wave 1 (bootstrap and seam contract) next |
| Built | Nothing yet. Repo scaffold, docs tree, spec, report |
| Next action | Wave 1: `scripts/bootstrap.sh` (vendor checkout, patch 0001, `mlx.metallib`) and the M0 seam contract; then the test-writer lands M0's failing tests |
| Blockers | None |
| Pins | d-inference `bab16fe8a`; `mlx-swift-lm` `aee6ebb6`; `mlx-swift` `4926d3d9`; `mlx` `31f550af` |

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
