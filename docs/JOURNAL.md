# Journal

> Last updated: 2026-10-27

Snapshot first, then an append-only log. The snapshot is rewritten at every
milestone; log entries are never edited.

## Snapshot

| Field | Value |
|---|---|
| Phase | Spec 0001 proposed, awaiting approval |
| Built | Nothing. Repo scaffold, docs tree, spec, report |
| Next action | Approver reviews [spec 0001](specs/0001-uli-v1.md) and decisions D1 to D5. On approval: scouts answer section 10, then the test-writer lands M0's failing tests |
| Blockers | None besides approval |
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
