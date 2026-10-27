# Test the node

> Last updated: 2026-10-27

How to run the node's three test targets and read the result. Every run goes
through `scripts/test-node.sh`, which also enforces the repository tripwire.

## Prerequisites

1. The node builds; see [Build the node](build.md).
2. For `ULIAcceptanceTests` only: the Qwen3.5-9B artifact in
   `~/.uli/models/Qwen3.5-9B-MLX-4bit-mtp`. Without it those tests fail; they
   never skip.

## Steps

1. Run every test:

   ```sh
   scripts/test-node.sh
   ```

   The script builds the tests, copies `mlx.metallib` from the vendor directory
   into every test bundle, and runs `swift test --skip-build --no-parallel`.

2. Run a subset by passing a filter through to `swift test`:

   ```sh
   scripts/test-node.sh --filter AdapterBank
   ```

## Verify

The script prints `test-node: tests run: N, skipped lines: 0` and exits 0 only
when N is above zero, no line reports a skip, and `swift test` exits 0.

## Test targets

| Target | Model | Covers |
|---|---|---|
| `ULINodeTests` | A tiny random Qwen3.5: 4 layers (3 gated-delta, 1 attention), hidden 128, 4-bit group 64, fixed seed | Patches `0001` and `0002`, design 0001 invariants 1 to 7, design 0003, review fixes F2 and F4, A5 and A6 at small scale |
| `ULIAcceptanceTests` | The real artifact | A3 (memory) and A5 (20 prompts, 64 tokens) |
| `ULIMeasureTests` | None | Evidence bundles, probes, sampler, statistics, schedule and verdicts (design 0002) |

A1, A2 and A3's measured values come from `uli-bench` runs; see [Run a measurement](measure.md).

## Troubleshooting

| Symptom | Cause |
|---|---|
| `test-node: FAIL, zero tests ran` | The filter matched nothing, or the test process crashed before reporting |
| A crash with `[Primitive::vjp] Not implemented for CustomKernel` | Patch `0001` is missing from the vendor checkout; run `scripts/bootstrap.sh` |
| A test name containing the word "skipped" trips the tripwire | The skip check is a text match; rename the test |

## Related

- [Design 0001: node M0 seams](../design/0001-node-m0-seams.md)
- [Spec 0001, section 7](../specs/0001-uli-v1.md)
