# uli

uli trains a customer's LoRA adapter inside a running inference engine, on the base model that engine already holds in memory, in the gaps between requests. Any Mac serving the same base model can then serve the finished adapter.

The name comes from uli, the Igbo art of drawing designs on skin and walls with dye from the uli plant. The design changes how the surface looks without changing the surface, and it fades within about a week. An adapter does the same to a model: a small design of the customer's own on a shared, unchanged base.

## Status

Milestone M0, the single-Mac core of [spec 0001](docs/specs/0001-uli-v1.md), is built and being measured; M1 starts only when M0 fully passes on Qwen3.5-9B (4-bit) on a 16 GB M1 Pro.

| Acceptance test | State | Evidence |
|---|---|---|
| A3, training adds little memory and never copies the base | Pass: peak added 0.20 GB | [A3 and A2 report](docs/reports/2026-10-27-layered-a3-a2.md) |
| A5, base requests unchanged while a job trains | Pass on the real model | [Journal](docs/JOURNAL.md) |
| A6, serving between training pieces leaves training unchanged | Pass on the tiny test model | `scripts/test-node.sh` |
| A2, training adds at most one piece of wait under load | Not yet: sublayer pieces cut typical pieces to 0.01 to 0.08 s; longest piece p99 0.83 s against 0.25 s, from the gated-delta backward and memory-pressure spikes | [A2 report with sublayer pieces](docs/reports/2026-10-28-a2-sublayer-pieces.md) |
| A1, an adapter trained in the gaps learns a real task | Not yet: first valid run (2 epochs) reached 86.2% against the base's 73.8%, +12.4 against the locked +15; one tuning round and one task change remain | [A1 two-epoch report](docs/reports/2026-10-28-a1-two-epochs.md) |

The current assessment is the [M0 go or no-go report](docs/reports/2026-10-28-m0-go-no-go.md). The research behind the project is in [the 2026-10-27 gap and prior-art report](docs/reports/2026-10-27-darkbloom-gap-and-prior-art.md); the current step is in [the journal](docs/JOURNAL.md).

## Layout

| Path | Contents |
|---|---|
| `node/` | Swift: base model, adapter layer and bank, trainer, scheduler (`ULINode`); measurement runs (`ULIMeasure`, `uli-bench`) |
| `hub/` | Go: job API, dataset and adapter store, routing, the `uli` CLI (planned, M2) |
| `demo/` | Banking77 data preparation for test A1 |
| `patches/` | Changes to upstream engines, kept apart from uli's own code |
| `papers/` | The research paper (planned after M2) |
| `docs/` | Documentation; start at [docs/README.md](docs/README.md), or the [node overview](docs/architecture/overview.md) |
| `scripts/` | Bootstrap, test runner and docs check |

## Boundaries

- uli's directories hold only uli's own code. Layr-Labs/d-inference is under the Darkbloom License Agreement, so none of its source is copied here; see [patches/README.md](patches/README.md).
- The node builds on Layr-Labs `mlx-swift-lm`, `mlx-swift` and `mlx`, which are MIT-licensed, from the commit d-inference pins, plus two patches in `patches/mlx-swift-lm/`.

## Build and check

```sh
scripts/bootstrap.sh        # vendor checkouts, patches, mlx.metallib
scripts/test-node.sh        # all node tests; fails on zero tests or any skip
make docs-check             # documentation lint
```

Measurement runs are described in [docs/developer/measure.md](docs/developer/measure.md).
