<p align="center"><img src="assets/logo.svg" width="96" alt="uli logo"></p>

# uli

uli trains a customer's LoRA adapter inside a running inference engine, on the base model that engine already holds in memory, in the gaps between requests. Any Mac serving the same base model can then serve the finished adapter.

The name comes from uli, the Igbo art of drawing designs on skin and walls with dye from the uli plant. The design changes how the surface looks without changing the surface, and it fades within about a week. An adapter does the same to a model: a small design of the customer's own on a shared, unchanged base.

## Status

Milestones M0 to M3 of [spec 0001](docs/specs/0001-uli-v1.md) are closed on Qwen3.5-9B (4-bit).

- M0 and M1: training runs in the engine's idle gaps on a 16 GB M1 Pro, on EngineV2 with several adapters batched side by side.
- M2: the hub and the `uli` CLI. Submit a dataset, watch the job, chat with the adapter; a job survives the node being killed.
- M3: uli runs inside the patched Darkbloom provider on a rented 24 GB M6. A 5-hour job trained an adapter that scored 91 of 100, and serving latency stayed within its limit throughout ([M3 close report](docs/reports/2026-10-31-m3-close.md)).
- Phase 0, toward a free private alpha: `uli mcp` and a skill so an agent can run the whole loop, tester keys with per-tester isolation, release and install scripts, usage metrics with `uli stats`, and a full audit of the alpha work.

Parked on 20 December 2026. Everything above is built and measured, and the private alpha has not opened. Training works; what is missing is demand for training jobs, so no new work is planned until that exists. The code, the paper and the reports stay public under MIT. The [roadmap](docs/roadmap.md) lists what was next.

| Acceptance test | State on EngineV2 | Evidence |
|---|---|---|
| A1, an adapter trained in the gaps learns a real task | Pass: 91.2% from the query alone against the base's 73.6% with every label, +17.6 against +15; training through idle calls is bit-identical to training alone over 200 micro-steps | [M1 close report](docs/reports/2026-10-29-m1-close.md) |
| A2, training adds at most one piece of wait under load | Pass at 0.2 requests per second: longest piece p99 0.145 s against 0.25 s; at least 1.3 optimizer updates per minute against 1.0 | [M1 close report](docs/reports/2026-10-29-m1-close.md) |
| A3, training adds little memory and never copies the base | Pass: peak added 0.30 GB against 1.0 GB | [M1 close report](docs/reports/2026-10-29-m1-close.md) |
| A4, mixed-adapter batches match upstream LoRA | Pass: 20 of 20 prompts, first 64 tokens identical | `scripts/test-node.sh` |
| A5, base requests unchanged while a job trains | Pass on the real model, alone and beside adapter rows | `scripts/test-node.sh` |
| A6, serving between training pieces leaves training unchanged | Pass on the tiny test model | `scripts/test-node.sh` |
| A7, a job survives a node restart | Pass: two SIGKILLs, each resumed from the last checkpoint; the final adapter equals one trained without a restart in all 304 arrays | [M2 close report](docs/reports/2026-10-30-m2-close.md) |
| A8, end to end through the hub | Pass: 90 of 100 held-out rows against the base's 69, +21 against +15 | [M2 close report](docs/reports/2026-10-30-m2-close.md) |
| A9, routing and assignment follow the spec | Pass: every rule has a passing and a refusing case | `scripts/test-hub.sh` |
| A10, training data does not outlive the job | Pass after success, failure and cancel; no training text left on the node | [M2 close report](docs/reports/2026-10-30-m2-close.md) |

The table covers M0 to M2. Close reports: [M3](docs/reports/2026-10-31-m3-close.md), [M2](docs/reports/2026-10-30-m2-close.md), [M1](docs/reports/2026-10-29-m1-close.md), [M0](docs/reports/2026-10-28-m0-close.md). The research behind the project is in [the 2026-10-27 gap and prior-art report](docs/reports/2026-10-27-darkbloom-gap-and-prior-art.md); the current step is in [the journal](docs/JOURNAL.md).

## Layout

| Path | Contents |
|---|---|
| `node/` | Swift: base model, adapter layer, bank and store, trainer, the M0 scheduler and the EngineV2 scheduler (`ULINode`); the HTTP node (`uli-node`); measurement runs (`ULIMeasure`, `uli-bench`) |
| `hub/` | Go: job API, dataset and adapter store, routing, tester keys, usage metrics, the `uli` CLI and `uli mcp` |
| `skills/` | The uli skill for agents |
| `demo/` | Banking77 data preparation for test A1, and `e2e.sh`, the whole hub loop in one command |
| `patches/` | Changes to upstream engines, kept apart from uli's own code |
| `papers/` | The research paper |
| `docs/` | Documentation; start at [docs/README.md](docs/README.md), or the [node overview](docs/architecture/overview.md) |
| `scripts/` | Bootstrap, test runners, docs check, release and alpha health scripts |

## Boundaries

- uli's directories hold only uli's own code. Layr-Labs/d-inference is under the Darkbloom License Agreement, so none of its source is copied here; see [patches/README.md](patches/README.md).
- The node builds on Layr-Labs `mlx-swift-lm`, `mlx-swift` and `mlx`, which are MIT-licensed, from the commit d-inference pins, plus three patches in `patches/mlx-swift-lm/`.

## Build and check

```sh
scripts/bootstrap.sh        # vendor checkouts, patches, mlx.metallib
scripts/test-node.sh        # all node tests; fails on zero tests or any skip
make docs-check             # documentation lint
```

Measurement runs are described in [docs/developer/measure.md](docs/developer/measure.md).

## Infrastructure

uli's Macs come from [MyRemoteMac](https://myremotemac.com), dedicated Mac mini servers for open-source projects. The 24 GB measurements in M3 ran on one of their Mac minis, and the private alpha's host will too.

## Contributing and licence

See [CONTRIBUTING.md](CONTRIBUTING.md). uli's own code is under the [MIT License](LICENSE). The patch files in `patches/mlx-swift-lm/` modify MIT-licensed upstream code and keep its copyright headers. Anything under `patches/d-inference/` stays under the Darkbloom License Agreement.
