# uli

uli trains a customer's LoRA adapter inside a running inference engine, on the base model that engine already holds in memory, in the gaps between requests. Any Mac serving the same base model can then serve the finished adapter.

The name comes from uli, the Igbo art of drawing designs on skin and walls with dye from the uli plant. The design changes how the surface looks without changing the surface, and it fades within about a week. An adapter does the same to a model: a small design of the customer's own on a shared, unchanged base.

Status: [spec 0001](docs/specs/0001-uli-v1.md) proposed, nothing built yet. The evidence behind it is in [the 2026-10-27 report](docs/reports/2026-10-27-darkbloom-gap-and-prior-art.md).

## Layout

| Path | Contents |
|---|---|
| `node/` | Swift: the on-Mac engine, co-resident trainer and adapter cache (planned, M0) |
| `hub/` | Go: job API, dataset and adapter store, routing, the `uli` CLI (planned, M2) |
| `demo/` | Dataset preparation and the end-to-end script (planned) |
| `patches/` | Changes to upstream engines, kept apart from uli's own code |
| `papers/` | The research paper |
| `docs/` | Documentation; start at [docs/README.md](docs/README.md) |
| `scripts/` | Repository tooling |

## Boundaries

- uli's directories hold only uli's own code. Layr-Labs/d-inference is under the Darkbloom License Agreement, so none of its source is copied here; see [patches/README.md](patches/README.md).
- The node builds on Layr-Labs `mlx-swift-lm`, `mlx-swift` and `mlx`, which are MIT-licensed, at the commits d-inference pins.

## Checks

```sh
make docs-check
```
