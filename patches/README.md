# Upstream patches

Changes uli makes to code it does not own live here as patch files, apart from uli's own code, so a reviewer can see exactly what is uli's and what is upstream's.

| Directory | Upstream | License | Base commit | How patches are made | Where they may run |
|---|---|---|---|---|---|
| `mlx-swift-lm/` | Layr-Labs/mlx-swift-lm | MIT | `aee6ebb6` | Patch files applied by `scripts/bootstrap.sh` to a fresh clone of the base in `vendor/` | Anywhere, including the uli node |
| `d-inference/` | Layr-Labs/d-inference | Darkbloom License Agreement | `bab16fe8a` | Patch files against the base, with the Darkbloom `LICENSE` copied beside the first patch | Only a local checkout, for research, and as contributions offered upstream. Never in the uli product path |

The Darkbloom License Agreement limits derivative works of d-inference to the Darkbloom platform (section 1), permits academic and security research and contributions (section 2), and bars competing hosted services (section 3). Spec 0001 section 4.7 records the rules uli follows; see [docs/specs/0001-uli-v1.md](../docs/specs/0001-uli-v1.md).

| Patch | Upstream | Milestone | Change |
|---|---|---|---|
| `mlx-swift-lm/0001` | `mlx-swift-lm` | M0 | Qwen3.5 text forward passes `useKernel: !training` to `gatedDeltaUpdate`, so a model in training mode can be differentiated |
| `mlx-swift-lm/0002` | `mlx-swift-lm` | M0 | A public `LayerwiseLanguageModel` protocol, conformed by Qwen3.5, to run one decoder layer, or one of its two sublayers, at a time ([design 0003](../docs/design/0003-layer-granular-stepping.md)) |
| `mlx-swift-lm/0003` | `mlx-swift-lm` | M1 | An optional `CBv2LoopObserver` on `EngineV2`: an idle call after the draining check where uli runs one training piece, a bracket around every target forward with the request ids in row order, and a count of forwards outside any bracket ([design 0004](../docs/design/0004-m1-adapter-serving-on-enginev2.md) section 2) |

All three patches exist and apply in order to the base. The evidence for `0001` and `0002` is in [the wave 0 report](../docs/reports/2026-10-27-wave0-scout-answers.md); for `0003`, in [the M1 scout A report](../docs/reports/2026-10-29-m1-scout-a-enginev2.md) and tests N1 to N7. With no observer installed, `0003` leaves the loop's scheduling unchanged.
