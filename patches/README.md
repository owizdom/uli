# Upstream patches

Changes uli makes to code it does not own live here as patch files, apart from uli's own code, so a reviewer can see exactly what is uli's and what is upstream's.

| Directory | Upstream | License | Base commit | How patches are made | Where they may run |
|---|---|---|---|---|---|
| `mlx-swift-lm/` | Layr-Labs/mlx-swift-lm | MIT | `aee6ebb6` | Patch files applied by `scripts/bootstrap.sh` to a fresh clone of the base in `vendor/` | Anywhere, including the uli node |
| `mlx-swift-lm-7933a0fa/` | Layr-Labs/mlx-swift-lm | MIT | `7933a0fa`, the `libs/mlx-swift-lm` gitlink of d-inference `6ffeaf06c` | The three patches above rebased onto the newer base, same numbering and subjects, applied by `scripts/bootstrap-provider.sh` to the submodule of the d-inference checkout | Anywhere (MIT), but used only inside the research provider checkout built by `scripts/bootstrap-provider.sh`. The uli node stays on `aee6ebb6` |
| `d-inference/` | Layr-Labs/d-inference | Darkbloom License Agreement | `6ffeaf06c` | Patch files against the base, with the Darkbloom `LICENSE` copied beside the first patch. Patches `0000` to `0003`, applied in order by `scripts/bootstrap-provider.sh`; see [Run the research provider](../docs/developer/run-provider.md) | Only a local checkout, for research, and as contributions offered upstream. Never in the uli product path |

The Darkbloom License Agreement limits derivative works of d-inference to the Darkbloom platform (section 1), permits academic and security research, privacy and security audits, and contributions made under a Contributor License Agreement (section 2), and bars competing hosted services (section 3). Spec 0001 section 4.7 records the rules uli follows; see [docs/specs/0001-uli-v1.md](../docs/specs/0001-uli-v1.md).

| Patch | Upstream | Milestone | Change |
|---|---|---|---|
| `mlx-swift-lm/0001` | `mlx-swift-lm` | M0 | Qwen3.5 text forward passes `useKernel: !training` to `gatedDeltaUpdate`, so a model in training mode can be differentiated |
| `mlx-swift-lm/0002` | `mlx-swift-lm` | M0 | A public `LayerwiseLanguageModel` protocol, conformed by Qwen3.5, to run one decoder layer, or one of its two sublayers, at a time ([design 0003](../docs/design/0003-layer-granular-stepping.md)) |
| `mlx-swift-lm/0003` | `mlx-swift-lm` | M1 | An optional `CBv2LoopObserver` on `EngineV2`: an idle call after the draining check where uli runs one training piece, a bracket around every target forward with the request ids in row order, and a count of forwards outside any bracket ([design 0004](../docs/design/0004-m1-adapter-serving-on-enginev2.md) section 2) |
| `mlx-swift-lm-7933a0fa/0001` | `mlx-swift-lm` | M3 | The same change as `mlx-swift-lm/0001`. The call now sits in `applyGatedDelta`, next to upstream's new `fuseQwen35Gates` argument |
| `mlx-swift-lm-7933a0fa/0002` | `mlx-swift-lm` | M3 | The same protocol and sublayer split as `mlx-swift-lm/0002`. `mixerBlock` takes upstream's new `positionIds` argument and passes it to full attention, as `callAsFunction` does |
| `mlx-swift-lm-7933a0fa/0003` | `mlx-swift-lm` | M3 | The same observer as `mlx-swift-lm/0003`; only the context lines and offsets differ |
| `d-inference/0000` | `d-inference` | M3 | Two closures in `ProviderCore` name a property through `self` where a local of the same name shadows it, so the provider builds on Swift 6.3, the minimum its build guide states; at `6ffeaf06c` it builds only on Swift 6.4 |
| `d-inference/0001` | `d-inference` | M3 | Research hooks: `ProviderCore/Research/ULIResearch.swift` (the `DARKBLOOM_ULI_RESEARCH` and `DARKBLOOM_ULI_ZERO_LOAD_HEADROOM` switches, the `ULIResearchHost` protocol and registry) and call sites in the slot factory, standalone server, bridge submission, scheduler translation and the local chat responder. With no host registered every site passes nil or does nothing |
| `d-inference/0002` | `d-inference` | M3 | Research host: the `ULIResearchHost` target with `ULIProviderHost` over uli's `HostedNode`, the `node` package dependency in `Package.swift`, and `ULIProviderHost.install` in `runLocalStandalone`. Inert unless `DARKBLOOM_ULI_RESEARCH` is exactly `1` |
| `d-inference/0003` | `d-inference` | M3 | Research tests: the `ULIResearchTests` target, R1 to R11 and L1, run with `ULI_ONLY_RESEARCH_TESTS=1` |

All ten patches exist and apply in order to their bases. The evidence for `0001` and `0002` is in [the wave 0 report](../docs/reports/2026-10-27-wave0-scout-answers.md); for `0003`, in [the M1 scout A report](../docs/reports/2026-10-29-m1-scout-a-enginev2.md) and tests N1 to N7. With no observer installed, `0003` leaves the loop's scheduling unchanged.

The rebased set has the same behaviour as the first. On `7933a0fa` the original `0001` fails at `Qwen35.swift` line 703 and the original `0002` fails one of its four hunks, both because upstream added arguments beside the lines uli changes. The original `0003` applies without change. The rebase edits context and argument lists only.

`scripts/check-patches.sh` applies each set, in order, to a fresh copy of its base and exits non-zero when a patch fails or when a set that exists has no patch. `scripts/bootstrap-provider.sh` builds the provider from the second and third rows; see [the build guide](../docs/developer/build.md).
