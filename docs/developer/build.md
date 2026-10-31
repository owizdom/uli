# Build the node

> Last updated: 2026-10-31

How to build uli's node from a fresh clone, and how to build the Darkbloom
provider for the M3 patch work. The node depends on a patched, pinned copy of
Layr-Labs `mlx-swift-lm`, which `scripts/bootstrap.sh` rebuilds locally;
nothing is fetched from a uli-owned mirror.

## Prerequisites

| Requirement | Why |
|---|---|
| macOS 14 or later on Apple Silicon | MLX needs Metal |
| Xcode with the Metal toolchain (`xcrun --find metal` succeeds) | Compiling the MLX kernels |
| Swift 6.2 or later | The pinned `mlx-swift-lm` declares tools version 6.2 |
| `cmake` | Building `mlx.metallib` |
| About 2 GB free disk for the vendor checkouts and build | |

## Steps

1. Rebuild the vendor checkouts and the Metal library:

   ```sh
   scripts/bootstrap.sh
   ```

   This clones `mlx-swift-lm` and `mlx-swift` at their pins into the git-ignored
   vendor directory, applies every patch in `patches/mlx-swift-lm/`, and builds
   `mlx.metallib` beside them. Running it again resets both checkouts to their
   pins and re-applies the patches; the Metal library is rebuilt only when the
   `mlx-swift` pin changes.

2. Build the node package:

   ```sh
   cd node && swift build
   ```

3. Copy the Metal library next to any binary or test bundle that links MLX. A
   SwiftPM build compiles no Metal kernels, and MLX looks for `mlx.metallib`
   beside the binary first.

## Verify

`swift build` in `node/` ends with `Build complete!`, and `git -C
vendor/mlx-swift-lm diff --stat` lists exactly the files the patches touch.

## Troubleshooting

| Symptom | Cause |
|---|---|
| A patch fails `git apply --check` | The pin in `scripts/bootstrap.sh` moved without regenerating the patch |
| MLX aborts with a missing default metallib | `mlx.metallib` is not beside the running binary (step 3) |

## Build the research provider

M3 patches the Darkbloom provider, the `darkbloom` program from
Layr-Labs/d-inference. The Darkbloom License Agreement limits where that code
may run (see [upstream patches](../../patches/README.md)), so the provider is a
local research build and never part of the node or the hub. It needs the
prerequisites above and network access to GitHub. d-inference's release lane
requires Apple Swift 6.4 and the macOS 27 SDK (its
`prepare-provider-release-toolchain.sh` script checks both), and the pinned
commit does not compile on Apple Swift 6.3.3 (see the troubleshooting table).
Run one provider build at a time per checkout: d-inference forbids sharing an
active Swift scratch path.

1. Build the provider with uli's patches:

   ```sh
   scripts/bootstrap-provider.sh
   ```

   The script clones d-inference at the commit named by `D_INFERENCE_PIN` in
   the script into the git-ignored vendor directory and checks out the
   submodules `libs/mlx-swift-lm`, `libs/mlx-swift` (recursively) and
   `libs/mlx` at the commits that d-inference commit records. It stops if
   `libs/mlx-swift-lm` is not at the commit `patches/mlx-swift-lm-7933a0fa`
   was made against. It then applies `patches/mlx-swift-lm-7933a0fa/*.patch` to
   `libs/mlx-swift-lm` and any `patches/d-inference/*.patch` to the d-inference
   root, each after `git apply --check`, and runs d-inference's own `make
   provider-build`: `swift build` in its `provider-swift` package, then its
   `fetch-metallib.sh` script, which compiles `mlx.metallib` beside the
   binary. Running it again resets every checkout to its commit and applies the
   patches again; `provider-swift/.build` and the Metal library cache survive.

2. Build the unpatched baseline for comparison:

   ```sh
   scripts/bootstrap-provider.sh --unpatched
   ```

3. Check that every patch set still applies to a fresh copy of its base:

   ```sh
   scripts/check-patches.sh
   ```

| Flag | Effect |
|---|---|
| `--unpatched` | Applies no patch |
| `--no-build` | Stops after the checkout and the patches |
| `--clean-build` | Deletes `provider-swift/.build` and the Metal library cache first |

### Verify the provider build

`scripts/bootstrap-provider.sh` ends with `provider build finished in <N>s`
and exit status 0. `scripts/check-patches.sh` ends with `check-patches: all
sets apply`, and exits 1 when a patch fails or when a set that exists has no
patch.

### Troubleshooting the provider build

| Symptom | Cause |
|---|---|
| `libs/mlx-swift-lm is at ..., recorded ...` | `D_INFERENCE_PIN` moved to a commit with another `libs/mlx-swift-lm` gitlink; rebase `patches/mlx-swift-lm-7933a0fa` and update `MLX_SWIFT_LM_PROVIDER_PIN` in the same change |
| `no patches in ...` | `patches/mlx-swift-lm-7933a0fa` is empty; use `--unpatched` for the baseline |
| `initializer for conditional binding must have Optional type` in `GLM5NextCalibrationInstalledOwner.swift`, or `closure captures 'upstream' before it is declared` in `PromptTokenCache.swift` | Apple Swift 6.3.3 (Xcode 26.6) rejects these two `ProviderCore` files, patched or not. Build with a Swift 6.4 toolchain [INFERENCE: not tried with 6.4] |
| `swift build` fails after switching between patched and unpatched | Run again with `--clean-build` to rule out a stale `provider-swift/.build` |

## Related

- [Spec 0001, section 4.7](../specs/0001-uli-v1.md)
- [Upstream patches](../../patches/README.md)
- [Design 0001: node M0 seams](../design/0001-node-m0-seams.md)
