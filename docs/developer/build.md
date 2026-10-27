# Build the node

> Last updated: 2026-10-27

How to build uli's node from a fresh clone. The node depends on a patched,
pinned copy of Layr-Labs `mlx-swift-lm`, which `scripts/bootstrap.sh` rebuilds
locally; nothing is fetched from a uli-owned mirror.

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

## Related

- [Spec 0001, section 4.7](../specs/0001-uli-v1.md)
- [Upstream patches](../../patches/README.md)
- [Design 0001: node M0 seams](../design/0001-node-m0-seams.md)
