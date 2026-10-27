#!/bin/bash
# Rebuild uli's upstream checkouts under vendor/ from pinned commits plus the
# patch files in patches/mlx-swift-lm/, then build mlx.metallib.
#
# vendor/mlx-swift-lm  Layr-Labs/mlx-swift-lm at MLX_SWIFT_LM_PIN, patched.
#                      node/Package.swift depends on it by local path.
# vendor/mlx-swift     Layr-Labs/mlx-swift at MLX_SWIFT_PIN with its mlx
#                      submodule, used only to build the Metal library.
# vendor/mlx.metallib  Every MLX kernel compiled ahead of time. SwiftPM builds
#                      none, so it is copied next to each binary that links MLX.
#
# Safe to run again: checkouts are reset to their pins and re-patched, and the
# Metal library is rebuilt only when its stamp does not match MLX_SWIFT_PIN.
#
# Usage: scripts/bootstrap.sh

set -euo pipefail

MLX_SWIFT_LM_PIN=aee6ebb6835c62feda80000c83f81f2788cc9822
# The mlx-swift commit that mlx-swift-lm's Package.swift resolves at the pin.
MLX_SWIFT_PIN=eedca444432296c52d02b2595564ada936131633

root=$(cd "$(dirname "$0")/.." && pwd)
vendor="$root/vendor"
mkdir -p "$vendor"

checkout() {
    local name=$1 pin=$2 dir="$vendor/$1"
    if [ ! -d "$dir/.git" ]; then
        git clone --quiet --filter=blob:none --no-checkout \
            "https://github.com/Layr-Labs/$name.git" "$dir"
    fi
    git -C "$dir" fetch --quiet origin "$pin" 2>/dev/null || true
    git -C "$dir" checkout --quiet --force "$pin"
    git -C "$dir" reset --quiet --hard "$pin"
    git -C "$dir" clean --quiet -fdx
    echo "$name at $(git -C "$dir" rev-parse --short=8 HEAD)"
}

checkout mlx-swift-lm "$MLX_SWIFT_LM_PIN"
shopt -s nullglob
for patch in "$root"/patches/mlx-swift-lm/*.patch; do
    git -C "$vendor/mlx-swift-lm" apply --check "$patch"
    git -C "$vendor/mlx-swift-lm" apply "$patch"
    echo "applied $(basename "$patch")"
done
shopt -u nullglob

checkout mlx-swift "$MLX_SWIFT_PIN"
git -C "$vendor/mlx-swift" submodule update --quiet --init Source/Cmlx/mlx

stamp="$vendor/mlx.metallib.pin"
if [ -f "$vendor/mlx.metallib" ] && [ "$(cat "$stamp" 2>/dev/null)" = "$MLX_SWIFT_PIN" ]; then
    echo "mlx.metallib up to date"
else
    "$vendor/mlx-swift/scripts/build-metallib.sh" build "$vendor/mlx.metallib"
    echo "$MLX_SWIFT_PIN" > "$stamp"
fi
