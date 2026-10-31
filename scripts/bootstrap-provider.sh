#!/bin/bash
# Rebuild the research checkout of the Darkbloom provider under vendor/d-inference
# from one pinned commit plus uli's patch files, then build the provider.
#
# vendor/d-inference  Layr-Labs/d-inference at D_INFERENCE_PIN with its
#                     submodules libs/mlx-swift-lm, libs/mlx-swift (recursive)
#                     and libs/mlx at the gitlinks that commit records.
#
# Patches, applied in filename order, each after git apply --check:
#   patches/mlx-swift-lm-7933a0fa/*.patch  to vendor/d-inference/libs/mlx-swift-lm
#   patches/d-inference/*.patch            to vendor/d-inference:
#     0000-build-on-swift-6-3       the provider builds on Swift 6.3
#     0001-uli-research-hooks       ULIResearch, the host protocol and the hook points
#     0002-uli-research-host        uli's node package and the ULIResearchHost target
#
# The patched provider depends on uli's node package by relative path (design 0006
# section 10.2). ULI_MLX_SWIFT_LM_PATH and ULI_MLX_SWIFT_PATH are exported for every
# swift and make call below, so ULINode builds against the provider's own
# libs/mlx-swift-lm and libs/mlx-swift and SwiftPM sees one location per identity.
#
# The build is the one d-inference documents: make provider-build, which runs
# swift build in provider-swift and then scripts/fetch-metallib.sh to compile the
# MLX kernels beside the binary (docs/developer/build.md in that repository).
#
# Safe to run again: the checkout is reset to its pin, cleaned, and re-patched.
# provider-swift/.build survives so SwiftPM can build incrementally; the Metal
# library cache lives in vendor/d-inference-metallib-cache for the same reason.
#
# The Darkbloom License Agreement limits what this checkout may be used for; see
# patches/README.md. The result never enters uli's product path.
#
# Usage: scripts/bootstrap-provider.sh [--unpatched] [--no-build] [--clean-build]
#   --unpatched    apply no patches: the baseline provider
#   --no-build     stop after the checkout and the patches
#   --clean-build  delete provider-swift/.build and the Metal cache first

set -euo pipefail

D_INFERENCE_PIN=6ffeaf06c2e9541fa095f4b8194b527c93458523
# The libs/mlx-swift-lm gitlink recorded at D_INFERENCE_PIN. The patch set in
# patches/mlx-swift-lm-7933a0fa is made against this commit, so the script stops
# if the pin ever points somewhere else.
MLX_SWIFT_LM_PROVIDER_PIN=7933a0faad62559a010a1126241c61a1822315d9

patched=1
build=1
clean_build=0
for arg in "$@"; do
    case "$arg" in
        --unpatched) patched=0 ;;
        --no-build) build=0 ;;
        --clean-build) clean_build=1 ;;
        *)
            echo "usage: $0 [--unpatched] [--no-build] [--clean-build]" >&2
            exit 2
            ;;
    esac
done

root=$(cd "$(dirname "$0")/.." && pwd)
vendor="$root/vendor"
dir="$vendor/d-inference"
lm="$dir/libs/mlx-swift-lm"
mkdir -p "$vendor"

if [ ! -d "$dir/.git" ]; then
    git clone --quiet --filter=blob:none --no-checkout \
        "https://github.com/Layr-Labs/d-inference.git" "$dir"
fi
git -C "$dir" fetch --quiet origin "$D_INFERENCE_PIN" 2>/dev/null || true
git -C "$dir" checkout --quiet --force "$D_INFERENCE_PIN"
git -C "$dir" reset --quiet --hard "$D_INFERENCE_PIN"
git -C "$dir" clean --quiet -fdx -e provider-swift/.build
echo "d-inference at $(git -C "$dir" rev-parse --short=9 HEAD)"

# Submodules at the recorded gitlinks, not at the branch tips.
git -C "$dir" submodule sync --quiet --recursive
git -C "$dir" submodule update --quiet --init --recursive --force \
    --filter=blob:none libs/mlx-swift-lm libs/mlx-swift libs/mlx
git -C "$dir" submodule foreach --quiet --recursive \
    'git reset --quiet --hard && git clean --quiet -fdx'
for sub in libs/mlx-swift-lm libs/mlx-swift libs/mlx; do
    echo "$sub at $(git -C "$dir/$sub" rev-parse --short=8 HEAD)"
done

recorded=$(git -C "$dir" rev-parse HEAD:libs/mlx-swift-lm)
if [ "$recorded" != "$MLX_SWIFT_LM_PROVIDER_PIN" ] ||
    [ "$(git -C "$lm" rev-parse HEAD)" != "$MLX_SWIFT_LM_PROVIDER_PIN" ]; then
    echo "libs/mlx-swift-lm is at $(git -C "$lm" rev-parse HEAD), recorded $recorded;" \
        "patches/mlx-swift-lm-7933a0fa expects $MLX_SWIFT_LM_PROVIDER_PIN" >&2
    exit 1
fi

apply_set() {
    local repo=$1 patch_dir=$2 required=$3 count=0 patch
    shopt -s nullglob
    for patch in "$patch_dir"/*.patch; do
        git -C "$repo" apply --check "$patch"
        git -C "$repo" apply "$patch"
        echo "applied $(basename "$patch") to ${repo#"$vendor/"}"
        count=$((count + 1))
    done
    shopt -u nullglob
    if [ "$count" -eq 0 ]; then
        if [ "$required" = required ]; then
            echo "no patches in $patch_dir" >&2
            exit 1
        fi
        echo "no patches in ${patch_dir#"$root"/}"
    fi
}

if [ "$patched" -eq 1 ]; then
    apply_set "$lm" "$root/patches/mlx-swift-lm-7933a0fa" required
    apply_set "$dir" "$root/patches/d-inference" optional
else
    echo "unpatched: no patches applied"
fi

[ "$build" -eq 1 ] || exit 0

export METALLIB_CACHE_DIR="$vendor/d-inference-metallib-cache"
# Physical paths, so they match the paths SwiftPM resolves for the provider's own
# ../libs dependencies when vendor/ is a symlink.
ULI_MLX_SWIFT_LM_PATH=$(cd "$lm" && pwd -P)
ULI_MLX_SWIFT_PATH=$(cd "$dir/libs/mlx-swift" && pwd -P)
export ULI_MLX_SWIFT_LM_PATH ULI_MLX_SWIFT_PATH
if [ "$clean_build" -eq 1 ]; then
    rm -rf "$dir/provider-swift/.build" "$METALLIB_CACHE_DIR"
fi

SECONDS=0
make -C "$dir" provider-build
echo "provider build finished in ${SECONDS}s"
