#!/bin/bash
# Check that each patch set applies, in order, to a fresh copy of its base.
#
#   patches/mlx-swift-lm/            to Layr-Labs/mlx-swift-lm at the pin in scripts/bootstrap.sh
#   patches/mlx-swift-lm-7933a0fa/   to Layr-Labs/mlx-swift-lm at the pin in scripts/bootstrap-provider.sh
#   patches/d-inference/             to Layr-Labs/d-inference at the pin in scripts/bootstrap-provider.sh
#
# A fresh copy is a detached git worktree of the base commit, made from the
# partial clone under vendor/ (created when missing, never checked out or
# reset). Each patch is checked with git apply --check and then applied, so a
# later patch sees the earlier ones. All sets are checked before the exit status
# is chosen.
#
# Tripwire: a set whose directory exists with no *.patch file fails. The first
# two sets must exist. patches/d-inference/ is skipped until it is created.
#
# Usage: scripts/check-patches.sh
# Exit status: 0 when every set applies, 1 on any failure.

set -uo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
vendor="$root/vendor"
patches="${ULI_PATCHES_ROOT:-$root/patches}"
mkdir -p "$vendor"

# The pins have one home each: the bootstrap script that builds from them.
pin_of() {
    sed -n "s/^$2=\\([0-9a-f]\\{40\\}\\).*/\\1/p" "$1" | head -n 1
}
LM_PIN=$(pin_of "$root/scripts/bootstrap.sh" MLX_SWIFT_LM_PIN)
LM_PROVIDER_PIN=$(pin_of "$root/scripts/bootstrap-provider.sh" MLX_SWIFT_LM_PROVIDER_PIN)
D_INFERENCE_PIN=$(pin_of "$root/scripts/bootstrap-provider.sh" D_INFERENCE_PIN)
for pin in "$LM_PIN" "$LM_PROVIDER_PIN" "$D_INFERENCE_PIN"; do
    if [ -z "$pin" ]; then
        echo "FAIL could not read a pin from scripts/bootstrap.sh or scripts/bootstrap-provider.sh" >&2
        exit 1
    fi
done

scratch=$(mktemp -d "$vendor/check-patches.XXXXXX")
trees=()
cleanup() {
    local entry
    for entry in "${trees[@]+"${trees[@]}"}"; do
        git -C "${entry%%|*}" worktree remove --force "${entry#*|}" 2>/dev/null || true
        git -C "${entry%%|*}" worktree prune 2>/dev/null || true
    done
    rm -rf "$scratch"
}
trap cleanup EXIT

failures=0
fail() {
    echo "FAIL $*" >&2
    failures=$((failures + 1))
}

# check_set <label> <repo name> <repo url> <base commit> <patch dir> <required|optional>
check_set() {
    local label=$1 name=$2 url=$3 base=$4 dir=$5 required=$6
    local repo="$vendor/$name" tree patch count=0 files=()

    if [ ! -d "$dir" ]; then
        if [ "$required" = required ]; then
            fail "$label: patch directory ${dir#"$root"/} is missing"
        else
            echo "skip $label: ${dir#"$root"/} does not exist yet"
        fi
        return
    fi
    shopt -s nullglob
    files=("$dir"/*.patch)
    shopt -u nullglob
    if [ "${#files[@]}" -eq 0 ]; then
        fail "$label: ${dir#"$root"/} has no .patch files"
        return
    fi

    if [ ! -d "$repo/.git" ]; then
        git clone --quiet --filter=blob:none --no-checkout "$url" "$repo" ||
            { fail "$label: cannot clone $url"; return; }
    fi
    git -C "$repo" cat-file -e "$base^{commit}" 2>/dev/null ||
        git -C "$repo" fetch --quiet origin "$base" 2>/dev/null || true
    tree="$scratch/$label"
    if ! git -C "$repo" worktree add --quiet --detach "$tree" "$base" 2>/dev/null; then
        fail "$label: cannot check out base ${base:0:9} from $name"
        return
    fi
    trees+=("$repo|$tree")

    for patch in "${files[@]}"; do
        if ! git -C "$tree" apply --check "$patch"; then
            fail "$label: $(basename "$patch") does not apply to ${base:0:9}"
            return
        fi
        git -C "$tree" apply "$patch" ||
            { fail "$label: $(basename "$patch") failed to apply to ${base:0:9}"; return; }
        count=$((count + 1))
    done
    echo "ok   $label: $count patches apply in order to $name ${base:0:9}"
}

check_set mlx-swift-lm-aee6ebb6 mlx-swift-lm \
    https://github.com/Layr-Labs/mlx-swift-lm.git "$LM_PIN" "$patches/mlx-swift-lm" required
check_set mlx-swift-lm-7933a0fa mlx-swift-lm \
    https://github.com/Layr-Labs/mlx-swift-lm.git "$LM_PROVIDER_PIN" "$patches/mlx-swift-lm-7933a0fa" required
check_set d-inference-6ffeaf06c d-inference \
    https://github.com/Layr-Labs/d-inference.git "$D_INFERENCE_PIN" "$patches/d-inference" optional

if [ "$failures" -ne 0 ]; then
    echo "check-patches: $failures failure(s)" >&2
    exit 1
fi
echo "check-patches: all sets apply"
