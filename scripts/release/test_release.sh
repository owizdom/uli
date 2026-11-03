#!/bin/bash
# IN1: install.sh installs a build whose SHA-256 matches and refuses one that does not.
# Offline: uses a fake file via file:// URLs. Usage: scripts/release/test_release.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
fail=0
check() { # name, command...
    local name=$1; shift
    if "$@"; then echo "ok   $name"; else echo "FAIL $name"; fail=1; fi
}
# ULI_RELEASE_SRC points the suite at a copy of scripts/release (used for mutation proofs).
src=${ULI_RELEASE_SRC:-$here}
install=$src/install.sh

printf 'fake uli binary\n' > "$tmp/uli-fake"
good=$(shasum -a 256 "$tmp/uli-fake" | awk '{print $1}')
bad=0000000000000000000000000000000000000000000000000000000000000000
url="file://$tmp/uli-fake"

case_match() {
    local d=$tmp/dest-ok; mkdir -p "$d"
    bash "$install" "$url" "$good" "$d" >/dev/null 2>&1 || return 1
    [ -f "$d/uli" ] || return 1
    cmp -s "$d/uli" "$tmp/uli-fake" || return 1
    [ "$(stat -f %Lp "$d/uli" 2>/dev/null || stat -c %a "$d/uli")" = 755 ]
}
case_mismatch() {
    local d=$tmp/dest-bad; mkdir -p "$d"
    [ -f "$install" ] || return 1
    if bash "$install" "$url" "$bad" "$d" >/dev/null 2>&1; then return 1; fi
    [ ! -e "$d/uli" ]
}
build_once() {
    [ -s "$tmp/out/uli-darwin-arm64" ] && return 0
    command -v go >/dev/null 2>&1 || { echo "     (go not on PATH: build cannot run)"; return 1; }
    bash "$src/build.sh" "$tmp/out" >/dev/null 2>&1
}
case_build() {
    build_once || return 1
    local o=$tmp/out
    [ -s "$o/uli-darwin-arm64" ] && [ -s "$o/uli-darwin-arm64.sha256" ] || return 1
    local want; want=$(awk '{print $1}' "$o/uli-darwin-arm64.sha256")
    [ "$want" = "$(shasum -a 256 "$o/uli-darwin-arm64" | awk '{print $1}')" ]
}
case_arm64() {
    build_once || return 1
    local f; f=$(file "$tmp/out/uli-darwin-arm64")
    case "$f" in *Mach-O*arm64*) ;; *) echo "     file says: $f"; return 1;; esac
    case "$f" in *x86_64*) return 1;; esac
    return 0
}
case_default_dest() {
    local h=$tmp/home; mkdir -p "$h"
    HOME=$h bash "$install" "$url" "$good" >/dev/null 2>&1 || return 1
    [ -f "$h/.local/bin/uli" ] && cmp -s "$h/.local/bin/uli" "$tmp/uli-fake"
}
case_no_temp() {
    local d=$tmp/dest-clean; mkdir -p "$d"
    bash "$install" "$url" "$bad" "$d" >/dev/null 2>&1 && return 1
    local left; left=$(ls -A "$d")
    [ -z "$left" ] || { echo "     left behind: $left"; return 1; }
}
check "IN1 matching sha installs uli mode 755" case_match
check "IN1 mismatched sha refuses and installs nothing" case_mismatch
check "IN1 build.sh writes binary and matching .sha256 (fails if go is absent)" case_build
check "IN1 build.sh output is a macOS arm64 binary" case_arm64
check "IN1 no destination argument installs to HOME/.local/bin" case_default_dest
check "IN1 sha mismatch leaves no temp file in the destination" case_no_temp
[ "$fail" -eq 0 ] || { echo "test_release: FAILED" >&2; exit 1; }
echo "test_release: all passed"
