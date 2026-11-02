#!/bin/bash
# Download uli, verify its SHA-256, install atomically with mode 755.
# Usage: install.sh URL SHA256 [DEST_DIR]   (DEST_DIR defaults to $HOME/.local/bin)
# On a checksum mismatch nothing is installed and no temp file is left behind.
set -euo pipefail
url=${1:?usage: install.sh URL SHA256 [DEST_DIR]}
want=${2:?usage: install.sh URL SHA256 [DEST_DIR]}
dest=${3:-$HOME/.local/bin}
mkdir -p "$dest"
tmp=$(mktemp "$dest/.uli.XXXXXX")
trap 'rm -f "$tmp"' EXIT
curl -fsSL "$url" -o "$tmp"
got=$(shasum -a 256 "$tmp" | awk '{print $1}')
if [ "$got" != "$want" ]; then
    echo "install: checksum mismatch (want $want, got $got); nothing installed" >&2
    exit 1
fi
chmod 755 "$tmp"
mv -f "$tmp" "$dest/uli"
echo "installed $dest/uli"
