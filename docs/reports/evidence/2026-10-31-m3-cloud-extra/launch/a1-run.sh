#!/bin/bash
# usage: a1-run.sh TREE REPORT_DIR   (TREE = ~/uli or ~/uli-base)
set -euo pipefail
tree=$1 reports=$2
export PATH=$HOME/m3/bin:$PATH
cd "$tree/vendor/d-inference"
if [ -d "$tree/patches" ] && [ "$tree" = "$HOME/uli" ]; then
  export ULI_MLX_SWIFT_LM_PATH=$(cd libs/mlx-swift-lm && pwd -P) ULI_MLX_SWIFT_PATH=$(cd libs/mlx-swift && pwd -P)
fi
unset DARKBLOOM_ULI_RESEARCH
python3 provider-swift/Tests/test_protocol_fixture_resources.py
python3 scripts/test-stage-test-metallib.py
python3 scripts/test-stage-swiftpm-resource-bundles.py
cd provider-swift
swift build --build-tests
bin=$(swift build --show-bin-path)
cp ~/xfer/provider-mlx.metallib "$bin/mlx.metallib"
for b in "$bin"/*.xctest; do
  mkdir -p "$b/Contents/MacOS" "$b/Contents/Resources/mlx-swift_Cmlx.bundle/Contents/Resources"
  cp "$bin/mlx.metallib" "$b/Contents/MacOS/mlx.metallib"
  cp "$bin/mlx.metallib" "$b/Contents/Resources/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib"
done
mkdir -p "$reports"
PROVIDER_TEST_SHARD=1/1 PROVIDER_TEST_REPORT_DIR="$reports" ../scripts/run-provider-tests.sh
