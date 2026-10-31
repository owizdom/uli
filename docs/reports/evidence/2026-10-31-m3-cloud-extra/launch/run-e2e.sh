#!/bin/bash
cd /Users/mrm/uli
export PROVIDER=/Users/mrm/uli/vendor/d-inference/provider-swift/.build/arm64-apple-macosx/debug/darkbloom
export ULI=/Users/mrm/m3/ulibin/uli HUB=/Users/mrm/m3/ulibin/uli MODEL_ID=Qwen3.5-9B
export A2_ARM1=/Users/mrm/m3/a2-arm1.json
export PY=$(/Users/mrm/.local/bin/uv python find 3.11)
unset DARKBLOOM_ULI_ZERO_LOAD_HEADROOM
demo/m3-provider.sh
echo "M3-RUN EXIT=$?"
