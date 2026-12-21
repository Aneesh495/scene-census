#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$(uname -s)" = Linux ]; then
  uv venv --allow-existing --python 3.13
  uv pip install --no-cache --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0'
else
  uv venv --allow-existing --python 3.13
fi
uv pip install --no-cache -e . 'build==1.4.0'
