#!/usr/bin/env bash
set -euo pipefail
case "${SCENE_DEVICE:-}" in
  cuda|mps) ;;
  *) printf '%s\n' 'Set SCENE_DEVICE to cuda or mps on the authorized machine.' >&2; exit 2;;
esac
corpus="$1"
manifest="$2"
output="$3"
source="$(git rev-parse HEAD)"
for detector in dense query; do
  for seed in 413 719 1153; do
    target="$output/$detector-$seed"
    .venv/bin/scene-census train --device "$SCENE_DEVICE" --profile small \
      --steps 12000 --batch 12 --seed "$seed" --detector "$detector" --source "$source" \
      --corpus "$corpus" --manifest "$manifest" --output "$target"
    .venv/bin/scene-census calibrate --device "$SCENE_DEVICE" --model "$target/model.safetensors" \
      --corpus "$corpus" --manifest "$manifest" --output "$target/calibration.json"
    .venv/bin/scene-census evaluate --device "$SCENE_DEVICE" --model "$target/model.safetensors" \
      --calibration "$target/calibration.json" --corpus "$corpus" --manifest "$manifest" --output "$target/test"
  done
done
