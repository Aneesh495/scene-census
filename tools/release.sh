#!/usr/bin/env bash
set -euo pipefail
campaign="$(cd "$1" && pwd)"
out="$(mkdir -p "$2" && cd "$2" && pwd)"
source_sha="$(git rev-parse HEAD)"
mode="$(".venv/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"])' "$campaign/receipt.json")"
test "$mode" = "$source_sha"
test -z "$(git status --porcelain --untracked-files=no)"
test ! -e "$out/SHA256SUMS"
if [ -n "${SCENE_PREFLIGHT_WHEEL:-}" ]; then
  test "$(basename "$SCENE_PREFLIGHT_WHEEL")" = scene_census-0.1.0rc3-py3-none-any.whl
  cp "$SCENE_PREFLIGHT_WHEEL" "$out/"
else
  .venv/bin/python -m build --wheel --outdir "$out"
fi
cp "$campaign/models/synthetic-dense-tiny-413/model.safetensors" "$out/"
cp "$campaign/models/synthetic-dense-tiny-413/calibration.json" "$out/"
cp "$campaign/models/coco-pilot-dense-tiny-413/model.safetensors" "$out/photo-model.safetensors"
cp "$campaign/models/coco-pilot-dense-tiny-413/calibration.json" "$out/photo-calibration.json"
tar -C "$campaign" -czf "$out/scene-census-campaign.tar.gz" .
cp "$campaign/browser/review-desktop.png" "$out/review-desktop.png"
cp "$campaign/browser/review-mobile.png" "$out/review-mobile.png"
.venv/bin/python tools/release_notes.py "$campaign" > "$out/RELEASE_NOTES.md"
(
  cd "$out"
  shasum -a 256 RELEASE_NOTES.md calibration.json model.safetensors review-desktop.png review-mobile.png     photo-calibration.json photo-model.safetensors scene-census-campaign.tar.gz \
    scene_census-0.1.0rc3-py3-none-any.whl > SHA256SUMS
  shasum -a 256 -c SHA256SUMS
)
