"""Render measured preview notes from the campaign on this commit."""

import argparse
from pathlib import Path

from scene_census.io import load_json

parser = argparse.ArgumentParser()
parser.add_argument("campaign", type=Path)
args = parser.parse_args()
receipt = load_json(args.campaign / "receipt.json")
browser = load_json(args.campaign / "browser" / "browser.json")
verification = load_json(args.campaign / "verify.json")
stress = load_json(args.campaign / "batch-stress.json")
panoramas = load_json(args.campaign / "panorama" / "exposure-comparison.json")
default = receipt["model_runs"]["synthetic-dense-tiny-413"]
print(f"""# Scene Census v0.1.0-preview.4

Source `{receipt['source']}`. CPU preview for local panoptic review and reproducible from-scratch experiments.

## Evidence

| Campaign | Detector | Width profile | Seed | Images | PQ | Median CPU time |
| --- | --- | --- | ---: | ---: | ---: | ---: |""")
for name, run in receipt["model_runs"].items():
    _, detector, profile, seed = name.rsplit("-", 3)
    metrics = run["metrics"]["all"]
    print(f"| {run['suite']} | {detector} | {profile} | {seed} | {metrics['images']} | "
          f"{metrics['pq']:.4f} | {run['performance']['median_ms']:.1f} ms |")
print("""
### Held-out synthetic unknown objects

Baseline and exposure variants used the same seeds, scenes, update count and inference budget. The exposure variant added three training silhouettes. The kite silhouette was absent from optimizer training. The calibrator saw separate generated kites. The table counts box matches at IoU 0.50 and includes misses. False unknowns count known-object matches and unmatched unknown predictions.

| Training | Seed | Matched as unknown | Labeled known | Missed | False unknowns | Best unknown box IoU on panorama |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |""")
for suite in ("synthetic", "exposure"):
    for seed in (413, 719, 1153):
        key = f"{suite}-dense-tiny-{seed}"
        row = receipt["model_runs"][key]["metrics"]["novelty"]["all"]
        false = row["unknown_on_known_objects"] + row["unmatched_unknown_predictions"]
        print(f"| {suite} | {seed} | {row['matched_as_unknown']} | {row['matched_as_known']} | "
              f"{row['missed']} | {false} | {panoramas[key]['best_unknown_box_iou']:.3f} |")
print(f"""
- {receipt['geometry']['cases']:,} generated geometry cases, finite-difference Dice gradients and both head paths checked.
- {len(verification['semantic_negative_controls'])} semantic negative controls rejected after rehashing. Evaluation predictions were replayed against the exact checkpoints on the build runner.
- Chromium {browser['browser']} loaded the review station, exported the published model's predictions, recomputed class metrics, and preserved an EXIF-oriented raw-coordinate edit across reload.
- The installed wheel completed {stress['completed']} images after a forced process kill. It preserved {stress['preserved']} intact outputs and reproduced missing and corrupted outputs byte for byte.
- The review list labels unknown proposals as abstentions and shows the top supported class and descriptor distance in the details.
- Default weights SHA-256 `{default['checkpoint_sha256']}`.

## Install and run

Use Python 3.13 in an isolated environment. Linux users can install the pinned CPU PyTorch wheel first.

```sh
uv venv --python 3.13
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0  # Linux only
uv pip install ./scene_census-0.1.0rc4-py3-none-any.whl
.venv/bin/scene-census demo --model model.safetensors --calibration calibration.json --output demo
.venv/bin/scene-census review --model model.safetensors --calibration calibration.json --initial demo/panorama.png --tile
```

`scene-census-campaign.tar.gz` contains every checkpoint, calibrator, split, optimizer receipt, evaluated prediction set, per-class results, and browser evidence. The source checkout contains the licensed COCO pilot with image-level attribution. The default downloadable weights were trained on procedural harbors. The 37-photo COCO pilot has separate `photo-model.safetensors` and `photo-calibration.json` assets. It contains 20 training, eight calibration and nine test photographs. Use those files with `scene-census review` to explore the photo pilot. All seeds, the optional exposure checkpoints and each panorama inference are in the campaign archive. The downloadable default remains the baseline. [Photo credits](https://github.com/Aneesh495/scene-census/blob/v0.1.0-preview.4/data/coco-pilot/ATTRIBUTION.md)

## Open gates

G01 covers bounded discrete transforms and gradients in preview scope. G02 and G03 still require a decisive photo benchmark, larger matched training runs, capture-site/country validation and real OOD imagery. G04 passes for the captured preview. G05 covers real browser and batch workflows and has a finite stress ceiling. G06 has bounded cross-device inference measurements. A full representative accelerator training run remains open. The flagship source and commit targets remain open. This release is a prerelease.
""")
