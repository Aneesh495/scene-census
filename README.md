# Scene Census

Scene Census trains a panoptic model from random weights and runs it in a local photo review station. It counts detected objects, assigns visible pixels to instances or background regions, and marks proposals with weak class support as unknown. Corrections export against the exact original pixel raster.

## Run the CPU demo

Python 3.13 and [uv](https://docs.astral.sh/uv/) are required. The source checkout works on macOS arm64 and Linux x86-64. Bootstrap installs dependencies. Inference after installation works offline.

```sh
make bootstrap
make demo
.venv/bin/scene-census review \
  --model runs/demo/model.safetensors \
  --calibration runs/demo/calibration.json \
  --initial runs/demo/panorama.png --tile
```

Open [the local review station](http://127.0.0.1:8765). Use **Open image** for JPEG, PNG or WebP. Choose a segment, drag the view with Shift, and change its label, box, or visible pixels. Use **Attach reference** with `runs/demo/truth.json` to compare the original prediction and edited annotation. The interface displays the active model digest. Exported annotations retain source image, weights and calibrator digests.

Published wheels and checkpoints are on [GitHub Releases](https://github.com/Aneesh495/scene-census/releases). A clean installation can use the downloaded model with `scene-census demo --model model.safetensors --calibration calibration.json --output demo`.

## What the preview knows

| Kind | Labels |
| --- | --- |
| Counted instances | Boat, buoy and bird |
| Background regions | Sky, water, shore and vegetation |
| Abstained proposal | Unknown |
| Explicitly unsupported examples | People, road vehicles and buildings |

The default downloadable model learns on procedural harbors. The licensed COCO pilot fits separate boat and bird models on 37 real photographs. Its weights are available as `photo-model.safetensors` with matching `photo-calibration.json`. A single-frame 18 MB, 8 megapixel limit applies. There is no identity or sensitive attribute inference. Unknown indicates insufficient class support for a proposal. Objects with no proposal remain undetected. The synthetic exposure experiment reports missed unfamiliar objects and false unknown flags separately. Tiny, crowded, heavily occluded, low-light, unfamiliar and wide-aspect imagery can fail. The generated aerial and underwater treatments are controlled stress cases.

## Reproduce the evidence

```sh
make test
make acceptance
make verify
uv pip install --python .venv/bin/python playwright==1.58.0
.venv/bin/playwright install chromium
make browser
```

The CPU campaign trains three independent seeds for each detector at the same image size, update count, sample budget, proposal limit and evaluation conditions. It also measures a larger dense model. Reports include per-class and area-stratified box AP, panoptic quality, pixel IoU, count error, abstention and clustered confidence intervals. Inference receipts list the actual platform, weights, and calibration. The release campaign includes captured model outputs and browser evidence. [Methods and open gates](docs/acceptance.md)

- [Architecture and decisions](docs/architecture.md)
- [Data contracts and photo attribution](docs/data.md)
- [Batch, recovery, and GPU campaign](docs/operators.md)
- [Walkthroughs](docs/walkthroughs)

The CPU preview has finite evaluation coverage. A larger representative photo campaign and cross-device measurements remain open.

For evaluation of tied confidence scores, the Python metrics API supports
`report(rows, include_tie_sensitivity=True)`. It preserves the canonical
box AP and replays it with score-tied candidates ordered by reverse identity.
The additional diagnostics show the two observed AP values, their absolute
difference, and the count of tied candidates. A two-order probe is not an
extremal interval, and a zero observed span does not exclude sensitivity to
other tie permutations. It does not alter the model, raster annotations, or
canonical report by default.

Panoptic evaluation reports `site_exclusion` alongside pooled quality and the
site-resampled interval. A leave-one-site-out score may rise simply because a
rare class loses all evaluation support. The report lists lost class IDs and
compares the original and remaining PQ over only their shared supported classes.
The latter difference is a sensitivity diagnostic, not a causal or population
estimate; no model fitting or acceptance threshold is changed.
