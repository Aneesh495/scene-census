# Verify a published preview

Check out the Release tag and download the assets. Run `shasum -a 256 -c SHA256SUMS` in the download directory. Expand the campaign archive into a fresh directory. Use the corpus from the tagged source to verify the receipts.

```sh
.venv/bin/scene-census verify /path/to/campaign --source "$(git rev-parse HEAD)" \
  --corpus data/coco-pilot --manifest data/coco-pilot/manifest.json
```

The verifier regenerates the synthetic references, authenticates the photo inputs by content digest, and compares the numeric panoptic result to an independent evaluator. The exact build platform also reruns model predictions. [Evidence verifier](../../src/scene_census/evidence.py), [run-intersection evaluator](../../src/scene_census/oracle.py)

Read `verify.json` for the hosted negative controls and `browser/browser.json` for source and model digests observed in Chromium.
