# Acceptance and measurement

Run `make acceptance verify browser` in a fresh checkout. The campaign directory contains `receipt.json`, `verify.json` from the release workflow, browser observations, a panorama and one directory per model. Each model directory contains a frozen split, optimizer trace, weights, calibration rule and compressed prediction records. Release notes report values from the exact hosted run.

| Gate | Preview evidence | Remaining scope |
| --- | --- | --- |
| G01 | 10,000 deterministic annotation transforms, all eight EXIF orientations, overflow and overlap controls, finite-difference Dice check and backward coverage of both training heads | More stress on adversarial or very large real annotations |
| G02 | Three matched random-init seeds each for dense and query on the procedural corpus and the licensed photo pilot, plus a larger dense profile | A representative photo campaign with decisive confidence intervals and richer categories |
| G03 | Frozen procedural sites, photo uploader grouping, exact and perceptual duplicate screening, confidence and distance cutoffs, condition-specific curves | Capture sequences, country and camera/site metadata for the real photo corpus. Real low-light, aerial and underwater data |
| G04 | Independent pixel-run PQ oracle, four golden cases, exact replay and five rehashed semantic mutations | Scope is the preview vocabulary and captured artifacts |
| G05 | Real browser upload, inference, edits, resize/zoom layout, EXIF export, reference metrics and restart. Batch cancellation, resume, post-snapshot replacement and corrupt input. A 600-image wheel stress run forces a process kill and repairs missing and corrupted exports | Long-duration interactive stress |
| G06 | Two CPU model sizes on the hosted runner plus isolated Apple M2 CPU and MPS inference in preview.3 | Full accelerator training and representative hardware and photo coverage |

## Metrics

Box AP uses 101 recall points and ten IoU thresholds from 0.50 to 0.95. Size bins use original-frame box area fractions below 1.2%, 1.2% to below 4%, and 4% or greater. Predictions and truth are each filtered by their own area. Reported numbers use this internal protocol. Panoptic matching uses same-category mask IoU greater than 0.50. Void ground-truth pixels do not contribute to union. Pixel IoU pools visible regions by class. Count MAE is averaged per image and class, including images without that class. An absent denominator is reported as null.

Preview PQ intervals resample groups 300 times with a fixed seed. Procedural groups are held-out generator sites. Pilot photo groups are uploaders. The intervals describe variation in the captured pool. CPU timing excludes decode and includes postprocessing, with two PyTorch threads and one image at a time. RSS is the process high-water mark through each run and includes prior runtime allocations. Timing comparisons between the small and tiny models are descriptive.

The abstention curve matches emitted thing proposals at box IoU 0.50. The novelty summary also counts every reference unknown, including misses and unknown objects that were assigned a supported label. Coverage and conditional accuracy operate on matched proposals. Unsupported proposals with no match and objects missed by the detector need separate inspection. The generated unknown is a kite-like object. The photo pilot maps unsupported objects to void, so its rows provide no real-photo unknown recall. The renderer applies controlled low-light, aerial-style, illustrated, underwater-style and extreme-wide shifts. Domain names in those ranges identify transformations of synthetic data.

## Evidence integrity

Run `scene-census verify PATH --source SHA --corpus data/coco-pilot --manifest data/coco-pilot/manifest.json`. Default verification checks bytes, provenance, schemas, independent mask metrics and recomputed summaries. On the recorded platform it also reruns every prediction. `--negatives` tests replay defenses with changed ground truth, wrong class, wrong frame size, overlapping masks and omitted masks. The negative cases rebuild the evidence stream digest and rebuild metrics when valid.

The original proposal list, class probabilities and descriptor distances are diagnostics. Captured boxes, panoptic masks and counts against the frozen reference are the measured outputs. A trained artifact can fail the narrow benchmark and still be a valid preview artifact.

## Failed candidate retained

The preview.1 tag ran the hosted CPU campaign and browser proof. Its isolated install exposed an undeclared dependency: the SafeTensors PyTorch adapter imports `packaging`. The run stopped before publication. Preview.2 declares the dependency and imports the runtime in the clean wheel environment before training. Its release-stage wheel is the same file used by the preflight. [Failed candidate run](https://github.com/Aneesh495/scene-census/actions/runs/50900136610)

The preview.2 release passed its hosted replay. A Mac replay exposed platform-specific PNG encoding bytes even though the reconstructed RGB rasters and annotations matched. Preview.3 archives the exact evaluated rasters. Verification checks both the archived encoded file digests and independently reconstructed pixels. The same stored inputs can therefore be verified on either platform. [Preview.2 run](https://github.com/Aneesh495/scene-census/actions/runs/50902159205)

## Synthetic exposure experiment

Preview.4 trains three extra dense models with objectness, box and mask supervision on circles, ribboned trapezoids and crosses. Their supported-class head receives a uniform target for these added objects. The six dense models share optimizer seeds, their original 256 scenes and 620-step training budget, calibration inputs, and unmodified held-out test pixels. The procedural kite is absent from optimizer inputs in both arms. The calibrator sees separate generated kites, so this experiment does not measure novelty to the complete system.

Check the public release notes for known and unknown mistakes and the independent panorama replay. The campaign archive includes the optional treatment checkpoints and the frozen comparison. An operator can select one with `scene-census review --model ... --calibration ...`. The default is the baseline while real-photo evidence for the treatment is open.
