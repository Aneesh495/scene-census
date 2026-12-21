# Architecture and decisions

![Scene Census pipeline](diagrams/pipeline.svg)

The model sees a bounded upright RGB image. A shared feature pyramid produces features at strides 4, 8 and 16. The detection heads return proposals, boxes, leaf logits and coefficients for learned mask prototypes. Separate stuff logits predict the background. One reviewed annotation can be edited repeatedly while the initial prediction stays available in SQLite. The export always refers to the stored raster before EXIF orientation.

| Diagram | Editable source |
| --- | --- |
| [Pipeline](diagrams/pipeline.svg) | [DOT](diagrams/pipeline.dot) |
| [Data splits](diagrams/splits.svg) | [DOT](diagrams/splits.dot) |
| [Feature pyramid](diagrams/pyramid.svg) | [DOT](diagrams/pyramid.dot) |
| [Dense assignment](diagrams/dense.svg) | [DOT](diagrams/dense.dot) |
| [Query assignment](diagrams/query.svg) | [DOT](diagrams/query.dot) |
| [Mask assembly](diagrams/masks.svg) | [DOT](diagrams/masks.dot) |
| [Open-set review](diagrams/abstention.svg) | [DOT](diagrams/abstention.dot) |
| [Pixel coordinates](diagrams/coordinates.svg) | [DOT](diagrams/coordinates.dot) |
| [Review revisions](diagrams/review.svg) | [DOT](diagrams/review.dot) |
| [Batch lifecycle](diagrams/batch.svg) | [DOT](diagrams/batch.dot) |
| [Evidence replay](diagrams/replay.svg) | [DOT](diagrams/replay.dot) |
| [Release](diagrams/release.svg) | [DOT](diagrams/release.dot) |

Regenerate rendered diagrams with `python3 tools/diagrams.py`. Graphviz is required for rendering only.

## Architectural decisions

### ADR 01 · Bound decode before loading the raster
Read one bounded buffer and inspect JPEG, PNG or WebP dimensions while Pillow is still lazy. Pillow handles the codec and ICC conversion. A malformed profile is a typed error because a silent color shift would change predictions. Alpha composites on white. [Decoder](../src/scene_census/io.py)

### ADR 02 · Carry two coordinate frames
Train and display upright pixels. Save masks and boxes in original pixels, with a half-open extent and flat row-major runs. The UI inverts the EXIF affine transform at pointer time. This allows an edited annotation to reopen against the untouched photo bytes. [Geometry](../src/scene_census/geometry.py), [canvas](../src/scene_census/static/app.js)

### ADR 03 · Use an exclusive panoptic raster
Earlier accepted proposals claim pixels first. A lower-priority instance needs enough unclaimed foreground to survive. Stuff fills the remainder with one region ID per class, even for a disconnected region. Segment boxes and area derive from the surviving mask. [Assembly](../src/scene_census/predict.py)

### ADR 04 · Share the feature pyramid between baselines
Both heads receive the same learned multiscale representation and use the same stuff and mask heads. A stride-four center preserves small-object candidate spacing. The query head attends to the lower-resolution maps to keep attention work bounded. Candidate routing differs between the two methods. [Network](../src/scene_census/network.py)

### ADR 05 · Match whole objects during training
Hungarian assignment enforces one prediction per target. Dense costs use point-to-target-center distance. Queries use box L1, leaf probability and objectness. Both share focal-style objectness, cross-entropy, smooth L1 and BCE/Dice objectives. The largest 24 labeled objects per image participate in either detector head. [Losses](../src/scene_census/loss.py)

### ADR 06 · Learn a mask basis
Each proposal predicts coefficients and an offset over eight learned prototype planes. This reuses dense mask features before applying box-local crops. The representation is affordable on a CPU. Crowded scenes can expose its coarse spatial support. [Mask logits](../src/scene_census/network.py)

### ADR 07 · Tile instances with shared background context
Tile the instance head and suppress duplicate candidates across tiles. Use the full-frame pass for background assignment to avoid hard tile seams. On extreme panoramas, this loses background detail where the letterbox has few valid rows. [Tiling](../src/scene_census/predict.py)

### ADR 08 · Calibrate only frozen held-out examples
The calibrator learns a descriptor centroid, distance limit and leaf confidence limit per class and condition. Sparse conditions pool the calibration set. Sparse unsupported classes can abstain completely. Match threshold fitting uses calibration groups only. [Calibration](../src/scene_census/calibrate.py)

### ADR 09 · Freeze the manifest before the optimizer
Hash the input image and label bytes. Refuse duplicate records, near duplicates across splits or group assignments that span two splits. Record missing photo provenance explicitly. Write frozen membership before the first optimizer update. [Manifest](../src/scene_census/dataset.py), [training](../src/scene_census/training.py)

### ADR 10 · Store predictions and edits independently
A content-based review ID includes model and calibration digests and analysis settings, so repeat uploads reuse work. Keep edits in a different column and require the current revision. A racing edit returns a conflict without replacing the committed annotation. [SQLite review store](../src/scene_census/review.py)

### ADR 11 · Commit batch results per item
Snapshot sorted relative paths and input hashes. An exclusive run lock prevents two workers from mutating the ledger. Write annotations before recording completed outcomes. An interruption can cause recomputation of one uncommitted item. [Batch engine](../src/scene_census/batch.py)

### ADR 12 · Recompute decisive evidence with independent code
The main evaluator uses pairwise pixel histograms. The reference evaluator intersects sorted run intervals. Compare class counts and unions, regenerate procedural truth, bind photo input hashes and replay model outputs with exact weights on the build platform. Rehashing altered content must still fail. [Verifier](../src/scene_census/evidence.py), [oracle](../src/scene_census/oracle.py)
