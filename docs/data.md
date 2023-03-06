# Data and annotation contract

## Images

The decoder accepts one JPEG, PNG or WebP frame. The byte ceiling is 18,000,000, the decoded area ceiling is 8,000,000 pixels and each source axis is at most 8,192 pixels. EXIF orientation is normalized before inference. ICC transforms target sRGB and alpha composites onto white. The prediction includes original and upright dimensions, image SHA-256 and the declared EXIF orientation.

## Annotation version 1

- `size` stores width and height. `coordinates` names `raw` for exports and `upright` for licensed training truth.
- Each segment has an integer `id` from 1 to 65,535, a category, a half-open `box`, visible `area`, `score`, and `runs`.
- Runs are increasing pairs of flat row-major start offset and length. Neighboring runs coalesce. An omitted pixel is void. All segment masks are mutually exclusive.
- Category IDs 1, 2 and 3 are boat, buoy and bird. IDs 4 through 7 are sky, water, shore and vegetation. ID 8 is unknown. Stuff has at most one ID per category. Prediction instance IDs are scoped to one result.
- Imported references in the workbench must identify the exact source SHA and raw frame. Training annotations name the upright frame. Maximum scene budget is 256 segments and 250,000 runs.

## Procedural and pilot data

The harbor generator uses separated training, calibration and test site parameter seeds. Source images are generated locally from explicit random seeds. The synthetic stress treatments preserve labels where applicable and target controlled failure diagnosis.

The COCO pilot uses real photos with image-level credits. The frozen manifest records creator, title, source and license URL, exact original JPEG and derived mask digests, and uploader grouping. See [manifest](../data/coco-pilot/manifest.json) and [attribution](../data/coco-pilot/ATTRIBUTION.md). COCO annotations are CC BY 4.0 and were transformed by projecting selected categories into this vocabulary and making the other pixels void. Photo rights are distinct from label rights. [COCO terms](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/termsofuse.htm)

Train, calibration and test are frozen before fitting. Case-folded uploader identities may appear in only one split. Near-duplicate screening uses a 64-bit difference hash with Hamming distance at most four. There is no country or independent physical site/sequence grouping in the photo pilot because that provenance is absent. Uploader groups are the only photo cluster proxy.

## Licensed local corpus

Supply a manifest and corpus root together. Every record must include ID, relative image and annotation paths, byte digests, split, domain, grouped uploader, country/site/sequence or the explicit `unrecorded` value, creator, source URL, license and rights basis. The loader checks version, bounds, duplicate and group constraints and frame alignment. It does not infer rights from file content. A missing or mismatched hash, duplicate record, unsupported license or crossing group refuses the corpus before training output is written.
