# Operations

## Review and export

```sh
.venv/bin/scene-census review --model runs/demo/model.safetensors \
  --calibration runs/demo/calibration.json --database review-data/workspace.sqlite
```

Choose a photo or folder. The server listens on loopback. Reopen the database to recover saved reviews and original predictions. Edits use the revision reported in the inspector. If a tab goes stale, select the image again to load its current revision. A full database refuses new records. Keep the SQLite database when moving a workspace.

Browser folder processing can pause between files and resume while the page remains open. Opening the folder again reuses matching saved predictions. Use the CLI for durable directory snapshots and job status across process restarts.

## Folder run, interruption and restart

```sh
.venv/bin/scene-census batch ./photos --output ./runs/photos \
  --model runs/demo/model.safetensors --calibration runs/demo/calibration.json --tile
```

Press Control-C to stop after the current item. Rerun the same command to finish pending entries. The output must be outside the input tree. Each result is written atomically before the ledger records it as complete. Resume checks the size and SHA-256 of each completed output. A missing or damaged output is rebuilt from its frozen input. Older batch ledgers gain checksums after their prediction geometry and provenance are verified. A file altered after the snapshot is recorded as a typed failure. A folder can contain up to 2,000 supported images. Choose a new output directory to process modified files or changed model settings.

## GPU campaign profile

Prepare an image-level licensed corpus with independently held-out capture groups. On an explicitly authorized CUDA or MPS machine, run the versioned profile with:

```sh
SCENE_DEVICE=cuda ./tools/train_gpu.sh /path/to/corpus /path/to/manifest.json runs/gpu
```

It uses three seeds per architecture, the same 160-pixel input and 12,000 updates per detector. The CLI checks device availability and writes split membership before fitting. Use an output directory with enough storage inside the project budget. This profile has not been executed on an accelerator. The make acceptance target is the independently replayable CPU preview.

## Diagnose

- `decode` means the image bytes failed single-frame decoding. `color_profile` indicates that the supplied profile could not convert to sRGB.
- `changed_input` requires a new batch snapshot. `batch_busy` means another process still holds the job lock.
- `calibration` means rules cannot be interpreted for those weights. Supply a matching file or run with the uncalibrated confidence rule.
- `conflict` means another edit committed first. Reload the active record.
- `run_limit` or `pixel_limit` means the original scene is outside the bounded operator path. Use a smaller derivative image and retain the original separately if original-pixel correspondence is required.
