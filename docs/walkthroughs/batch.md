# Resume a folder

Run the `batch` command with an isolated output folder and `--limit 1`. The command finishes one pending input and leaves the rest pending. Open `batch.json` to inspect its frozen input hashes and outcomes. Rerun without the limit to finish. A changed or corrupt input is recorded while independent inputs continue. [Batch runner](../../src/scene_census/batch.py)

Each exported result retains the source file SHA, original geometry and exact model. Even if two input files have the same basename, output identity derives from the full relative path. Running with a different checkpoint or a changed tiling option requires a new output directory.
