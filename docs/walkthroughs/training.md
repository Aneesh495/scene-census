# Train a narrow model from scratch

Use `make demo` for a fresh CPU model and the crowded panorama example. The command freezes generator membership, instantiates a new model and writes a safe tensor checkpoint after 420 optimizer updates. Review `runs/demo/train.json` for the seed, first and last losses, optimizer step count and initial versus final digest. [Training loop](../../src/scene_census/training.py)

Run `make acceptance` for matched 620-step procedural detector comparisons. The licensed photo pilot uses 400 updates per seed in its own campaign. Each baseline gets the same data membership and fitted dimensions within its suite. Dense pairs targets to centers. Query extracts slots by attending to pyramid features. [Network](../../src/scene_census/network.py), [assignment](../../src/scene_census/loss.py)
