import sys

from scene_census.training import TrainingConfig, train

detector, profile, seed, steps, dest, source = sys.argv[1:]
report = train(TrainingConfig(detector=detector, profile=profile, seed=int(seed), steps=int(steps)),
               dest, source)
print(report["elapsed_s"], report["history"][0], report["history"][-1], flush=True)
