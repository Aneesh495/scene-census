"""Repeatable CPU and explicitly requested accelerator training."""

from dataclasses import asdict, dataclass
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import save

from .dataset import frozen_manifest, harbor, split_plan, training_tensors
from .io import CensusError, atomic_write, canonical, digest, file_hash, write_json
from .loss import losses
from .network import CensusNet
from .taxonomy import SCHEMA


@dataclass(frozen=True)
class TrainingConfig:
    detector: str = "dense"
    profile: str = "tiny"
    seed: int = 413
    steps: int = 420
    examples: int = 256
    batch: int = 8
    device: str = "cpu"
    threads: int = 2
    exposure: bool = False

    def check(self):
        if (self.detector not in {"dense", "query"} or self.profile not in {"tiny", "small"}
                or not 1 <= self.steps <= 30_000 or not 32 <= self.examples <= 2048
                or not 1 <= self.batch <= 32 or not 1 <= self.threads <= 8
                or not 0 <= self.seed < 2**32 or self.device not in {"cpu", "mps", "cuda"}):
            raise CensusError("training_config", "Training configuration exceeds supported bounds")
        if self.device != "cpu":
            available = torch.cuda.is_available() if self.device == "cuda" else torch.backends.mps.is_available()
            if not available:
                raise CensusError("device", f"{self.device} is unavailable")


def train(config, destination, source, corpus=None, manifest=None):
    config.check()
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    sampler = np.random.default_rng(config.seed)
    network = CensusNet(config.detector, config.profile).to(config.device)
    initial = digest(save({k: v.detach().cpu() for k, v in network.state_dict().items()}))
    if manifest:
        if config.exposure:
            raise CensusError("training_config", "Procedural exposure requires the harbor training corpus")
        corpus_hash, samples = frozen_manifest(corpus, manifest)
        train_examples = [sample for sample in samples if sample.split == "train"]
        plan = {"version": 1, "manifest_records_sha256": corpus_hash,
                **{split: [item.id for item in samples if item.split == split]
                   for split in ("train", "calibration", "test")}}
    else:
        plan = split_plan(config.examples, config.exposure)
        train_examples = [harbor(index, "train", exposure=config.exposure) for index in plan["train"]]
    destination = Path(destination)
    if (destination / "model.safetensors").exists():
        raise CensusError("output_exists", "Choose a new training output directory")
    # Pin membership before constructing or consuming any optimizer batch.
    write_json(destination / "split.json", plan)
    train_examples = [training_tensors(sample, network.size) for sample in train_examples]
    optimizer = torch.optim.AdamW(network.parameters(), lr=.002, weight_decay=.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.steps, eta_min=.0003)
    history = []
    start = time.monotonic()
    for step in range(1, config.steps + 1):
        indices = sampler.integers(0, len(train_examples), size=config.batch)
        images, scene, objects = zip(*(train_examples[i] for i in indices))
        images = torch.from_numpy(np.stack(images)).to(config.device)
        labels = torch.from_numpy(np.stack(scene)).to(config.device)
        optimizer.zero_grad(set_to_none=True)
        report = losses(network(images), labels, objects)
        report["total"].backward()
        norm = torch.nn.utils.clip_grad_norm_(network.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 20 == 0 or step == config.steps:
            history.append({"step": step, **{key: round(float(v.detach().cpu()), 7) for key, v in report.items()},
                            "gradient_norm": round(float(norm.detach().cpu()), 7)})
    model_path = destination / "model.safetensors"
    metadata = {"version": SCHEMA, "detector": config.detector, "profile": config.profile,
                "source": source, "seed": config.seed, "steps": config.steps,
                "split_sha256": digest(canonical(plan)), "initial_sha256": initial}
    atomic_write(model_path, save({k: v.detach().cpu() for k, v in network.state_dict().items()},
                                  metadata={"scene_census": canonical(metadata).decode()}))
    receipt = {**metadata, "config": asdict(config), "elapsed_s": round(time.monotonic() - start, 3),
               "torch": str(torch.__version__), "history": history, "weights_sha256": file_hash(model_path),
               "parameters": sum(p.numel() for p in network.parameters()), "initialization": "random"}
    write_json(destination / "train.json", receipt)
    return receipt
