"""Acceptance workloads with independent geometry and gradient checks."""

from collections import Counter
from pathlib import Path
import tempfile
from threading import Event

import numpy as np
from PIL import Image
import torch

from .batch import run_batch
from .dataset import harbor, training_tensors
from .geometry import document, raw_mask, segment, unpack, upright_point_to_raw, validate
from .io import CensusError, atomic_write, decode, png_bytes
from .loss import dice_loss, losses
from .metrics import pq_stats
from .network import CensusNet
from .oracle import reference_pq


def geometry_trials(count=10_000):
    generator = np.random.default_rng(412723)
    orientation_counts = Counter()
    for index in range(count):
        width, height = generator.integers(3, 38, size=2).tolist()
        plane = generator.integers(0, 6, size=(height, width), dtype=np.uint8)
        entries = [segment(plane == label, label, label) for label in range(1, 6) if (plane == label).any()]
        if not np.array_equal(validate(document(width, height, entries)), plane):
            raise ValueError("Segment ownership changed during round trip")
        shift = generator.integers(0, 7, size=2)
        moved = np.zeros((height + 6, width + 6), dtype=np.uint8)
        moved[shift[1]:shift[1] + height, shift[0]:shift[0] + width] = plane
        for value in entries:
            original = unpack(value["runs"], width, height)
            shifted = segment(moved == value["id"], value["category"], value["id"])
            if shifted["box"] != [int(edge + shift[axis % 2]) for axis, edge in enumerate(value["box"])]:
                raise ValueError("Translation disagrees with shifted half-open box")
            if shifted["area"] != np.count_nonzero(original):
                raise ValueError("Translation changed area")
        orientation = (index % 8) + 1
        oriented = raw_mask(plane, orientation)
        expected = np.zeros_like(oriented)
        for x, y in [(0, 0), (width - 1, height - 1), (width // 2, height // 2)]:
            raw_x, raw_y = upright_point_to_raw(x + .5, y + .5, oriented.shape[1],
                                              oriented.shape[0], orientation)
            expected[int(raw_y), int(raw_x)] = plane[y, x]
            if oriented[int(raw_y), int(raw_x)] != expected[int(raw_y), int(raw_x)]:
                raise ValueError("EXIF inverse disagrees with continuous pixel centers")
        orientation_counts[orientation] += 1
    return {"cases": count, "orientations": dict(orientation_counts), "seed": 412723}


def gradient_trials():
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(770)
    targets = torch.rand((2, 5, 5), dtype=torch.double, generator=generator).round()
    logits = torch.randn((2, 5, 5), dtype=torch.double, generator=generator, requires_grad=True)
    if not torch.autograd.gradcheck(dice_loss, (logits, targets), eps=1e-6, atol=1e-4):
        raise ValueError("Dice numerical gradient failed")
    images, labels, objects = zip(*(training_tensors(harbor(i, "train"), 128) for i in range(2)))
    x = torch.from_numpy(np.stack(images))
    y = torch.from_numpy(np.stack(labels))
    passes = {}
    for name in ("dense", "query"):
        torch.manual_seed(770)
        network = CensusNet(name)
        loss = losses(network(x), y, objects)
        loss["total"].backward()
        groups = {}
        for parameter_name, parameter in network.named_parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise ValueError(f"Missing or invalid gradient for {name}/{parameter_name}")
            group = parameter_name.split(".")[0]
            groups[group] = groups.get(group, 0.) + float(parameter.grad.detach().abs().sum())
        if min(groups.values()) <= 0:
            raise ValueError("At least one loss path failed to reach learned weights")
        passes[name] = sorted(groups)
    return {"dice_finite_difference": True, "gradient_groups": passes}


def golden_cases():
    size = 12
    blank = np.zeros((size, size), dtype=bool)
    fg = blank.copy()
    fg[2:7, 3:9] = True
    fill = ~fg
    wrong = blank.copy()
    wrong[2:4, 3:6] = True
    ground = document(size, size, [segment(fg, 1, 1), segment(fill, 5, 2)])
    cases = {
        "exact": (ground, (1, 0, 0)),
        "missing": (document(size, size, [segment(fill, 5, 2)]), (0, 0, 1)),
        "wrong-class": (document(size, size, [segment(fg, 2, 1), segment(fill, 5, 2)]), (0, 0, 1)),
        "wrong-size": (document(size, size, [segment(wrong, 1, 1), segment(fill, 5, 2)]), (0, 1, 1)),
    }
    for name, (prediction, expected) in cases.items():
        current = pq_stats(ground, prediction)
        if current != reference_pq(ground, prediction) or tuple(current[1][1:4]) != expected:
            raise ValueError(f"Panoptic golden case failed: {name}")
    bad = [lambda: unpack([[0, 3], [3, 1]], size, size),
           lambda: unpack([[0, 2**32]], size, size),
           lambda: validate(document(size, size, [segment(fg, 1, 1), segment(fill, 5, 1)])),
           lambda: validate(document(size, size, [segment(fg, 1, 1), segment(fg, 2, 2)]))]
    for attempt in bad:
        try:
            attempt()
        except CensusError:
            continue
        raise ValueError("Invalid annotation unexpectedly accepted")
    return {"matched": list(cases), "invalid_masks_rejected": len(bad)}


def batch_trial(predictor):
    with tempfile.TemporaryDirectory(prefix="batch-proof-") as stage:
        root = Path(stage) / "images"
        root.mkdir()
        for index in range(26):
            name = root / f"{index:02}.png"
            atomic_write(name, png_bytes(harbor(index, "test").image))
        atomic_write(root / "invalid.png", b"unsupported image")
        cancelled = Event()
        cancelled.set()
        output = Path(stage) / "result"
        one = run_batch(root, output, predictor, stop=cancelled)
        assert one["state"] == "paused" and all(item["status"] == "pending" for item in one["items"].values())
        two = run_batch(root, output, predictor, limit=5)
        finished = {name: value for name, value in two["items"].items() if value["status"] == "complete"}
        atomic_write(root / "09.png", png_bytes(harbor(74, "test").image))
        three = run_batch(root, output, predictor)
        statuses = Counter(item["status"] for item in three["items"].values())
        assert three["state"] == "complete" and statuses == {"complete": 25, "error": 2}
        assert all(three["items"][name] == value for name, value in finished.items())
        assert three["items"]["09.png"]["code"] == "changed_input"
        assert three["items"]["invalid.png"]["code"] == "decode"
        assert run_batch(root, output, predictor) == three
        return {"snapshotted": 27, "complete": 25, "errors": ["changed_input", "decode"],
                "restarts": 3, "preserved_results": len(finished)}
