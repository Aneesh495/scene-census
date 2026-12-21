"""Capture model-bound preview evidence and reject rehashed semantic changes."""

from collections import defaultdict
from copy import deepcopy
import gzip
from pathlib import Path
import platform
import re
import resource
import sys
import time

import numpy as np

from .calibrate import fit
from .cli import demo_run
from .dataset import DOMAINS, frozen_manifest, harbor, split_plan
from .geometry import validate
from .io import CensusError, atomic_write, canonical, decode, digest, file_hash, load_json, png_bytes, write_json
from .metrics import pq_stats, report
from .oracle import reference_pq
from .predict import Predictor, box_iou
from .proofs import batch_trial, geometry_trials, golden_cases, gradient_trials
from .taxonomy import BY_ID, THINGS, UNKNOWN
from .training import TrainingConfig, train

SEEDS = (413, 719, 1153)
STEPS = 620
PHOTO_STEPS = 400
SOURCE = re.compile(r"[0-9a-f]{40}")
MAX_EVIDENCE = 120_000_000


def write_rows(path, rows):
    atomic_write(path, gzip.compress(canonical(rows), mtime=0))


def read_rows(path):
    import json
    with gzip.open(path, "rb") as handle:
        raw = handle.read(MAX_EVIDENCE + 1)
    if len(raw) > MAX_EVIDENCE:
        raise CensusError("evidence_size", "Expanded evidence exceeds the allowed budget")
    return json.loads(raw)


def photo_split(corpus, manifest):
    if manifest is None:
        return None, None
    return frozen_manifest(corpus, manifest)


def synthetic_test():
    return [harbor(index, "test", domain) for domain in DOMAINS for index in range(12)]


def sample_payload(sample):
    return png_bytes(sample.image)


def device_peak():
    amount = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return amount if sys.platform == "darwin" else amount * 1024


def sweep(rows):
    matched = []
    for row in rows:
        ground = [item for item in row["truth"]["segments"] if item["category"] in (*THINGS, UNKNOWN)]
        output = sorted((item for item in row["prediction"]["segments"]
                         if item["category"] in (*THINGS, UNKNOWN)), key=lambda item: -item["score"])
        claimed = set()
        for item in output:
            candidates = [(box_iou(item["box"], target["box"]), index) for index, target in enumerate(ground)
                          if index not in claimed]
            quality, index = max(candidates, default=(0., -1))
            if quality >= .5:
                claimed.add(index)
                matched.append((item["category"], item["score"], ground[index]["category"]))
    unknown = sum(target == UNKNOWN for _, _, target in matched)
    results = []
    for threshold in (0., .35, .55, .75, .90):
        kept = [(label, target) for label, score, target in matched if label != UNKNOWN and score >= threshold]
        correct = sum(label == target for label, target in kept)
        rejected_unknown = sum(label == UNKNOWN or score < threshold for label, score, target in matched
                               if target == UNKNOWN)
        results.append({"threshold": threshold, "matched": len(matched), "accepted": len(kept),
                        "coverage": len(kept) / len(matched) if matched else None,
                        "conditional_accuracy": correct / len(kept) if kept else None,
                        "matched_unknown": unknown, "detected_unknown_abstention": (
                            rejected_unknown / unknown if unknown else None)})
    return results


def results(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["domain"]].append(row)
    return {"all": report(rows), "domains": {domain: report(items) for domain, items in grouped.items()},
            "abstention": {domain: sweep(items) for domain, items in grouped.items()}}


def evaluate(predictor, samples):
    rows, latencies = [], []
    for sample in samples:
        payload = sample_payload(sample)
        image, metadata = decode(payload)
        start = time.perf_counter()
        prediction = predictor.predict(image, metadata, tile=False, domain=sample.domain)
        latencies.append(time.perf_counter() - start)
        rows.append({"id": sample.id, "site": sample.site, "domain": sample.domain, "image_sha256": digest(payload),
                     "truth": sample.annotation, "prediction": prediction})
    return rows, {"n": len(latencies), "median_ms": float(np.median(latencies)) * 1000,
                  "p95_ms": float(np.quantile(latencies, .95)) * 1000,
                  "images_per_second": len(latencies) / sum(latencies),
                  "process_peak_through_this_run_bytes": device_peak()}


def acceptance(output, source, corpus=None, manifest=None):
    if not SOURCE.fullmatch(source):
        raise CensusError("source", "Acceptance requires a full Git revision")
    output = Path(output)
    if (output / "receipt.json").exists():
        raise CensusError("output_exists", "Choose a clean acceptance directory")
    photo_hash, photos = photo_split(corpus, manifest)
    test_samples = synthetic_test()
    suites = [("synthetic", kind, "tiny", seed) for kind in ("dense", "query") for seed in SEEDS]
    suites.append(("synthetic", "dense", "small", SEEDS[0]))
    if photos is not None:
        suites.extend(("coco-pilot", kind, "tiny", seed) for kind in ("dense", "query") for seed in SEEDS)
    receipt = {"version": 1, "source": source,
               "environment": {"platform": platform.platform(), "machine": platform.machine(),
                               "python": platform.python_version()},
               "geometry": geometry_trials(), "gradients": gradient_trials(), "golden": golden_cases(),
               "model_runs": {}, "photo_manifest_records_sha256": photo_hash}
    for suite, detector, profile, seed in suites:
        photo_run = suite == "coco-pilot"
        name = f"{suite}-{detector}-{profile}-{seed}"
        path = output / "models" / name
        config = TrainingConfig(detector, profile, seed, PHOTO_STEPS if photo_run else STEPS)
        train(config, path, source, corpus if photo_run else None, manifest if photo_run else None)
        candidates = [sample for sample in photos if sample.split == "calibration"] if photo_run else None
        fit(Predictor(path / "model.safetensors"), path / "calibration.json", candidates)
        model = Predictor(path / "model.safetensors", path / "calibration.json")
        samples = [sample for sample in photos if sample.split == "test"] if photo_run else test_samples
        rows, performance = evaluate(model, samples)
        score = results(rows)
        rows_path = path / "evaluation.json.gz"
        write_rows(rows_path, rows)
        model_run = {"suite": suite, "evaluation_sha256": file_hash(rows_path), "performance": performance,
                     "checkpoint_sha256": model.model_sha, "calibration_sha256": model.calibration_sha,
                     "training_sha256": file_hash(path / "train.json"), "metrics": score}
        receipt["model_runs"][name] = model_run
        write_json(output / "progress.json", {"source": source, "completed": list(receipt["model_runs"]),
                                             "expected": len(suites)})
        print(f"{name} | PQ {score['all']['pq']:.4f} | {performance['median_ms']:.1f} ms", file=sys.stderr, flush=True)
    demo_model = output / "models" / "synthetic-dense-tiny-413"
    receipt["demonstration"] = demo_run(output / "panorama", source, demo_model / "model.safetensors",
                                         demo_model / "calibration.json")
    receipt["demonstration"]["output"] = "panorama"
    receipt["batch"] = batch_trial(Predictor(demo_model / "model.safetensors", demo_model / "calibration.json"))
    write_json(output / "receipt.json", receipt)
    return {"models": len(suites), "geometry_cases": receipt["geometry"]["cases"], "source": source}


def check_rows(rows, samples, predictor, recorded_metrics, replay):
    expected = [sample.id for sample in samples]
    if [row["id"] for row in rows] != expected:
        raise CensusError("membership", "Evaluation membership or ordering changed")
    for row, sample in zip(rows, samples):
        prediction = row["prediction"]
        payload = sample_payload(sample)
        if (row["site"] != sample.site or row["domain"] != sample.domain
                or row["image_sha256"] != digest(payload) or row["truth"] != sample.annotation):
            raise CensusError("ground_truth", "Ground truth, split or input provenance changed")
        image, metadata = decode(payload)
        if (prediction["size"] != list(sample.image.size) or prediction.get("image") != metadata
                or prediction["model"]["sha256"] != predictor.model_sha
                or prediction["model"]["source"] != predictor.meta["source"]
                or prediction["model"]["calibration_sha256"] != predictor.calibration_sha
                or prediction["mode"]["domain"] != sample.domain):
            raise CensusError("binding", "Prediction does not match source, image or model")
        production = pq_stats(row["truth"], prediction)
        for category, values in reference_pq(row["truth"], prediction).items():
            if not np.allclose(values, production[category], rtol=0, atol=1e-9):
                raise CensusError("oracle", "Independent panoptic statistics differ")
        if replay and prediction != predictor.predict(image, metadata, domain=sample.domain):
            raise CensusError("replay", "Stored prediction differs from exact model replay")
    if canonical(results(rows)) != canonical(recorded_metrics):
        raise CensusError("metrics", "Recomputed metrics disagree with the receipt")


def semantic_negative_controls(rows, samples, predictor, recorded_metrics):
    class_change = deepcopy(rows)
    truth_change = deepcopy(rows)
    omission = deepcopy(rows)
    overlap = deepcopy(rows)
    wrong_size = deepcopy(rows)
    # Rebuild the evidence stream hash for every semantic mutation. Metrics are
    # rebuilt whenever the modified documents are still geometrically valid.
    class_change[0]["prediction"]["segments"][0]["category"] = UNKNOWN
    class_change[0]["prediction"]["segments"][0]["score"] = .123456
    truth_change[0]["truth"]["segments"].pop()
    omission[0]["prediction"]["segments"].pop()
    duplicate = dict(overlap[0]["prediction"]["segments"][0], id=65000)
    overlap[0]["prediction"]["segments"].append(duplicate)
    wrong_size[0]["prediction"]["size"][0] += 1
    rejected = {}
    for label, edited in (("wrong-class", class_change), ("wrong-ground-truth", truth_change),
                          ("missing-mask", omission), ("overlapping-mask", overlap),
                          ("wrong-size-grid", wrong_size)):
        rehashed = digest(gzip.compress(canonical(edited), mtime=0))
        try:
            try:
                rebuilt_metrics = results(edited)
            except (ValueError, KeyError):
                rebuilt_metrics = recorded_metrics
            check_rows(edited, samples, predictor, rebuilt_metrics, replay=True)
        except (ValueError, KeyError) as error:
            rejected[label] = {"rebuilt_hash": rehashed, "reason": getattr(error, "code", str(error))}
        else:
            raise CensusError("negative", f"Verifier accepted semantic mutation {label}")
    return rejected


def verify(directory, source, corpus=None, manifest=None, negatives=False):
    directory = Path(directory)
    receipt = load_json(directory / "receipt.json")
    if receipt["version"] != 1 or receipt["source"] != source or not SOURCE.fullmatch(source):
        raise CensusError("source", "Receipt does not bind the requested source")
    photo_hash, photos = photo_split(corpus, manifest)
    if receipt["photo_manifest_records_sha256"] != photo_hash:
        raise CensusError("manifest", "Supply the exact frozen corpus used for the photo campaign")
    synthetic = synthetic_test()
    expected = {f"synthetic-{kind}-tiny-{seed}" for kind in ("dense", "query") for seed in SEEDS}
    expected.add("synthetic-dense-small-413")
    if photos:
        expected.update(f"coco-pilot-{kind}-tiny-{seed}" for kind in ("dense", "query") for seed in SEEDS)
    if set(receipt["model_runs"]) != expected or receipt["geometry"] != {
            **geometry_trials(), "orientations": {str(i): 1250 for i in range(1, 9)}}:
        raise CensusError("coverage", "Run set or geometry counters differ")
    if receipt["gradients"] != gradient_trials() or receipt["golden"] != golden_cases():
        raise CensusError("proofs", "Gradient or oracle golden counters differ")
    same_platform = (receipt["environment"]["platform"], receipt["environment"]["machine"]) == (
        platform.platform(), platform.machine())
    replay = same_platform or negatives
    rejected = {}
    for name, run in receipt["model_runs"].items():
        path = directory / "models" / name
        for filename, key in (("train.json", "training_sha256"), ("model.safetensors", "checkpoint_sha256"),
                              ("calibration.json", "calibration_sha256"), ("evaluation.json.gz", "evaluation_sha256")):
            if file_hash(path / filename) != run[key]:
                raise CensusError("receipt_hash", f"Asset bytes differ: {name}/{filename}")
        predictor = Predictor(path / "model.safetensors", path / "calibration.json")
        training = load_json(path / "train.json")
        split = load_json(path / "split.json")
        photo = name.startswith("coco-pilot")
        if photo:
            expected_split = {"version": 1, "manifest_records_sha256": photo_hash,
                              **{group: [sample.id for sample in photos if sample.split == group]
                                 for group in ("train", "calibration", "test")}}
        else:
            expected_split = split_plan(training["config"]["examples"])
        if (predictor.meta["source"] != source or training["source"] != source
                or training["steps"] != (PHOTO_STEPS if photo else STEPS)
                or training["history"][-1]["step"] != training["steps"]
                or training["weights_sha256"] != predictor.model_sha
                or training["initialization"] != "random" or split != expected_split
                or len(training["initial_sha256"]) != 64
                or training["seed"] != int(name.rsplit("-", 1)[1])
                or any(predictor.meta[key] != training[key] for key in
                       ("seed", "steps", "split_sha256", "initial_sha256", "detector", "profile"))
                or predictor.meta["split_sha256"] != digest(canonical(split))):
            raise CensusError("training", "Training receipt or frozen split does not match")
        samples = [sample for sample in photos if sample.split == "test"] if photo else synthetic
        rows = read_rows(path / "evaluation.json.gz")
        check_rows(rows, samples, predictor, run["metrics"], replay)
        if negatives and name == "synthetic-dense-tiny-413":
            rejected = semantic_negative_controls(rows, samples, predictor, run["metrics"])
    demonstration = directory / "panorama"
    image, meta = decode((demonstration / "panorama.png").read_bytes())
    sample = harbor(4, "test", panorama=True)
    if meta["sha256"] != digest(sample_payload(sample)):
        raise CensusError("demo", "Panorama differs from its source fixture")
    truth = load_json(demonstration / "truth.json")
    prediction = load_json(demonstration / "prediction.json")
    expected_truth = {**sample.annotation, "coordinates": "raw", "image": meta}
    if truth != expected_truth or prediction["image"] != meta:
        raise CensusError("demo", "Panorama annotation changed or frame is misbound")
    validate(prediction)
    expected_run = receipt["model_runs"]["synthetic-dense-tiny-413"]
    if prediction["model"]["sha256"] != expected_run["checkpoint_sha256"]:
        raise CensusError("demo", "Panorama does not name the released model")
    if replay:
        path = directory / "models" / "synthetic-dense-tiny-413"
        demo = Predictor(path / "model.safetensors", path / "calibration.json")
        if demo.predict(image, meta, tile=True) != prediction:
            raise CensusError("demo", "Panorama inference replay differs")
    calculation = report([{"id": sample.id, "site": sample.site, "truth": truth, "prediction": prediction}],
                         bootstrap=0)
    if calculation != load_json(demonstration / "metrics.json"):
        raise CensusError("demo", "Panorama metrics differ")
    return {"source": source, "models": len(expected), "geometry_cases": 10_000,
            "exact_model_replay": replay, "semantic_negative_controls": rejected}
