"""Capture model-bound preview evidence and reject rehashed semantic changes."""

from collections import defaultdict
from copy import deepcopy
import gzip
import math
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
from .io import (CensusError, atomic_write, bounded_read, canonical, decode, digest, file_hash, load_json,
                 png_bytes, write_json)
from .metrics import pq_stats, report
from .oracle import reference_pq
from .novelty import best_unknown_box, novelty_counts, object_matches
from .predict import Predictor
from .proofs import batch_trial, geometry_trials, golden_cases, gradient_trials
from .taxonomy import BY_ID, UNKNOWN
from .training import TrainingConfig, train

SEEDS = (413, 719, 1153)
STEPS = 620
PHOTO_STEPS = 400
SOURCE = re.compile(r"[0-9a-f]{40}")
MAX_EVIDENCE = 120_000_000
EVIDENCE_VERSION = 3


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


def freeze_rasters(output, samples):
    path = output / "inputs"
    payloads = {}
    for sample in samples:
        payload = sample_payload(sample)
        atomic_write(path / (digest(sample.id.encode()) + ".png"), payload)
        payloads[sample.id] = payload
    return payloads


def load_rasters(output, samples):
    payloads = {}
    for sample in samples:
        payload = bounded_read(output / "inputs" / (digest(sample.id.encode()) + ".png"))
        image, metadata = decode(payload)
        if metadata["raw"] != list(sample.image.size) or image.tobytes() != sample.image.tobytes():
            raise CensusError("input_pixels", "Archived raster differs from independently reconstructed source pixels")
        payloads[sample.id] = payload
    return payloads


def scores_equal(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(scores_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(scores_equal(a, b) for a, b in zip(left, right))
    if type(left) is float and type(right) is float:
        return math.isclose(left, right, rel_tol=0, abs_tol=1e-12)
    return type(left) is type(right) and left == right


def device_peak():
    amount = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return amount if sys.platform == "darwin" else amount * 1024


def sweep(rows):
    matched = [(prediction["category"], prediction["score"], truth["category"])
               for prediction, truth in object_matches(rows) if prediction and truth]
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


def results(rows, *, novelty=True):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["domain"]].append(row)
    summary = {"all": report(rows), "domains": {domain: report(items) for domain, items in grouped.items()},
               "abstention": {domain: sweep(items) for domain, items in grouped.items()}}
    if novelty:
        summary["novelty"] = {"all": novelty_counts(rows),
                              "domains": {domain: novelty_counts(items) for domain, items in grouped.items()}}
    return summary


def evaluate(predictor, samples, payloads=None):
    rows, latencies = [], []
    for sample in samples:
        payload = payloads[sample.id] if payloads is not None else sample_payload(sample)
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
    photo_tests = [sample for sample in photos if sample.split == "test"] if photos else []
    inputs = freeze_rasters(output, test_samples + photo_tests)
    suites = [("synthetic", kind, "tiny", seed) for kind in ("dense", "query") for seed in SEEDS]
    suites.append(("synthetic", "dense", "small", SEEDS[0]))
    suites.extend(("exposure", "dense", "tiny", seed) for seed in SEEDS)
    if photos is not None:
        suites.extend(("coco-pilot", kind, "tiny", seed) for kind in ("dense", "query") for seed in SEEDS)
    receipt = {"version": EVIDENCE_VERSION, "source": source,
               "environment": {"platform": platform.platform(), "machine": platform.machine(),
                               "python": platform.python_version()},
               "geometry": geometry_trials(), "gradients": gradient_trials(), "golden": golden_cases(),
               "model_runs": {}, "photo_manifest_records_sha256": photo_hash}
    panorama_sample = harbor(4, "test", panorama=True)
    panorama_image, panorama_meta = decode(png_bytes(panorama_sample.image))
    panorama_runs = {}
    for suite, detector, profile, seed in suites:
        photo_run = suite == "coco-pilot"
        name = f"{suite}-{detector}-{profile}-{seed}"
        path = output / "models" / name
        config = TrainingConfig(detector, profile, seed, PHOTO_STEPS if photo_run else STEPS,
                                exposure=suite == "exposure")
        train(config, path, source, corpus if photo_run else None, manifest if photo_run else None)
        candidates = [sample for sample in photos if sample.split == "calibration"] if photo_run else None
        fit(Predictor(path / "model.safetensors"), path / "calibration.json", candidates)
        model = Predictor(path / "model.safetensors", path / "calibration.json")
        samples = photo_tests if photo_run else test_samples
        rows, performance = evaluate(model, samples, inputs)
        score = results(rows)
        rows_path = path / "evaluation.json.gz"
        write_rows(rows_path, rows)
        model_run = {"suite": suite, "evaluation_sha256": file_hash(rows_path), "performance": performance,
                     "checkpoint_sha256": model.model_sha, "calibration_sha256": model.calibration_sha,
                     "training_sha256": file_hash(path / "train.json"), "metrics": score}
        if suite in {"synthetic", "exposure"} and detector == "dense" and profile == "tiny":
            prediction = model.predict(panorama_image, panorama_meta, tile=True)
            panorama_runs[name] = {"prediction": prediction,
                                   "best_unknown_box_iou": best_unknown_box(panorama_sample.annotation, prediction)}
        receipt["model_runs"][name] = model_run
        write_json(output / "progress.json", {"source": source, "completed": list(receipt["model_runs"]),
                                             "expected": len(suites)})
        print(f"{name} | PQ {score['all']['pq']:.4f} | {performance['median_ms']:.1f} ms", file=sys.stderr, flush=True)
    demo_model = output / "models" / "synthetic-dense-tiny-413"
    receipt["demonstration"] = demo_run(output / "panorama", source, demo_model / "model.safetensors",
                                         demo_model / "calibration.json")
    receipt["demonstration"]["output"] = "panorama"
    comparison = output / "panorama" / "exposure-comparison.json"
    write_json(comparison, panorama_runs)
    receipt["demonstration"]["exposure_comparison_sha256"] = file_hash(comparison)
    receipt["batch"] = batch_trial(Predictor(demo_model / "model.safetensors", demo_model / "calibration.json"))
    write_json(output / "receipt.json", receipt)
    return {"models": len(suites), "geometry_cases": receipt["geometry"]["cases"], "source": source}


def check_rows(rows, samples, inputs, predictor, recorded_metrics, replay, *, novelty=True):
    expected = [sample.id for sample in samples]
    if [row["id"] for row in rows] != expected:
        raise CensusError("membership", "Evaluation membership or ordering changed")
    for row, sample in zip(rows, samples):
        prediction = row["prediction"]
        payload = inputs[sample.id]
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
    if not scores_equal(results(rows, novelty=novelty), recorded_metrics):
        raise CensusError("metrics", "Recomputed metrics disagree with the receipt")


def semantic_negative_controls(rows, samples, inputs, predictor, recorded_metrics, *, novelty=True):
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
                rebuilt_metrics = results(edited, novelty=novelty)
            except (ValueError, KeyError):
                rebuilt_metrics = recorded_metrics
            check_rows(edited, samples, inputs, predictor, rebuilt_metrics, replay=True, novelty=novelty)
        except (ValueError, KeyError) as error:
            rejected[label] = {"rebuilt_hash": rehashed, "reason": getattr(error, "code", str(error))}
        else:
            raise CensusError("negative", f"Verifier accepted semantic mutation {label}")
    return rejected


def verify(directory, source, corpus=None, manifest=None, negatives=False):
    directory = Path(directory)
    receipt = load_json(directory / "receipt.json")
    if receipt["version"] not in (1, 2, EVIDENCE_VERSION) or receipt["source"] != source or not SOURCE.fullmatch(source):
        raise CensusError("source", "Receipt does not bind the requested source")
    photo_hash, photos = photo_split(corpus, manifest)
    if receipt["photo_manifest_records_sha256"] != photo_hash:
        raise CensusError("manifest", "Supply the exact frozen corpus used for the photo campaign")
    synthetic = synthetic_test()
    modern = receipt["version"] >= 3
    expected = {f"synthetic-{kind}-tiny-{seed}" for kind in ("dense", "query") for seed in SEEDS}
    expected.add("synthetic-dense-small-413")
    if modern:
        expected.update(f"exposure-dense-tiny-{seed}" for seed in SEEDS)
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
    samples_to_load = synthetic + ([sample for sample in photos if sample.split == "test"] if photos else [])
    if receipt["version"] >= 2:
        inputs = load_rasters(directory, samples_to_load)
    elif same_platform:
        inputs = {sample.id: sample_payload(sample) for sample in samples_to_load}
    else:
        raise CensusError("legacy_platform", "Version 1 campaign verification needs the original build platform")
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
            exposure = name.startswith("exposure-")
            if exposure != training["config"].get("exposure", False):
                raise CensusError("training", "Unexpected exposure training configuration")
            expected_split = split_plan(training["config"]["examples"], exposure)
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
        check_rows(rows, samples, inputs, predictor, run["metrics"], replay, novelty=modern)
        if negatives and name == "synthetic-dense-tiny-413":
            rejected = semantic_negative_controls(rows, samples, inputs, predictor, run["metrics"], novelty=modern)
    demonstration = directory / "panorama"
    image, meta = decode(bounded_read(demonstration / "panorama.png"))
    sample = harbor(4, "test", panorama=True)
    if image.size != sample.image.size or image.tobytes() != sample.image.tobytes():
        raise CensusError("demo", "Panorama pixels differ from their source fixture")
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
    if modern:
        comparison_path = demonstration / "exposure-comparison.json"
        if file_hash(comparison_path) != receipt["demonstration"]["exposure_comparison_sha256"]:
            raise CensusError("demo", "Panorama comparison changed")
        comparison = load_json(comparison_path)
        names = {f"{suite}-dense-tiny-{seed}" for suite in ("synthetic", "exposure") for seed in SEEDS}
        if set(comparison) != names:
            raise CensusError("demo", "Panorama comparison is missing a matched seed")
        for name, row in comparison.items():
            observed = row["prediction"]
            validate(observed)
            model = receipt["model_runs"][name]
            if (observed["image"] != meta or observed["model"]["sha256"] != model["checkpoint_sha256"]
                    or observed["model"]["calibration_sha256"] != model["calibration_sha256"]
                    or observed["model"]["source"] != source or observed["mode"]["tile"] is not True
                    or not scores_equal(best_unknown_box(truth, observed), row["best_unknown_box_iou"])):
                raise CensusError("demo", "Panorama comparison differs from its bound model or geometry")
            if replay:
                path = directory / "models" / name
                candidate = Predictor(path / "model.safetensors", path / "calibration.json")
                if observed != candidate.predict(image, meta, tile=True):
                    raise CensusError("demo", "Panorama exposure prediction differs on replay")
    calculation = report([{"id": sample.id, "site": sample.site, "truth": truth, "prediction": prediction}],
                         bootstrap=0)
    if not scores_equal(calculation, load_json(demonstration / "metrics.json")):
        raise CensusError("demo", "Panorama metrics differ")
    return {"source": source, "models": len(expected), "geometry_cases": 10_000,
            "exact_model_replay": replay, "semantic_negative_controls": rejected}
