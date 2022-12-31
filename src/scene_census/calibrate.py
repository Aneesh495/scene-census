"""Fit confidence and descriptor thresholds using calibration examples only."""

from collections import defaultdict

import numpy as np

from .dataset import DOMAINS, harbor
from .io import CensusError, write_json
from .predict import box_iou, descriptor_distance
from .taxonomy import SCHEMA, THINGS, UNKNOWN


def fit_rule(rows):
    positives = [item for item, correct in rows if correct]
    if not positives:
        return {"center": [0.] * 8, "confidence": 1., "distance": .000001, "support": 0}
    center = np.mean([item.descriptor for item in positives], axis=0)
    distances = np.array([descriptor_distance(item.descriptor, center) for item, _ in rows])
    probabilities = np.array([item.probability for item, _ in rows])
    labels = np.array([correct for _, correct in rows])
    distance_grid = np.quantile(distances[labels], [.50, .75, .85, .92, .97, 1.])
    best = (-1., .5, 2.)
    for confidence in (.4, .5, .6, .7, .8, .9, .95):
        for distance in distance_grid:
            kept = (probabilities >= confidence) & (distances <= distance)
            accepted = np.count_nonzero(kept & labels)
            # Count a wrong accepted leaf twice relative to an abstention.
            quality = accepted - 2 * np.count_nonzero(kept & ~labels)
            best = max(best, (quality, confidence, float(distance)))
    _, confidence, distance = best
    return {"center": center.tolist(), "confidence": confidence, "distance": max(distance, .000001),
            "support": len(positives), "negatives": len(rows) - len(positives)}


def fit(predictor, destination, samples=None):
    if samples is None:
        samples = [harbor(index, "calibration", domain) for domain in DOMAINS for index in range(32)]
    if any(sample.split != "calibration" for sample in samples):
        raise CensusError("split", "Calibration accepts only the frozen calibration split")
    thresholds = (.06, .09, .12, .16, .20, .25, .32, .40, .50)
    counts = defaultdict(lambda: [0, 0, 0])
    observed = defaultdict(list)
    for sample in samples:
        targets = [row for row in sample.annotation["segments"] if row["category"] in (*THINGS, UNKNOWN)]
        candidates, _ = predictor.proposals(sample.image, threshold=thresholds[0])
        matched = set()
        tagged = []
        for candidate in candidates:
            remaining = [(box_iou(candidate.box, row["box"]), index, row["category"])
                         for index, row in enumerate(targets) if index not in matched]
            quality, target, label = max(remaining, default=(0, -1, 0))
            if quality >= .4:
                matched.add(target)
            else:
                label = 0
            tagged.append((candidate, label))
        observed[sample.domain].extend(tagged)
        for threshold in thresholds:
            active = [label for candidate, label in tagged if candidate.score >= threshold]
            true, false = sum(label > 0 for label in active), sum(label == 0 for label in active)
            stat = counts[threshold]
            stat[0] += true
            stat[1] += false
            stat[2] += len(targets) - true
    threshold = max(thresholds, key=lambda value: 2 * counts[value][0] / max(
        1, 2 * counts[value][0] + counts[value][1] + counts[value][2]))
    rules = {}
    pooled = [row for domain in observed.values() for row in domain]
    for domain, rows in {"standard": pooled, **observed}.items():
        rules[domain] = {}
        for category in THINGS:
            selected = [(item, target == category) for item, target in rows
                        if item.category == category and item.score >= threshold]
            # Sparse domains pool evidence rather than fitting a one-example cutoff.
            if sum(correct for _, correct in selected) < 8:
                selected = [(item, target == category) for item, target in pooled
                            if item.category == category and item.score >= threshold]
            rules[domain][str(category)] = fit_rule(selected)
    result = {"version": SCHEMA, "model_sha256": predictor.model_sha, "proposal_threshold": threshold,
              "domains": rules, "samples": len(samples),
              "proposal_sweep": {str(key): dict(zip(("tp", "fp", "fn"), counts[key])) for key in thresholds}}
    write_json(destination, result)
    return result
