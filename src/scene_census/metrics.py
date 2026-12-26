"""Panoptic statistics, box PR curves and site-resampled intervals."""

from collections import Counter, defaultdict

import numpy as np

from .geometry import box_iou, validate
from .taxonomy import BY_ID, THINGS, UNKNOWN

MATCH = tuple(round(.50 + .05 * index, 2) for index in range(10))


def pq_stats(truth, prediction):
    g, p = validate(truth), validate(prediction)
    if g.shape != p.shape:
        raise ValueError("Prediction and reference use different pixel grids")
    factors, cardinality = np.unique((g.astype(np.int64) << 16) | p, return_counts=True)
    intersections = dict(zip(factors.tolist(), cardinality.tolist()))
    gt, got = [{item["id"]: item for item in doc["segments"]} for doc in (truth, prediction)]
    stats = {category: [0., 0, 0, 0, 0, 0] for category in BY_ID}
    matched_truth, matched_pred = set(), set()
    for packed, amount in intersections.items():
        i, j = packed >> 16, packed & 65535
        if not i or not j or gt[i]["category"] != got[j]["category"]:
            continue
        category = gt[i]["category"]
        stat = stats[category]
        stat[4] += amount
        union = gt[i]["area"] + got[j]["area"] - amount - intersections.get(j, 0)
        ratio = amount / union
        if ratio > .5:
            stat[0] += ratio
            stat[1] += 1
            matched_truth.add(i)
            matched_pred.add(j)
    for ident, row in gt.items():
        stat = stats[row["category"]]
        stat[3] += ident not in matched_truth
        stat[5] += row["area"]
    for ident, row in got.items():
        stat = stats[row["category"]]
        nonvoid = row["area"] - intersections.get(ident, 0)
        stat[2] += ident not in matched_pred and nonvoid * 2 >= row["area"]
        stat[5] += nonvoid
    for stat in stats.values():
        stat[5] -= stat[4]
    return stats


def summarize(stats):
    per_class = {}
    for category, (total, tp, fp, fn, pixels, union) in stats.items():
        weight = tp + .5 * (fp + fn)
        per_class[category] = {"pq": total / weight if weight else None,
                               "sq": total / tp if tp else None,
                               "rq": tp / weight if weight else None,
                               "iou": pixels / union if union else None,
                               "tp": int(tp), "fp": int(fp), "fn": int(fn)}
    return per_class


def _ap(rows, category, size="all", *, reverse_ties=False):
    if size not in ("all", "small", "medium", "large"):
        raise ValueError("Unknown box AP size stratum")
    def selected(entry, dimensions):
        if entry["category"] != category:
            return False
        x, y, r, b = entry["box"]
        fraction = (r - x) * (b - y) / (dimensions[0] * dimensions[1])
        return size == "all" or size == ("small" if fraction < .012 else "medium" if fraction < .04 else "large")

    references = {}
    candidates = []
    for row in rows:
        truth, prediction, identifier = row["truth"], row["prediction"], row["id"]
        if identifier in references:
            raise ValueError("Duplicate evaluation identity")
        references[identifier] = [item for item in truth["segments"] if selected(item, truth["size"])]
        candidates.extend((item["score"], identifier, item["id"], item)
                          for item in prediction["segments"] if selected(item, prediction["size"]))
    positives = sum(map(len, references.values()))
    if not positives:
        return {"ap": None, "ap50": None, "support": 0}, 0
    frequencies = Counter(item[0] for item in candidates)
    tied_count = sum(count for count in frequencies.values() if count > 1)
    # Stable sorts reverse only the secondary identity ordering, never scores.
    candidates.sort(key=lambda item: (item[1], item[2]), reverse=reverse_ties)
    candidates.sort(key=lambda item: -item[0])
    associations = [[(box_iou(item["box"], target["box"]), index)
                     for index, target in enumerate(references[identifier])]
                    for _, identifier, _, item in candidates]
    scores = []
    for threshold in MATCH:
        claimed = defaultdict(set)
        hits = []
        for (_, identifier, _, _), overlaps in zip(candidates, associations):
            available = [(iou, j) for iou, j in overlaps if j not in claimed[identifier]]
            quality, index = max(available, default=(0., -1))
            hits.append(quality >= threshold)
            if hits[-1]:
                claimed[identifier].add(index)
        recall = np.cumsum(hits) / positives
        precision = np.cumsum(hits) / np.arange(1, 1 + len(hits))
        scores.append(float(np.mean([precision[recall >= point].max(initial=0.)
                                      for point in np.linspace(0, 1, 101)])))
    return {"ap": float(np.mean(scores)), "ap50": scores[0], "support": positives}, tied_count


def ap(rows, category, size="all"):
    return _ap(rows,category,size)[0]


def ap_tie_sensitivity(rows,category,size="all"):
    """Probe two deterministic, score-preserving orders. Not extremal bounds."""
    canonical, tied = _ap(rows,category,size)
    reverse, _ = _ap(rows,category,size,reverse_ties=True) if tied else (canonical,0)
    span = None if canonical["ap"] is None else abs(canonical["ap"]-reverse["ap"])
    return dict(canonical=canonical,reversed_ties=reverse,candidate_ties=tied,observed_ap_span=span)


def mean_pq(stats):
    values = [item["pq"] for item in summarize(stats).values() if item["pq"] is not None]
    return float(np.mean(values)) if values else None


def merge(stats):
    if not stats:
        return {category: [0., 0, 0, 0, 0, 0] for category in BY_ID}
    return {category: np.sum([item[category] for item in stats], axis=0).tolist()
            for category in BY_ID}


def site_composition(by_site):
    """Contrast pooled PQ with equal weighting across supported sites per class.

    The pooled denominator is TP + .5*(FP+FN), not image count. Sites with
    no category evidence are explicit nulls; neither mean extrapolates to
    unsupported sites or estimates the effect of switching deployments.
    """
    classes = sorted({category for stats in by_site.values() for category in stats})
    out = {}
    for category in classes:
        sites = {}
        numerator = denominator = 0.
        values = []
        for site, stats in sorted(by_site.items()):
            total, tp, fp, fn, _, _ = stats.get(category, [0.,0,0,0,0,0])
            weight = tp + .5*(fp+fn)
            score = total / weight if weight else None
            sites[site] = {"denominator": float(weight), "pq": score}
            if weight:
                numerator += total
                denominator += weight
                values.append(score)
        out[str(category)] = {
            "pooled_pq": numerator / denominator if denominator else None,
            "site_equal_pq": float(np.mean(values)) if values else None,
            "supported_sites": len(values), "sites": sites}
    return out


def site_exclusion(by_site):
    """Separate leave-site-out quality shifts from changes in class support.

    Macro PQ averages only supported classes. A site that contributes the sole
    examples of a difficult class can improve the raw remaining PQ simply by
    removing that class. Compare both scores on the still-supported classes.
    This is a deterministic sensitivity audit of the observed corpus.
    """
    sites = sorted(by_site)
    full = summarize(merge([by_site[site] for site in sites])) if sites else {}
    support = sorted(c for c, row in full.items() if row["pq"] is not None)
    full_score = float(np.mean([full[c]["pq"] for c in support])) if support else None
    exclusions = []
    if len(sites) > 1:
        for omitted in sites:
            remaining = summarize(merge([by_site[s] for s in sites if s != omitted]))
            shared = [c for c in support if remaining[c]["pq"] is not None]
            after = float(np.mean([remaining[c]["pq"] for c in shared])) if shared else None
            before = float(np.mean([full[c]["pq"] for c in shared])) if shared else None
            exclusions.append({"omitted_site": omitted,
                               "remaining_pq": after,
                               "lost_classes": [c for c in support if c not in shared],
                               "shared_classes": shared,
                               "full_pq_on_shared_classes": before,
                               "shared_class_pq_delta": None if before is None else after - before})
    return {"full_pq": full_score, "full_supported_classes": support,
            "leave_one_out": exclusions}


def report(rows, *, bootstrap=300, include_tie_sensitivity=False):
    if (isinstance(bootstrap, (bool, np.bool_)) or not isinstance(bootstrap, (int, np.integer))
            or bootstrap < 0):
        raise ValueError("Bootstrap replicates must be a nonnegative integer")
    # Box AP reuses the same image corpus for every category and size.
    rows = list(rows)
    seen = set()
    by_site = defaultdict(list)
    count_loss = defaultdict(list)
    bands = defaultdict(lambda: [0, 0])
    for row in rows:
        if row["id"] in seen:
            raise ValueError("Duplicate evaluation identity")
        seen.add(row["id"])
        truth, prediction = row["truth"], row["prediction"]
        by_site[row["site"]].append(pq_stats(truth, prediction))
        true_count, pred_count = [Counter(item["category"] for item in doc["segments"])
                                  for doc in (truth, prediction)]
        for category in (*THINGS, UNKNOWN):
            count_loss[category].append(abs(true_count[category] - pred_count[category]))
        for entry in truth["segments"]:
            if "occlusion" not in entry:
                continue
            pair = bands[entry["occlusion"]]
            pair[1] += 1
            pair[0] += any(item["category"] == entry["category"] and box_iou(item["box"], entry["box"]) >= .5
                           for item in prediction["segments"])
    site_stats = {site: merge(items) for site,items in by_site.items()}
    sites = [site_stats[site] for site in sorted(site_stats)]
    stats = merge(sites)
    confidence = None
    if len(sites) > 1 and bootstrap:
        sampler = np.random.default_rng(9187)
        estimates = [mean_pq(merge([sites[int(index)] for index in sampler.integers(len(sites), size=len(sites))]))
                     for _ in range(bootstrap)]
        supported = [value for value in estimates if value is not None]
        if supported:
            confidence = np.quantile(supported, [.025, .975]).tolist()
    result = {"images": len(seen), "sites": len(sites), "pq": mean_pq(stats), "pq_site_ci95": confidence,
            "site_composition": site_composition(site_stats),
            "site_exclusion": site_exclusion(site_stats),
            "class": {str(key): value for key, value in summarize(stats).items()},
            "box_ap": {str(category): {size: ap(rows, category, size)
                                       for size in ("all", "small", "medium", "large")}
                       for category in (*THINGS, UNKNOWN)},
            "count_mae": {str(key): float(np.mean(value)) for key, value in count_loss.items()},
            "occlusion_box_recall": dict(bands)}

    if include_tie_sensitivity:
        result["box_ap_tie_sensitivity"] = {
            str(category): {size: ap_tie_sensitivity(rows, category, size)
                            for size in ("all", "small", "medium", "large")}
            for category in (*THINGS, UNKNOWN)
        }
    return result


def paired_site_count_audit(rows, category):
    """Exact whole-site swaps of paired per-image object-count errors.

    Rows share a reference and two predictions. Under an independent-site,
    exchangeable paired null, either system label can be swapped for every
    image at a site jointly. This is a fixed-corpus conditional diagnostic,
    not a panoptic-quality test, confidence interval or causal claim.
    """
    if type(category) is not int or category not in (*THINGS, UNKNOWN):
        raise ValueError("Expected an object category")
    seen = set()
    totals = defaultdict(int)
    images = defaultdict(int)
    for row in rows:
        identity, site = row["id"], row["site"]
        if (not isinstance(identity, str) or not identity or identity in seen
                or not isinstance(site, str) or not site):
            raise ValueError("Require unique paired image IDs and nonempty site IDs")
        seen.add(identity)
        truth, first, second = (row[key] for key in ("truth", "first", "second"))
        grids = [validate(doc).shape for doc in (truth, first, second)]
        if grids[0] != grids[1] or grids[0] != grids[2]:
            raise ValueError("Paired images must share the reference grid")
        counts = [sum(item["category"] == category for item in doc["segments"])
                  for doc in (truth, first, second)]
        totals[site] += abs(counts[1]-counts[0])-abs(counts[2]-counts[0])
        images[site] += 1
    if not 2 <= len(totals) <= 16:
        raise ValueError("Exact audit supports 2..16 paired sites")
    weights = [totals[site] for site in sorted(totals)]
    observed = abs(sum(weights))
    # Count multiplicities as sites are added, including zero-effect sites.
    distribution = Counter({0: 1})
    for weight in weights:
        updated = Counter()
        for value, count in distribution.items():
            updated[value + weight] += count
            updated[value - weight] += count
        distribution = updated
    assignments = 2**len(weights)
    extreme = sum(count for value, count in distribution.items() if abs(value) >= observed)
    return {"category": category, "images": len(seen), "sites": len(weights),
            "net_absolute_error": sum(weights), "extreme": extreme, "assignments": assignments,
            "tail_fraction": extreme/assignments,
            "site_differences": [{"site": site, "images": images[site], "delta": totals[site]}
                                 for site in sorted(totals)],
            "scope": "conditional paired site swaps; exchangeability required"}
