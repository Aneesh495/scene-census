"""Count open-set hits, mistakes and misses against all reference objects."""

from .predict import box_iou
from .taxonomy import THINGS, UNKNOWN


def object_matches(rows):
    for row in rows:
        ground = [entry for entry in row["truth"]["segments"] if entry["category"] in (*THINGS, UNKNOWN)]
        predictions = [entry for entry in row["prediction"]["segments"] if entry["category"] in (*THINGS, UNKNOWN)]
        available = set(range(len(ground)))
        for entry in sorted(predictions, key=lambda item: -item["score"]):
            overlap, index = max(((box_iou(entry["box"], ground[i]["box"]), i) for i in available),
                                 default=(0., -1))
            if overlap >= .5:
                available.remove(index)
                yield entry, ground[index]
            else:
                yield entry, None
        for index in sorted(available):
            yield None, ground[index]


def novelty_counts(rows):
    counts = dict(targets=0, matched_as_unknown=0, matched_as_known=0, missed=0,
                  unknown_on_known_objects=0, unmatched_unknown_predictions=0)
    for prediction, target in object_matches(rows):
        if target and target["category"] == UNKNOWN:
            counts["targets"] += 1
            if prediction is None:
                counts["missed"] += 1
            else:
                key = "matched_as_unknown" if prediction["category"] == UNKNOWN else "matched_as_known"
                counts[key] += 1
        elif prediction and prediction["category"] == UNKNOWN:
            key = "unknown_on_known_objects" if target else "unmatched_unknown_predictions"
            counts[key] += 1
    return counts


def best_unknown_box(truth, prediction):
    return max((box_iou(target["box"], entry["box"])
                for target in truth["segments"] if target["category"] == UNKNOWN
                for entry in prediction["segments"] if entry["category"] == UNKNOWN),
               default=0.)
