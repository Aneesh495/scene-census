"""Independent scanline oracle for class intersections and panoptic matching.

No production geometry, evaluator, or inference code is imported.
"""

from collections import defaultdict


def reference_layers(scene):
    width, height = scene["size"]
    segments = scene["segments"]
    previous = 0
    identifiers = set()
    intervals = []
    stuff = set()
    for entry in segments:
        ident = entry["id"]
        category = entry["category"]
        if ident in identifiers or not 1 <= ident <= 65535 or category not in range(1, 9):
            raise ValueError("Invalid independent segment identity")
        identifiers.add(ident)
        if 4 <= category <= 7:
            if category in stuff:
                raise ValueError("Independent check found split background")
            stuff.add(category)
        minimum_x, maximum_x = width, 0
        minimum_y, maximum_y = height, 0
        area = 0
        previous = -1
        for start, number in entry["runs"]:
            end = start + number
            if start <= previous or number <= 0 or end > width * height:
                raise ValueError("Independent run bound failed")
            previous = end
            y1, x1 = divmod(start, width)
            y2, x2 = divmod(end - 1, width)
            if y1 < y2:
                x1, x2 = 0, width - 1
            minimum_x, maximum_x = min(minimum_x, x1), max(maximum_x, x2 + 1)
            minimum_y, maximum_y = min(minimum_y, y1), max(maximum_y, y2 + 1)
            area += number
            intervals.append((start, end, ident))
        if entry["area"] != area or entry["box"] != [minimum_x, minimum_y, maximum_x, maximum_y]:
            raise ValueError("Independent mask extent differs")
    intervals.sort()
    previous = 0
    for start, stop, _ in intervals:
        if start < previous:
            raise ValueError("Independent check found panoptic overlap")
        previous = stop
    return intervals


def reference_pq(truth, prediction):
    if truth["size"] != prediction["size"]:
        raise ValueError("Independent frame size differs")
    ground = reference_layers(truth)
    test = reference_layers(prediction)
    gt, pd = [{segment["id"]: segment for segment in scene["segments"]} for scene in (truth, prediction)]
    overlap = defaultdict(int)
    i = j = 0
    while i < len(ground) and j < len(test):
        low, high, target = ground[i]
        begin, end, found = test[j]
        intersection = min(high, end) - max(low, begin)
        if intersection > 0:
            overlap[target, found] += intersection
        if high <= end:
            i += 1
        if end <= high:
            j += 1
    predicted_inside = defaultdict(int)
    for (_, found), amount in overlap.items():
        predicted_inside[found] += amount
    counted_target, counted_found = set(), set()
    result = {category: [0., 0, 0, 0, 0, 0] for category in range(1, 9)}
    for (target, found), amount in overlap.items():
        category = gt[target]["category"]
        if category != pd[found]["category"]:
            continue
        stat = result[category]
        stat[4] += amount
        union = gt[target]["area"] + predicted_inside[found] - amount
        if 2 * amount > union:
            counted_target.add(target)
            counted_found.add(found)
            stat[0] += amount / union
            stat[1] += 1
    for ident, item in gt.items():
        stat = result[item["category"]]
        stat[3] += ident not in counted_target
        stat[5] += item["area"]
    for ident, item in pd.items():
        stat = result[item["category"]]
        stat[2] += ident not in counted_found and 2 * predicted_inside[ident] >= item["area"]
        stat[5] += predicted_inside[ident]
    for stat in result.values():
        stat[5] -= stat[4]
    return result
