"""Shared inference, abstention, tiling, and panoptic assembly."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors import SafetensorError, safe_open
import torch
from torch.nn.functional import interpolate

from .geometry import Frame, document, raw_mask, segment, validate
from .io import CensusError, bounded_read, decode, file_hash, load_json
from .network import CensusNet, mask_logits
from .taxonomy import SCHEMA, STUFF, THINGS, UNKNOWN

MAX_DETECTIONS = 24


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / total if total else 0.


@dataclass
class Candidate:
    score: float
    category: int
    probability: float
    descriptor: list
    box: tuple
    fitted_mask: np.ndarray
    frame: Frame
    offset: tuple


def tile_windows(width, height):
    # Start with the largest useful square. Overlap ensures a seam has at least
    # one neighboring crop with full context, within a bounded tile count.
    side = max(min(width, height), math.ceil(max(width, height) / 5))
    if width <= side and height <= side:
        return []
    def starts(span):
        if span <= side:
            return [0]
        count = math.ceil((span - side) / (.72 * side)) + 1
        return sorted({int(round(x)) for x in np.linspace(0, span - side, count)})
    return [(x, y, min(width, x + side), min(height, y + side))
            for y in starts(height) for x in starts(width)]


def descriptor_distance(descriptor, center):
    return float(np.linalg.norm(np.asarray(descriptor) - center))


class Predictor:
    def __init__(self, path, calibration=None, device="cpu", threads=2):
        if device not in {"cpu", "mps", "cuda"} or not 1 <= threads <= 8:
            raise CensusError("device", "Unknown device or thread budget")
        if device == "cuda" and not torch.cuda.is_available() or (
                device == "mps" and not torch.backends.mps.is_available()):
            raise CensusError("device", f"{device} is unavailable")
        self.path = Path(path)
        if self.path.stat().st_size > 20_000_000:
            raise CensusError("checkpoint", "Checkpoint exceeds the parameter budget")
        torch.set_num_threads(threads)
        try:
            with safe_open(self.path, framework="pt", device="cpu") as artifact:
                self.meta = json.loads(artifact.metadata()["scene_census"])
                if self.meta["version"] != SCHEMA:
                    raise ValueError("model version")
                self.network = CensusNet(self.meta["detector"], self.meta["profile"]).to(device)
                self.network.load_state_dict({key: artifact.get_tensor(key) for key in artifact.keys()})
        except (KeyError, TypeError, ValueError, RuntimeError, SafetensorError) as error:
            raise CensusError("checkpoint", f"Invalid or incompatible model: {error}") from error
        self.network.eval()
        self.device = device
        self.model_sha = file_hash(self.path)
        self.calibration = load_json(calibration, 250_000) if calibration else None
        self.calibration_sha = file_hash(calibration) if calibration else None
        if calibration:
            self._validate_calibration()

    def _validate_calibration(self):
        try:
            rules = self.calibration["domains"]
            declared = self.calibration["version"] == SCHEMA and self.calibration["model_sha256"] == self.model_sha
            if not declared or "standard" not in rules or not 0 < self.calibration["proposal_threshold"] < 1:
                raise ValueError("version, model or threshold")
            for rule in rules.values():
                if not isinstance(rule, dict) or set(rule) != {str(category) for category in THINGS}:
                    raise ValueError("classes")
                for row in rule.values():
                    if (not 0 < row["confidence"] <= 1 or not 0 < row["distance"] <= 100
                            or np.asarray(row["center"]).shape != (8,) or not np.isfinite(row["center"]).all()):
                        raise ValueError("bounds")
        except (KeyError, TypeError, ValueError) as error:
            raise CensusError("calibration", "Calibrator is invalid or bound to a different model") from error

    @torch.inference_mode()
    def run(self, image, *, origin=(0, 0), threshold=.18, limit=72):
        frame = Frame(*image.size, self.network.size)
        pixels = np.array(frame.forward(image), dtype=np.float32).transpose(2, 0, 1) / 255
        output = self.network(torch.from_numpy(pixels).unsqueeze(0).to(self.device))
        scores = output["objectness"][0].sigmoid()
        ids = scores.topk(min(limit, len(scores))).indices
        ids = ids[scores[ids] >= threshold]
        fitted = mask_logits(output, 0, ids)
        fitted = interpolate(fitted[:, None], (frame.size, frame.size), mode="bilinear",
                             align_corners=False).squeeze(1).sigmoid().cpu().numpy()
        probabilities, labels = output["class"][0, ids].softmax(-1).max(-1)
        rectangles = output["boxes"][0, ids].cpu().tolist()
        descriptors = torch.nn.functional.normalize(output["kernels"][0, ids], dim=-1).cpu().tolist()
        sx, sy, width, height = frame.fit
        ox, oy = origin
        candidates = []
        for score, probability, label, rect, mask, descriptor in zip(
                scores[ids].cpu().tolist(), probabilities.cpu().tolist(), labels.cpu().tolist(),
                rectangles, fitted, descriptors):
            lx, ty, rx, by = [value * frame.size for value in rect]
            x1 = max(0, min(frame.width, math.floor((lx - sx) * frame.width / width)))
            x2 = max(0, min(frame.width, math.ceil((rx - sx) * frame.width / width)))
            y1 = max(0, min(frame.height, math.floor((ty - sy) * frame.height / height)))
            y2 = max(0, min(frame.height, math.ceil((by - sy) * frame.height / height)))
            if x2 <= x1 or y2 <= y1:
                continue
            candidates.append(Candidate(score, THINGS[label], probability, descriptor,
                                        (x1 + ox, y1 + oy, x2 + ox, y2 + oy), mask, frame, origin))
        semantic = interpolate(output["stuff"], (frame.size, frame.size), mode="bilinear",
                               align_corners=False)[0].argmax(0).to(torch.uint8).cpu().numpy()
        return candidates, frame.inverse_mask(semantic)

    def proposals(self, image, *, tile=False, threshold=.18, limit=MAX_DETECTIONS):
        candidates, semantic = self.run(image, threshold=threshold)
        if tile:
            width, height = image.size
            windows = tile_windows(width, height)
            if not windows and min(width, height) >= 256:
                x, y = width // 2, height // 2
                dx, dy = width // 8, height // 8
                windows = [(0, 0, x + dx, y + dy), (x - dx, 0, width, y + dy),
                           (0, y - dy, x + dx, height), (x - dx, y - dy, width, height)]
            for window in windows:
                crop, _ = self.run(image.crop(window), origin=window[:2], threshold=threshold, limit=36)
                candidates.extend(crop)
        keep = []
        for candidate in sorted(candidates, key=lambda item: item.score, reverse=True):
            if any(box_iou(candidate.box, item.box) >= .36 for item in keep):
                continue
            keep.append(candidate)
            if len(keep) == limit:
                break
        return keep, semantic

    def category(self, candidate, domain):
        if not self.calibration:
            return (candidate.category if candidate.probability >= .55 else UNKNOWN,
                    None, "uncalibrated-confidence")
        all_rules = self.calibration["domains"]
        rules = all_rules.get(domain, all_rules["standard"])[str(candidate.category)]
        distance = descriptor_distance(candidate.descriptor, rules["center"])
        known = candidate.probability >= rules["confidence"] and distance <= rules["distance"]
        return (candidate.category if known else UNKNOWN, round(distance, 6),
                domain if domain in all_rules else "standard fallback")

    def predict(self, image, image_meta, *, tile=False, domain="standard", threshold=None):
        if threshold is None:
            threshold = self.calibration["proposal_threshold"] if self.calibration else .18
        candidates, semantic = self.proposals(image, tile=tile, threshold=threshold)
        width, height = image.size
        owners = np.zeros((height, width), dtype=np.uint8)
        info = {}
        for candidate in candidates:
            x1, y1, x2, y2 = candidate.box
            local = owners[y1:y2, x1:x2]
            ox, oy = candidate.offset
            frame = candidate.frame
            fx, fy, fw, fh = frame.fit
            crop = (fx + (x1 - ox) * fw / frame.width, fy + (y1 - oy) * fh / frame.height,
                    fx + (x2 - ox) * fw / frame.width, fy + (y2 - oy) * fh / frame.height)
            mask = np.asarray(Image.fromarray(candidate.fitted_mask).resize(
                (x2 - x1, y2 - y1), Image.Resampling.BILINEAR, box=crop)) >= .5
            visible = mask & (local == 0)
            if int(visible.sum()) < max(4, int(mask.sum()) // 5):
                continue
            category, distance, calibration = self.category(candidate, domain)
            ident = len(info) + 1
            local[visible] = ident
            visible_fraction = visible.sum() / mask.sum()
            occlusion = "heavy" if visible_fraction < .5 else "partial" if visible_fraction < .9 else "clear"
            info[ident] = (category, candidate.score * candidate.probability,
                           {"prior_leaf": candidate.category, "open_distance": distance,
                            "calibration_domain": calibration, "occlusion": occlusion})
        for idx, category in enumerate(STUFF):
            mask = (semantic == idx) & (owners == 0)
            if mask.any():
                ident = 200 + category
                owners[mask] = ident
                info[ident] = (category, 1., {})
        raw_owners = raw_mask(owners, image_meta["orientation"])
        segments = [segment(raw_owners == ident, category, ident, score, **extras)
                    for ident, (category, score, extras) in info.items()]
        width, height = image_meta["raw"]
        scene = document(width, height, segments, coordinates="raw", image=image_meta,
                         model={"sha256": self.model_sha, "source": self.meta["source"],
                                "calibration_sha256": self.calibration_sha,
                                "detector": self.network.detector, "profile": self.network.profile},
                         mode={"tile": tile, "domain": domain, "proposal_threshold": threshold})
        validate(scene)
        return scene

    def file(self, path, **options):
        image, metadata = decode(bounded_read(path))
        return self.predict(image, metadata, **options)
