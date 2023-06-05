"""Procedural harbor corpus and strict ingestion for licensed annotations."""

from dataclasses import dataclass
from pathlib import Path

import json

import numpy as np
from PIL import Image, ImageDraw

from .geometry import Frame, document, segment, validate
from .io import CensusError, bounded_read, canonical, decode, digest, load_json
from .taxonomy import STUFF, THINGS, UNKNOWN

DOMAINS = ("standard", "low-light", "aerial-style", "illustration", "underwater-style", "extreme-wide")
CORPUS_PIXEL_LIMIT = 120_000_000
SPLITS = ("train", "calibration", "test")
BAR = ((144, 192, 222), (41, 114, 141), (172, 145, 109), (72, 114, 77))


@dataclass(frozen=True)
class Sample:
    id: str
    split: str
    site: str
    domain: str
    image: Image.Image
    annotation: dict
    provenance: dict


def paint_object(draw, category, x, y, scale, color):
    def xy(dx, dy):
        return (int(x + scale * dx), int(y + scale * dy))

    if category == 1:
        draw.polygon([xy(-15, 1), xy(16, 1), xy(10, 8), xy(-10, 8)], fill=color)
        draw.rectangle((xy(-7, -6), xy(5, 1)), fill=color)
        draw.line((xy(-3, -12), xy(-3, 1)), fill=color, width=max(1, int(scale * 2)))
    elif category == 2:
        draw.ellipse((xy(-6, -10), xy(6, 2)), fill=color)
        draw.rectangle((xy(-2, 1), xy(2, 9)), fill=color)
        draw.ellipse((xy(-8, 7), xy(8, 11)), fill=color)
    elif category == 3:
        points = [(-14, -5), (-5, -5), (0, -1), (5, -5), (14, -5),
                  (8, 1), (4, 2), (1, 6), (-4, 3), (-8, 1)]
        draw.polygon([xy(dx, dy) for dx, dy in points], fill=color)
    else:
        draw.polygon([xy(0, -12), xy(13, 2), xy(1, 13), xy(-13, 1)], fill=color)
        draw.line((xy(1, 12), xy(7, 19), xy(2, 23)), fill=color, width=max(1, int(scale * 2)))


def paint_exposure(draw, x, y, scale, variant, color):
    def point(dx, dy):
        return int(x + scale * dx), int(y + scale * dy)

    if variant == 0:
        draw.ellipse((point(-12, -10), point(13, 9)), fill=color)
    elif variant == 1:
        draw.polygon([point(-13, -10), point(13, -10), point(5, 8), point(-5, 8)], fill=color)
        draw.line((point(3, 7), point(4, 17), point(-2, 23)), fill=color, width=max(1, int(scale * 2)))
    else:
        draw.polygon([point(-3, -12), point(3, -12), point(3, -3), point(12, -3), point(12, 3),
                      point(3, 3), point(3, 12), point(-3, 12), point(-3, 3), point(-12, 3),
                      point(-12, -3), point(-3, -3)], fill=color)


def harbor(index, split, domain="standard", panorama=False, exposure=False):
    if split not in SPLITS or domain not in DOMAINS or not 0 <= index < 10_000:
        raise CensusError("fixture", "Unknown fixture split, domain or index")
    block = SPLITS.index(split)
    site_number = index % (8, 3, 6)[block]
    site = f"harbor-{block}-{site_number}"
    style = np.random.default_rng(7300 + block * 60 + site_number)
    random = np.random.default_rng(63193 + block * 100_000 + 13 * index + DOMAINS.index(domain))
    width, height = (520, 168) if panorama else (220, 48) if domain == "extreme-wide" else (192, 128)
    yy, xx = np.mgrid[:height, :width]
    shift = style.integers(-17, 17)
    horizon = height * .44 + shift * .45 + 5 * np.sin(xx / 28 + site_number)
    if domain == "aerial-style":
        horizon = height * .12 + .2 * xx
    regions = np.where(yy < horizon, 4, np.where(yy < horizon + 12, 6, 5))
    tree_edge = horizon - np.maximum(0, np.cos(xx / 17 + site_number) * (height * .12))
    regions[(yy >= tree_edge) & (yy < horizon) & (xx < width * .81)] = 7
    colors = np.array(BAR, dtype=np.float32) + style.integers(-14, 15, (4, 3))
    pixels = colors[regions - 4] + (yy[..., None] / height - .5) * 24
    if domain != "illustration":
        pixels += random.normal(0, 3.5, size=(height, width, 1))
        pixels += ((regions == 5) * (3 * np.sin(.2 * xx + .6 * yy)))[..., None]
    image = Image.fromarray(np.uint8(np.clip(pixels, 0, 255)))
    canvas = ImageDraw.Draw(image)
    owner = Image.new("I", (width, height))
    id_draw = ImageDraw.Draw(owner)
    objects = []
    count = 19 if panorama else int(random.integers(1, 8))
    for number in range(count):
        category = 1 + (index + number) % 3
        if split != "train" and number == count - 1 and (panorama or index % 3 == 0):
            category = UNKNOWN
        scale = random.uniform(.47, 1.03) * (height / 128) ** .45
        if panorama:
            x = int(25 + (width - 50) * number / (count - 1))
        else:
            x = int(random.integers(17, width - 17))
        y = int(random.uniform(.62, .89) * height if category in {1, 2}
                else random.uniform(.16, .40) * height)
        color = np.array({1: (224, 119, 70), 2: (240, 190, 63),
                          3: (36, 40, 57), 8: (172, 72, 179)}[category])
        color = tuple(np.uint8(np.clip(color + random.integers(-30, 31, 3), 0, 255)))
        item_id = 1 + number
        paint_object(canvas, category, x, y, scale, color)
        initial = Image.new("1", (width, height))
        paint_object(ImageDraw.Draw(initial), category, x, y, scale, 1)
        paint_object(id_draw, category, x, y, scale, item_id)
        objects.append((category, int(np.count_nonzero(initial))))
    if exposure and split == "train" and index % 4 != 0:
        extra = np.random.default_rng(40131 + index)
        x = extra.integers(18, width - 18)
        y = extra.uniform(.16, .48) * height if index % 5 else extra.uniform(.6, .85) * height
        scale = extra.uniform(.46, 1.13)
        palette = ((173, 76, 174), (235, 139, 165), (48, 45, 59), (149, 75, 70),
                   (223, 202, 152), (112, 147, 98))
        color = tuple(np.uint8(np.clip(np.array(palette[index % len(palette)]) + extra.integers(-22, 23, 3),
                                       0, 255)))
        variant = (index // 3) % 3
        paint_exposure(canvas, x, y, scale, variant, color)
        initial = Image.new("1", (width, height))
        paint_exposure(ImageDraw.Draw(initial), x, y, scale, variant, 1)
        paint_exposure(id_draw, x, y, scale, variant, count + 1)
        objects.append((UNKNOWN, int(np.count_nonzero(initial))))
    pixels = np.asarray(image, dtype=np.float32)
    if domain == "low-light":
        pixels = pixels * .26 + random.normal(0, 5, (height, width, 1))
    if domain == "underwater-style":
        pixels = pixels * np.array([.24, .65, .84]) + np.array([0, 19, 45])
        pixels = .55 * pixels + .45 * np.roll(pixels, 2, axis=1)
    image = Image.fromarray(np.uint8(np.clip(pixels, 0, 255)))
    labels = np.asarray(owner)
    segments = []
    for item_id, (category, original_area) in enumerate(objects, 1):
        visible = labels == item_id
        if visible.any():
            ratio = visible.sum() / original_area
            band = "heavy" if ratio < .5 else "partial" if ratio < .9 else "clear"
            segments.append(segment(visible, category, item_id, occlusion=band))
    for category in STUFF:
        visible = (labels == 0) & (regions == category)
        if visible.any():
            segments.append(segment(visible, category, 200 + category))
    identifier = f"{split}-{domain}-{index:04d}" + ("-panorama" if panorama else "")
    return Sample(identifier, split, site, domain, image, document(width, height, segments),
                  {"kind": "procedural", "generator": "harbor-exposure-v1" if exposure and split == "train" else "harbor-v1",
                   "index": index,
                   "panorama": panorama, "license": "CC0-1.0", "creator": "Scene Census"})


def split_plan(examples=256, exposure=False):
    if not 32 <= examples <= 2048:
        raise CensusError("examples", "Training examples must be between 32 and 2048")
    return {"version": 1, "generator": "harbor-exposure-v1" if exposure else "harbor-v1",
            "train": list(range(examples)),
            "calibration": list(range(32)), "test": list(range(12)), "domains": list(DOMAINS)}


def dhash(image):
    gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
    value = 0
    for bit in (gray[:, 1:] > gray[:, :-1]).ravel():
        value = (value << 1) | int(bit)
    return value


def frozen_manifest(root, path):
    """Open a user-cleared corpus without network access and reject split leakage."""
    root = Path(root).resolve()
    value = load_json(path)
    if not isinstance(value, dict) or value.get("version") != 1 or not isinstance(value.get("records"), list):
        raise CensusError("manifest", "Expected versioned licensed manifest")
    records = value["records"]
    if not 3 <= len(records) <= 2048:
        raise CensusError("manifest", "Licensed corpus must contain 3 to 2,048 records")
    splits = {}
    seen_ids, seen_images, perceptual = set(), set(), []
    samples = []
    decoded_pixels = 0
    for record in records:
        fields = ("id", "image", "annotations", "image_sha256", "annotation_sha256",
                  "split", "site", "sequence", "photographer", "country", "domain",
                  "license", "license_url", "source_url", "creator", "rights_basis")
        if not isinstance(record, dict) or any(not isinstance(record.get(field), str)
                                               or not record[field].strip() for field in fields):
            raise CensusError("manifest", "Record is missing image-level provenance or split fields")
        split = record["split"]
        if split not in SPLITS or record["license"] not in {"CC0-1.0", "PDM-1.0", "CC-BY-4.0",
                                                            "CC-BY-2.0", "CC-BY-SA-4.0", "Owned"}:
            raise CensusError("rights", "Expected an allowed license and an explicit split")
        if record["id"] in seen_ids or record["image_sha256"] in seen_images:
            raise CensusError("duplicate", "Image SHA or record ID is repeated")
        seen_ids.add(record["id"])
        seen_images.add(record["image_sha256"])
        for field in ("site", "sequence", "photographer", "country"):
            value = record[field].strip().casefold()
            if field in {"site", "sequence", "country"} and value == "unrecorded":
                continue
            key = (field, value)
            if splits.setdefault(key, split) != split:
                raise CensusError("leakage", f"{field} crosses frozen splits")
        paths = [(root / record[field]).resolve() for field in ("image", "annotations")]
        if any(root not in value.parents for value in paths):
            raise CensusError("path", "Manifest paths must remain inside the corpus")
        image_bytes = bounded_read(paths[0])
        annotation_bytes = bounded_read(paths[1], 8_000_000)
        if digest(image_bytes) != record["image_sha256"] or digest(annotation_bytes) != record["annotation_sha256"]:
            raise CensusError("hash", "Licensed corpus payload does not match the manifest")
        image, metadata = decode(image_bytes)
        decoded_pixels += image.width * image.height
        if decoded_pixels > CORPUS_PIXEL_LIMIT:
            raise CensusError("corpus_limit", "Decoded corpus exceeds the in-memory pixel budget")
        annotation = json.loads(annotation_bytes)
        validate(annotation)
        if metadata["upright"] != annotation["size"] or annotation.get("coordinates") != "upright":
            raise CensusError("alignment", "Training labels must name the exact upright raster")
        fingerprint = dhash(image)
        if any(previous != split and (other ^ fingerprint).bit_count() <= 4
               for other, previous in perceptual):
            raise CensusError("near_duplicate", "Perceptual near duplicate crosses frozen splits")
        perceptual.append((fingerprint, split))
        samples.append(Sample(record["id"], split, record["site"], record["domain"], image, annotation, record))
    if {sample.split for sample in samples} != set(SPLITS):
        raise CensusError("manifest", "All three frozen splits are required")
    return digest(canonical(records)), samples


def training_tensors(sample, size):
    width, height = sample.image.size
    frame = Frame(width, height, size)
    image = np.array(frame.forward(sample.image), dtype=np.float32) / 255
    labels = validate(sample.annotation)
    fitted = np.asarray(frame.forward(Image.fromarray(labels), mask=True))
    scene = np.full((size, size), -100, dtype=np.int64)
    objects = []
    for entry in sample.annotation["segments"]:
        visible = fitted == entry["id"]
        if not visible.any():
            continue
        category = entry["category"]
        if category in STUFF:
            scene[visible] = STUFF.index(category)
        elif category in (*THINGS, UNKNOWN):
            ys, xs = np.nonzero(visible)
            label = THINGS.index(category) if category in THINGS else -1
            objects.append((label,
                            [xs.min() / size, ys.min() / size, (xs.max() + 1) / size, (ys.max() + 1) / size],
                            visible))
    objects.sort(key=lambda item: int(item[2].sum()), reverse=True)
    return image.transpose(2, 0, 1), scene, objects[:24]
