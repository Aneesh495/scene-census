"""Original-coordinate masks, letterboxes and nonoverlapping panoptic layers."""

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .io import CensusError, INVERSE, MAX_PIXELS, MAX_SIDE
from .taxonomy import BY_ID, SCHEMA

MAX_SEGMENTS = 256
MAX_RUNS = 250_000


@dataclass(frozen=True)
class Frame:
    width: int
    height: int
    size: int

    @property
    def fit(self):
        scale = self.size / max(self.width, self.height)
        width, height = max(1, round(self.width * scale)), max(1, round(self.height * scale))
        return ((self.size - width) // 2, (self.size - height) // 2, width, height)

    def forward(self, image, *, mask=False):
        x, y, width, height = self.fit
        output = Image.new(image.mode, (self.size, self.size))
        method = Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR
        output.paste(image.resize((width, height), method), (x, y))
        return output

    def inverse_mask(self, mask):
        x, y, width, height = self.fit
        return np.asarray(Image.fromarray(mask).crop((x, y, x + width, y + height))
                          .resize((self.width, self.height), Image.Resampling.NEAREST))


def _orientation(orientation):
    if type(orientation) is not int or not 1 <= orientation <= 8:
        raise CensusError("orientation", "EXIF orientation must be an integer from 1 to 8")


def raw_mask(mask, orientation):
    _orientation(orientation)
    image = Image.fromarray(mask)
    return np.asarray(image.transpose(INVERSE[orientation])) if orientation in INVERSE else mask


def upright_point_to_raw(x, y, width, height, orientation):
    """Map upright pixel edges using the original raster width and height."""
    _orientation(orientation)
    return ((x, y), (width - x, y), (width - x, height - y), (x, height - y),
            (y, x), (y, height - x), (width - y, height - x), (width - y, x))[orientation - 1]


def box(mask):
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        raise CensusError("empty_mask", "Segment has no pixels")
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _binary_mask(mask):
    array = np.asarray(mask)
    if (array.ndim != 2 or array.dtype.kind not in "biuf"
            or not np.all((array == 0) | (array == 1))):
        raise CensusError("invalid_mask", "Expected a two-dimensional binary mask")
    return array.astype(bool, copy=False)


def runs(mask):
    mask = _binary_mask(mask)
    edges = np.flatnonzero(np.diff(np.pad(np.asarray(mask, dtype=np.int8).ravel(), (1, 1))))
    starts, stops = edges[::2], edges[1::2]
    if starts.size > MAX_RUNS:
        raise CensusError("run_limit", "Mask exceeds the run budget")
    return np.stack((starts, stops - starts), axis=1).tolist()


def unpack(encoded, width, height):
    if type(encoded) is not list or not encoded or len(encoded) > MAX_RUNS:
        raise CensusError("invalid_runs", "Expected nonempty bounded row-major runs")
    total = width * height
    flat = np.zeros(total, dtype=bool)
    last = -1
    for run in encoded:
        if type(run) is not list or len(run) != 2 or any(type(value) is not int for value in run):
            raise CensusError("invalid_runs", "Run must contain integer start and length")
        start, length = run
        if start <= last or length < 1 or start + length > total:
            raise CensusError("invalid_runs", "Run is noncanonical, overlapping or out of bounds")
        flat[start:start + length] = True
        last = start + length
    return flat.reshape(height, width)


def segment(mask, category, ident, score=1.0, **extras):
    mask = _binary_mask(mask)
    return dict(id=int(ident), category=int(category), box=box(mask), runs=runs(mask),
                area=int(mask.sum()), score=round(float(score), 6), **extras)


def document(width, height, segments, **metadata):
    return {"version": SCHEMA, "size": [width, height], "segments": segments, **metadata}


def validate(scene):
    if not isinstance(scene, dict) or type(scene.get("version")) is not int or scene["version"] != SCHEMA:
        raise CensusError("schema", "Unsupported annotation version")
    size, segments = scene.get("size"), scene.get("segments")
    if (type(size) is not list or len(size) != 2 or any(type(v) is not int or v < 1 for v in size)
            or max(size) > MAX_SIDE or size[0] * size[1] > MAX_PIXELS):
        raise CensusError("dimensions", "Invalid annotation dimensions")
    if type(segments) is not list or len(segments) > MAX_SEGMENTS:
        raise CensusError("segments", "Invalid segment count")
    width, height = size
    owners = np.zeros((height, width), dtype=np.uint16)
    seen, stuff = set(), set()
    run_count = 0
    for item in segments:
        if not isinstance(item, dict):
            raise CensusError("segments", "Segment must be an object")
        ident, category = item.get("id"), item.get("category")
        if type(ident) is not int or not 1 <= ident <= 65535 or ident in seen:
            raise CensusError("instance_id", "Invalid or repeated segment identity")
        if type(category) is not int or category not in BY_ID:
            raise CensusError("category", "Unknown category ID")
        if BY_ID[category].kind == "stuff" and category in stuff:
            raise CensusError("stuff_split", "Stuff pixels must share one segment ID per category")
        mask = unpack(item.get("runs"), width, height)
        run_count += len(item["runs"])
        if run_count > MAX_RUNS:
            raise CensusError("run_limit", "Scene exceeds the run budget")
        score = item.get("score")
        coords, area = item.get("box"), item.get("area")
        if (type(coords) is not list or len(coords) != 4 or any(type(v) is not int for v in coords)
                or type(area) is not int or coords != box(mask) or area != int(mask.sum()) or
                type(score) not in {int, float} or not 0 <= score <= 1):
            raise CensusError("geometry", "Mask, box, area or score disagrees")
        if np.any(owners[mask]):
            raise CensusError("overlap", "Two panoptic segments claim the same pixel")
        owners[mask] = ident
        seen.add(ident)
        if BY_ID[category].kind == "stuff":
            stuff.add(category)
    return owners


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / total if total else 0.
