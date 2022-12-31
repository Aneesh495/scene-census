"""Durable prediction and edit storage with optimistic revision checks."""

from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

import numpy as np
from PIL import Image, ImageDraw

from .geometry import document, raw_mask, segment, validate
from .io import CensusError, canonical, decode, digest, png_bytes
from .taxonomy import BY_ID, UNKNOWN

KEY = re.compile(r"[0-9a-f]{64}")
MAX_RECORDS = 2000


class ReviewStore:
    def __init__(self, path, predictor):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.predictor = predictor
        with closing(self.connect()) as connection, connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1):
                raise CensusError("workspace", "Unsupported review database version")
            connection.execute("PRAGMA max_page_count=131072")
            connection.execute("""CREATE TABLE IF NOT EXISTS reviews (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, pixels BLOB NOT NULL, prediction BLOB NOT NULL,
                edited BLOB NOT NULL, revision INTEGER NOT NULL DEFAULT 0, truth BLOB
            )""")
            connection.execute("PRAGMA user_version=1")

    def connect(self):
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA max_page_count=131072")
        return connection

    @staticmethod
    def record(row):
        return {"id": row["id"], "name": row["name"], "revision": row["revision"],
                "prediction": json.loads(row["prediction"]), "annotation": json.loads(row["edited"]),
                "has_truth": row["truth"] is not None}

    def one(self, ident):
        if not KEY.fullmatch(ident):
            raise CensusError("not_found", "Review does not exist")
        with closing(self.connect()) as connection:
            row = connection.execute("SELECT * FROM reviews WHERE id=?", (ident,)).fetchone()
        if row is None:
            raise CensusError("not_found", "Review does not exist")
        return row

    def list(self, offset=0, limit=80):
        with closing(self.connect()) as connection:
            rows = connection.execute("""SELECT id,name,revision,edited,truth IS NOT NULL AS has_truth
                                          FROM reviews ORDER BY rowid DESC LIMIT ? OFFSET ?""",
                                      (limit, offset)).fetchall()
        result = []
        for row in rows:
            annotation = json.loads(row["edited"])
            entries = [item for item in annotation["segments"] if BY_ID[item["category"]].kind != "stuff"]
            result.append({"id": row["id"], "name": row["name"], "revision": row["revision"],
                           "objects": len(entries), "unknown": sum(item["category"] == UNKNOWN for item in entries),
                           "has_truth": bool(row["has_truth"])})
        return result

    def add(self, payload, name, tile=False, domain="standard"):
        signature = {"image": digest(payload), "model": self.predictor.model_sha,
                     "calibration": self.predictor.calibration_sha, "tile": tile, "domain": domain}
        ident = digest(canonical(signature))
        try:
            return self.record(self.one(ident))
        except CensusError as error:
            if error.code != "not_found":
                raise
        image, metadata = decode(payload)
        annotation = self.predictor.predict(image, metadata, tile=tile, domain=domain)
        serialized = canonical(annotation)
        with closing(self.connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] >= MAX_RECORDS:
                raise CensusError("workspace_limit", "Review workspace has reached its record limit")
            connection.execute("INSERT OR IGNORE INTO reviews VALUES (?,?,?,?,?,0,NULL)",
                               (ident, name[:170], png_bytes(image), serialized, serialized))
        return self.record(self.one(ident))

    def edit(self, ident, request):
        current = self.one(ident)
        if (not isinstance(request, dict) or type(request.get("revision")) is not int
                or current["revision"] != request["revision"]):
            raise CensusError("conflict", "Review changed. Reload it before applying an edit")
        annotation = json.loads(current["edited"])
        edited = apply_edit(annotation, request)
        with closing(self.connect()) as connection, connection:
            changed = connection.execute("""UPDATE reviews SET edited=?,revision=revision+1
                                            WHERE id=? AND revision=?""",
                                         (canonical(edited), ident, request["revision"])).rowcount
            if changed != 1:
                raise CensusError("conflict", "Review changed. Reload it before applying an edit")
        return self.record(self.one(ident))

    def set_truth(self, ident, truth):
        current = json.loads(self.one(ident)["prediction"])
        validate(truth)
        if (truth["size"] != current["size"] or truth.get("coordinates") != "raw" or
                truth.get("image", {}).get("sha256") != current["image"]["sha256"]):
            raise CensusError("alignment", "Truth must name this raw image SHA and pixel grid")
        with closing(self.connect()) as connection, connection:
            connection.execute("UPDATE reviews SET truth=? WHERE id=?", (canonical(truth), ident))


def apply_edit(annotation, request):
    owners = validate(annotation)
    width, height = annotation["size"]
    original = {entry["id"]: entry for entry in annotation["segments"]}
    labels = {ident: entry["category"] for ident, entry in original.items()}
    action, selected = request.get("action"), request.get("id")
    if action not in {"paint", "erase", "relabel", "delete", "resize"}:
        raise CensusError("edit", "Unknown edit operation")
    if action != "paint" and (type(selected) is not int or selected not in original):
        raise CensusError("edit", "Select an existing segment")
    if action in {"paint", "relabel"}:
        category = request.get("category")
        if type(category) is not int or category not in BY_ID:
            raise CensusError("edit", "Select a supported annotation label")
        if action == "relabel":
            existing = next((i for i, label in labels.items()
                             if label == category and label in range(4, 8) and i != selected), None)
            if existing is not None:
                owners[owners == selected] = existing
            else:
                labels[selected] = category
        else:
            if type(selected) is not int or labels.get(selected) != category:
                selected = next((i for i, label in labels.items() if category == label and label in range(4, 8)),
                                max(original, default=0) + 1)
            if not 1 <= selected <= 65535:
                raise CensusError("instance_id", "No segment identifiers remain")
            labels[selected] = category
    if action in {"paint", "erase"}:
        points = request.get("points")
        if (type(points) is not list or not 3 <= len(points) <= 2048 or any(
                type(point) is not list or len(point) != 2 or any(type(coord) is not int for coord in point)
                or not 0 <= point[0] < width or not 0 <= point[1] < height for point in points)):
            raise CensusError("edit", "Polygon must lie within the original pixel raster")
        patch = Image.new("1", (width, height))
        ImageDraw.Draw(patch).polygon([tuple(point) for point in points], fill=1)
        pixels = np.asarray(patch)
        if action == "erase":
            owners[pixels & (owners == selected)] = 0
        else:
            owners[pixels] = selected
    if action == "delete":
        owners[owners == selected] = 0
    if action == "resize":
        bounds = request.get("box")
        if (type(bounds) is not list or len(bounds) != 4 or any(type(value) is not int for value in bounds)
                or not 0 <= bounds[0] < bounds[2] <= width or not 0 <= bounds[1] < bounds[3] <= height):
            raise CensusError("edit", "Enter a nonempty box inside the original raster")
        left, top, right, bottom = original[selected]["box"]
        x, y, rx, by = bounds
        prior = owners == selected
        replacement = np.asarray(Image.fromarray(prior[top:bottom, left:right])
                                 .resize((rx - x, by - y), Image.Resampling.NEAREST))
        if not replacement.any():
            raise CensusError("edit", "The resized mask would be empty")
        owners[prior] = 0
        owners[y:by, x:rx][replacement] = selected
    updated = []
    for ident, label in labels.items():
        mask = owners == ident
        if not mask.any():
            continue
        previous = original.get(ident)
        if previous and previous["category"] == label and int(mask.sum()) == previous["area"]:
            changed_ids = {selected}
            if action not in {"paint", "erase", "resize"} or ident not in changed_ids:
                updated.append(previous)
                continue
        updated.append(segment(mask, label, ident, 1., edited=True))
    result = {**annotation, "segments": updated}
    validate(result)
    return result
