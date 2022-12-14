"""Versioned output vocabulary and immutable category identifiers."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Category:
    id: int
    name: str
    parent: str
    kind: str
    color: str


CATEGORIES = (
    Category(1, "boat", "vehicle", "thing", "#ff9561"),
    Category(2, "buoy", "equipment", "thing", "#f8cd66"),
    Category(3, "bird", "animal", "thing", "#a8e675"),
    Category(4, "sky", "background", "stuff", "#86b8ff"),
    Category(5, "water", "background", "stuff", "#40d3d5"),
    Category(6, "shore", "background", "stuff", "#d9a8ff"),
    Category(7, "vegetation", "background", "stuff", "#75b788"),
    Category(8, "unknown", "object", "unknown", "#ff76aa"),
)
UNSUPPORTED = {"person": "animal", "road vehicle": "vehicle", "building": "structure"}
BY_ID = {category.id: category for category in CATEGORIES}
THINGS = tuple(c.id for c in CATEGORIES if c.kind == "thing")
STUFF = tuple(c.id for c in CATEGORIES if c.kind == "stuff")
UNKNOWN = 8
SCHEMA = 1


def vocabulary():
    return {"version": SCHEMA, "categories": [vars(c) for c in CATEGORIES],
            "unsupported": UNSUPPORTED, "void": 0}
