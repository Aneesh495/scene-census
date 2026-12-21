"""Regenerate editable Graphviz source and rendered project diagrams."""

from pathlib import Path
import subprocess

GRAPHS = {
    "pipeline": (
        ("Licensed manifest", "Frozen splits", "Feature pyramid", "Panoptic outputs", "Review station", "Independent replay"),
        [(0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (3, 5)]),
    "splits": (
        ("Image and annotation hashes", "Uploader and dHash guard", "Train", "Calibration", "Test"),
        [(0, 1), (1, 2), (1, 3), (1, 4)]),
    "pyramid": (
        ("RGB letterbox", "Stride 4", "Stride 8", "Stride 16", "FPN fusion", "Stuff and mask heads", "Proposal head"),
        [(0, 1), (1, 2), (2, 3), (3, 4), (2, 4), (1, 4), (4, 5), (4, 6)]),
    "dense": (
        ("Fine feature grid", "Dense proposal states", "Target centers", "Distance matrix", "Hungarian assignment", "Shared losses"),
        [(0, 1), (0, 3), (2, 3), (3, 4), (4, 5), (1, 5)]),
    "query": (
        ("Learned slots", "Pyramid context", "Cross-attention", "Box and class cost", "Hungarian assignment", "Shared losses"),
        [(0, 2), (1, 2), (2, 3), (3, 4), (4, 5)]),
    "masks": (
        ("Prototype planes", "Proposal coefficients", "Box-local mask", "Visible instance pixels", "Full frame stuff logits", "Exclusive raster"),
        [(0, 2), (1, 2), (2, 3), (3, 5), (4, 5)]),
    "abstention": (
        ("Calibration observations", "Leaf and domain rules", "Proposal descriptor", "Confidence and distance", "Supported leaf", "Unknown"),
        [(0, 1), (1, 3), (2, 3), (3, 4), (3, 5)]),
    "coordinates": (
        ("Raw file raster", "Upright RGB raster", "Model letterbox", "Upright masks", "Original pixel annotation"),
        [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)]),
    "review": (
        ("Photo and model digest", "Immutable prediction", "Current edit revision", "Apply proposed edit", "Commit or conflict", "Export"),
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 2), (2, 5), (1, 5)]),
    "batch": (
        ("Snapshot inputs", "Pending", "Check source digest", "Infer and export", "Completed", "Typed failure", "Pause between items"),
        [(0, 1), (1, 2), (2, 3), (2, 5), (3, 4), (3, 5), (4, 6), (6, 1)]),
    "replay": (
        ("Regenerate truth", "Evaluate captured masks", "Pixel histogram metrics", "Independent run intersections", "Replay checkpoint", "Verify receipt"),
        [(0, 1), (1, 2), (1, 3), (2, 5), (3, 5), (4, 5)]),
    "release": (
        ("Exact tagged checkout", "Hosted CPU campaign", "Isolated wheel install", "Draft assets and hashes", "Published prerelease", "Download verification"),
        [(0, 1), (1, 2), (1, 3), (2, 3), (3, 4), (4, 5)]),
}

target = Path(__file__).resolve().parents[1] / "docs" / "diagrams"
target.mkdir(parents=True, exist_ok=True)
for name, (labels, edges) in GRAPHS.items():
    path = target / f"{name}.dot"
    statements = [f'digraph {name} {{', '  rankdir=LR; bgcolor="#ffffff"; pad=".2";',
                  '  node [shape=box style="rounded,filled" fillcolor="#ecf2e7" color="#4b6551" fontname="Helvetica"];',
                  '  edge [color="#4b6551" arrowsize=".7"];']
    statements += [f'  n{index} [label="{label}"];' for index, label in enumerate(labels)]
    statements += [f"  n{left} -> n{right};" for left, right in edges]
    path.write_text("\n".join([*statements, "}", ""]), encoding="utf-8")
    subprocess.run(["dot", "-Tsvg", str(path), "-o", str(path.with_suffix(".svg"))], check=True)
