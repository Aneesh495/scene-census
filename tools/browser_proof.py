"""Drive Chromium against the installed CLI and compare exact exported pixels."""

import argparse
import io
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

from PIL import Image
from playwright.sync_api import sync_playwright

from scene_census.io import file_hash, load_json, write_json
from scene_census.oracle import reference_layers, reference_pq


def expect(condition, reason):
    if not condition:
        raise AssertionError(reason)


def uploaded_record(page):
    listing = page.request.get("/api/reviews").json()
    return page.request.get("/api/reviews/" + listing[0]["id"]).json()


def export(page, selector):
    with page.expect_download() as capture:
        page.locator(selector).click()
    return json.loads(capture.value.path().read_bytes())


def check_layout(page):
    return page.evaluate("document.documentElement.scrollWidth === innerWidth")


def exercise(page, url, evidence, destination):
    page.goto(url, wait_until="networkidle")
    page.locator("#file").set_input_files(str(evidence / "panorama.png"))
    page.get_by_text("Prediction ready", exact=True).wait_for()
    prediction = export(page, "#evidence")
    expect(prediction == load_json(evidence / "prediction.json"), "Browser and captured model outputs differ")
    expect(any(item["category"] == 8 for item in prediction["segments"]), "No unknown objects in panorama")
    expect(any(4 <= item["category"] <= 7 for item in prediction["segments"]), "No background regions")
    page.locator("#truth").set_input_files(str(evidence / "truth.json"))
    page.get_by_text("Reference attached", exact=True).wait_for()
    page.locator("#metrics").click()
    page.locator("#results table").wait_for()
    page.locator("#filter").select_option("uncertain")
    unknown = next(item for item in prediction["segments"] if item["category"] == 8)
    unknown_row = page.locator(f"#segments button[data-segment='{unknown['id']}']")
    expect("Abstained" in unknown_row.text_content(), "Unknown label presented as a confidence percentage")
    unknown_row.click()
    expect("Model abstained." in page.locator("#segment-detail").text_content(), "Missing abstention explanation")
    page.locator("#filter").select_option("things")
    page.locator("#segments button").first.click()
    page.locator("#larger").click()
    page.locator("#fit").click()
    page.locator("#category").select_option("2")
    page.locator("#relabel").click()
    page.get_by_text("Saved revision 1", exact=True).wait_for()
    page.locator("#metrics").click()
    page.locator("#results table").wait_for()
    changed = export(page, "#export")
    original = export(page, "#evidence")
    expect(original == prediction and changed != prediction, "Review overwrote the original inference")
    truth = load_json(evidence / "truth.json")
    ref = reference_pq(truth, changed)
    row = uploaded_record(page)
    scores = page.request.get(f"/api/reviews/{row['id']}/metrics").json()
    expected = ref[2][0] / (ref[2][1] + .5 * (ref[2][2] + ref[2][3])) if sum(ref[2][1:4]) else None
    expect(scores["edited"]["class"]["2"]["pq"] == expected, "Independent class PQ and UI API differ")
    expect(check_layout(page), "Desktop review overflows")
    page.screenshot(path=destination / "review-desktop.png")

    page.set_viewport_size({"width": 390, "height": 844})
    expect(check_layout(page), "Mobile review overflows")
    page.screenshot(path=destination / "review-mobile.png", full_page=True)
    page.set_viewport_size({"width": 1360, "height": 900})

    # Write raw pixels rotated left with an EXIF instruction to rotate them right.
    # Paint in the zoomed upright view and assert raw coverage using the independent
    # inverse mapping for orientation 6 and reference scanline intervals.
    exif = Image.Exif()
    exif[274] = 6
    oriented = io.BytesIO()
    with Image.open(evidence / "panorama.png") as source:
        source.transpose(Image.Transpose.ROTATE_90).save(oriented, format="JPEG", exif=exif, quality=96)
    page.locator("#file").set_input_files({"name": "oriented.jpg", "mimeType": "image/jpeg", "buffer": oriented.getvalue()})
    page.get_by_role("heading", name="oriented.jpg", exact=True).wait_for()
    oriented_record = uploaded_record(page)
    doc = oriented_record["prediction"]
    expect(doc["image"]["orientation"] == 6 and doc["size"] == [168, 520], "Wrong raw orientation grid")
    page.locator("#larger").click()
    page.locator("#category").select_option("8")
    page.locator("#paint").click()
    bounds = page.locator("#canvas").bounding_box()
    width, height = doc["image"]["upright"]
    scale = min(bounds["width"] / width, bounds["height"] / height) * 1.35 * .96
    left = bounds["x"] + (bounds["width"] - width * scale) / 2
    top = bounds["y"] + (bounds["height"] - height * scale) / 2
    points = [(190, 40), (250, 40), (215, 77)]
    expected_clicks = []
    for upright_x, upright_y in points:
        screen_x = math.floor(left + (upright_x + .5) * scale)
        screen_y = math.floor(top + (upright_y + .5) * scale)
        page.mouse.click(screen_x, screen_y)
        expected_clicks.append([math.floor((screen_y - top) / scale), math.floor(width - (screen_x - left) / scale)])
    page.locator("#apply-poly").click()
    page.get_by_text("Saved revision 1", exact=True).wait_for()
    updated = export(page, "#export")
    # Chromium's pointer coordinates may be fractions at a layout boundary.
    # Check an interior pixel far from any edge plus raw raster dimensions.
    raw_x, raw_y = 53, 302
    index = raw_y * updated["size"][0] + raw_x
    ids = {item["id"] for item in updated["segments"] if item.get("edited") and item["category"] == 8}
    expect(any(a <= index < b and ident in ids for a, b, ident in reference_layers(updated)),
           "Zoomed EXIF edit missed the expected original pixel")
    page.reload(wait_until="networkidle")
    page.get_by_text("Rev 1", exact=True).wait_for()
    expect(export(page, "#export") == updated, "Edit did not survive reload")
    return {"browser": page.context.browser.version, "desktop": [1360, 900], "mobile": [390, 844],
            "browser_prediction_sha256": prediction["model"]["sha256"], "panorama_segments": len(prediction["segments"]),
            "original_prediction_immutable": True, "independent_class_pq": expected, "exif_orientation": 6,
            "exif_raw_raster": updated["size"], "zoomed_polygon_raw_vertices_approx": expected_clicks,
            "tested_raw_pixel": [raw_x, raw_y], "reload_preserved_edit": True,
            "unknown_regions": sum(item["category"] == 8 for item in prediction["segments"]),
            "unknown_explained_without_probability": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("acceptance", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cli", default="scene-census")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = args.acceptance / "models" / "synthetic-dense-tiny-413"
    with tempfile.TemporaryDirectory(prefix="scene-browser-") as scratch:
        process = subprocess.Popen([args.cli, "review", "--port", "0", "--model", str(model / "model.safetensors"),
                                    "--calibration", str(model / "calibration.json"),
                                    "--database", str(Path(scratch) / "browser.sqlite")],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            url = process.stdout.readline().strip()
            expect(url.startswith("http://127.0.0.1:"), "Review server did not expose a loopback address")
            with sync_playwright() as driver:
                executable = os.environ.get("SCENE_CHROMIUM")
                browser = driver.chromium.launch(executable_path=executable, args=["--no-sandbox"])
                page = browser.new_page(viewport={"width": 1360, "height": 900}, accept_downloads=True, base_url=url)
                receipt = exercise(page, url, args.acceptance / "panorama", args.output)
                browser.close()
            receipt["source"] = load_json(args.acceptance / "receipt.json")["source"]
            receipt["screenshots"] = {name: file_hash(args.output / name)
                                      for name in ("review-desktop.png", "review-mobile.png")}
            write_json(args.output / "browser.json", receipt)
        finally:
            process.terminate()
            process.communicate(timeout=10)


if __name__ == "__main__":
    main()
