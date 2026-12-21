import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from scene_census.batch import run_batch
from scene_census.dataset import harbor
from scene_census.geometry import Frame, document, raw_mask, segment, validate
from scene_census.io import CensusError, decode, png_bytes
from scene_census.metrics import pq_stats
from scene_census.oracle import reference_pq
from scene_census.proofs import geometry_trials, golden_cases, gradient_trials
from scene_census.review import apply_edit


class ContractTests(unittest.TestCase):
    def test_each_orientation_retains_exact_source_pixels(self):
        original = np.arange(35, dtype=np.uint8).reshape(5, 7)
        rgb = np.repeat(original[:, :, None], 3, axis=2)
        for orientation in range(1, 9):
            exif = Image.Exif()
            exif[274] = orientation
            buffer = io.BytesIO()
            Image.fromarray(rgb).save(buffer, format="PNG", exif=exif)
            image, metadata = decode(buffer.getvalue())
            self.assertEqual(metadata["orientation"], orientation)
            self.assertEqual(metadata["raw"], [7, 5])
            np.testing.assert_array_equal(raw_mask(np.asarray(image)[:, :, 0], orientation), original)

    def test_animation_and_invalid_images(self):
        with self.assertRaisesRegex(CensusError, "valid JPEG"):
            decode(b"Plain text")
        with self.assertRaises(CensusError) as error:
            decode(b"")
        self.assertEqual(error.exception.code, "byte_limit")

    def test_nonzero_letterbox_offsets(self):
        frame = Frame(24, 8, 48)
        mask = np.zeros((8, 24), dtype=np.uint8)
        mask[1:4, 12:18] = 9
        projected = frame.forward(Image.fromarray(mask), mask=True)
        self.assertEqual(frame.fit, (0, 16, 48, 16))
        np.testing.assert_array_equal(frame.inverse_mask(np.asarray(projected)), mask)

    def test_independent_panoptic_golden_cases(self):
        self.assertEqual(len(golden_cases()["matched"]), 4)
        self.assertEqual(geometry_trials(64)["cases"], 64)
        self.assertTrue(gradient_trials()["dice_finite_difference"])

    def test_resize_and_erase_affect_only_selected_raw_scene(self):
        pixels = np.zeros((10, 16), dtype=bool)
        pixels[2:4, 3:6] = True
        initial = document(16, 10, [segment(pixels, 1, 1), segment(~pixels, 5, 2)])
        resized = apply_edit(initial, {"action": "resize", "id": 1, "box": [9, 2, 15, 6]})
        after = validate(resized)
        self.assertEqual(resized["segments"][0]["box"], [9, 2, 15, 6])
        self.assertTrue(np.all(after[2:6, 9:15] == 1))
        self.assertTrue(np.all(after[2:4, 3:6] == 0))
        edited = apply_edit(resized, {"action": "erase", "id": 1, "points": [[9, 2], [12, 2], [9, 5]]})
        self.assertEqual(validate(edited)[2, 9], 0)
        self.assertEqual(pq_stats(initial, edited), reference_pq(initial, edited))

    def test_relabel_background_merges_disjoint_patches(self):
        sky = np.zeros((8, 12), dtype=bool)
        sky[:2] = True
        now = document(12, 8, [segment(sky, 4, 1), segment(~sky, 5, 2)])
        merged = apply_edit(now, {"action": "relabel", "id": 1, "category": 5})
        self.assertEqual(len(merged["segments"]), 1)
        np.testing.assert_array_equal(validate(merged), np.full((8, 12), 2))


class BatchTests(unittest.TestCase):
    def test_duplicate_names_and_resume_options(self):
        class PredictorStub:
            model_sha = "model"
            calibration_sha = None

            def file(self, path, **_):
                _, metadata = decode(path.read_bytes())
                return {"image": metadata}

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            root, output = path / "input", path / "output"
            for folder, index in (("a", 1), ("b", 2)):
                target = root / folder / "a.png"
                target.parent.mkdir(parents=True)
                target.write_bytes(png_bytes(harbor(index, "train").image))
            partial = run_batch(root, output, PredictorStub(), limit=1)
            self.assertEqual(partial["state"], "paused")
            with self.assertRaisesRegex(CensusError, "original inputs"):
                run_batch(root, output, PredictorStub(), tile=True)
            final = run_batch(root, output, PredictorStub())
            self.assertEqual(final["state"], "complete")
            self.assertEqual(len({row["result"] for row in final["items"].values()}), 2)


if __name__ == "__main__":
    unittest.main()
